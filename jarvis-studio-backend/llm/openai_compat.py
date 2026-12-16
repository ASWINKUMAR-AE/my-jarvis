"""Shared OpenAI-compatible provider registry, request builder, and resilience helpers.

Supports the configured custom OpenAI-compatible inference providers:
  - vireonix_ai (primary default): https://vireonix.ai/v1, model "auto"
  - ovh_qwen (secondary fallback): https://oai.endpoints.kepler.ai.cloud.ovh.net/v1, model "Qwen3.8-27B"
  - kilo_ai (tertiary fallback): https://ai-gateway.kilo.ai/api/v1, model "kilo-auto/free"

Also serves legacy OpenAI-compatible providers (Groq, NVIDIA, Mistral, OpenRouter,
OpenAI, Anthropic, xAI, Meta) through a single wire-format adapter while
preserving each provider's parameter quirks.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import random
import re
import time
from typing import AsyncGenerator, Optional

import httpx

CUSTOM_PROVIDERS: dict[str, dict] = {
    "vireonix_ai": {
        "name": "Vireonix AI",
        "base_url": "https://vireonix.ai/v1",
        "model": "auto",
        "capabilities": {
            "text": True,
            "system": True,
            "multiturn": True,
            "tools": True,
            "multi_tool": True,
            "structured_json": True,
            "streaming": True,
            "vision": False,
        },
    },
    "ovh_qwen": {
        "name": "OVH Qwen AI",
        "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        "model": "Qwen3.8-27B",
        "capabilities": {
            "text": True,
            "system": True,
            "multiturn": True,
            "tools": True,
            "multi_tool": True,
            "structured_json": True,
            "streaming": True,
            "vision": False,
        },
    },
    "kilo_ai": {
        "name": "Kilo AI",
        "base_url": "https://ai-gateway.kilo.ai/api/v1",
        "model": "kilo-auto/free",
        "capabilities": {
            "text": True,
            "system": True,
            "multiturn": True,
            "tools": True,
            "multi_tool": True,
            "structured_json": True,
            "streaming": True,
            "vision": False,
        },
    },
}

DEFAULT_PROVIDER_PRIORITY: tuple[str, ...] = ("vireonix_ai", "ovh_qwen", "kilo_ai")

# Split timeouts: fail fast on dead TCP/TLS connects while allowing streaming
# completions enough read headroom without hanging indefinitely (e.g. stalled SSE).
DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=5.0, read=30.0, pool=5.0)
_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

_health: dict[str, dict] = {}


def is_custom_provider(provider: str) -> bool:
    return (provider or "") in CUSTOM_PROVIDERS


def provider_supports_vision(provider: str) -> bool:
    info = CUSTOM_PROVIDERS.get(provider or "")
    if info is not None:
        return bool(info["capabilities"].get("vision", False))
    return provider == "gemini"


def strip_images(messages: list) -> list:
    """Flatten multimodal image_url content blocks to plain text for text-only providers."""
    out: list = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            text = " ".join(
                p.get("text", "")
                for p in c
                if isinstance(p, dict) and p.get("type") == "text"
            )
            cleaned = dict(m)
            cleaned["content"] = text
            out.append(cleaned)
        else:
            out.append(m)
    return out


def normalize_messages(messages: list, *, allow_vision: bool = False) -> list:
    """Preserve system/user/assistant/tool roles and tool metadata cleanly."""
    src = messages if allow_vision else strip_images(messages)
    out: list = []
    for m in src:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        item: dict = {"role": role, "content": m.get("content")}
        if item["content"] is None and not m.get("tool_calls"):
            item["content"] = ""
        if m.get("tool_calls"):
            item["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            item["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            item["name"] = m["name"]
        out.append(item)
    return out


def build_chat_request(
    provider: str,
    model_id: str,
    base_url: str,
    api_key: str,
    messages: list,
    max_tokens: int,
    temperature: float,
    stream: bool,
    *,
    tools: "list | None" = None,
    tool_choice: "str | dict | None" = None,
    response_format: "dict | None" = None,
    reasoning_effort: "str | None" = None,
) -> "tuple[str, dict, dict]":
    """Build (url, headers, payload) for any OpenAI-compatible chat endpoint."""
    clean_msgs = normalize_messages(messages, allow_vision=provider_supports_vision(provider))
    payload: dict = {
        "model": model_id,
        "messages": clean_msgs,
        "temperature": temperature,
        "stream": bool(stream),
    }
    if provider == "groq":
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort and "gpt-oss" in (model_id or "").lower():
            payload["reasoning_effort"] = reasoning_effort
    elif provider == "openai":
        payload["max_completion_tokens"] = max_tokens
        if re.match(r"(o\d|gpt-5)", model_id or ""):
            payload.pop("temperature", None)
    else:
        payload["max_tokens"] = max_tokens

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    if response_format:
        payload["response_format"] = response_format

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/chat/completions"
    return url, headers, payload


def parse_retry_after(headers) -> "float | None":
    """Parse Retry-After header (integer/float seconds or HTTP-date)."""
    if not headers:
        return None
    try:
        raw = headers.get("retry-after")
    except Exception:  # noqa: BLE001
        raw = None
    if not raw:
        return None
    text = str(raw).strip()
    try:
        val = float(text)
        return max(0.0, val)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:  # noqa: BLE001
        return None


def parse_completion_response(data) -> dict:
    """Normalize an OpenAI-compatible JSON completion response.

    Returns {"content", "tool_calls", "finish_reason", "usage", "model", "raw"}.
    Raises ValueError on malformed or missing choice payloads.
    """
    if not isinstance(data, dict):
        raise ValueError("completion payload is not a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            raise ValueError(str(err["message"]))
        raise ValueError("completion response missing choices")
    c0 = choices[0]
    if not isinstance(c0, dict):
        raise ValueError("completion choice[0] is not a JSON object")
    msg = c0.get("message")
    if not isinstance(msg, dict):
        raise ValueError("completion choice[0] missing message")

    content = msg.get("content")
    if content is None:
        content_str = ""
    elif isinstance(content, str):
        content_str = content.strip()
    else:
        content_str = str(content).strip()

    tool_calls = msg.get("tool_calls") or []
    normalized_tools: list[dict] = []
    if isinstance(tool_calls, list):
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            if not name:
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    continue
            else:
                args = {}
            normalized_tools.append({
                "id": tc.get("id") or f"call_{idx}",
                "name": name,
                "args": args,
            })

    return {
        "content": content_str,
        "tool_calls": normalized_tools,
        "finish_reason": c0.get("finish_reason") or "",
        "usage": data.get("usage") if isinstance(data.get("usage"), dict) else None,
        "model": str(data.get("model") or ""),
        "raw": data,
    }


def record_health(provider: str, ok: bool, status: int = 0, detail: str = "") -> None:
    """Record the most recent health observation for a provider."""
    if not provider:
        return
    prev = _health.get(provider) or {"consecutive_failures": 0}
    fails = 0 if ok else int(prev.get("consecutive_failures", 0)) + 1
    state = "healthy" if ok else ("rate_limited" if status == 429 else "degraded")
    _health[provider] = {
        "status": state,
        "last_status_code": status,
        "last_error": "" if ok else (detail or f"HTTP {status}")[:200],
        "consecutive_failures": fails,
        "updated_at": round(time.time(), 3),
    }


def health_snapshot(providers: "list[str] | tuple[str, ...] | None" = None) -> dict:
    """Return read-only provider health status keyed by provider id."""
    keys = list(providers) if providers is not None else list(CUSTOM_PROVIDERS)
    return {
        p: dict(_health.get(p, {
            "status": "unknown",
            "last_status_code": 0,
            "last_error": "",
            "consecutive_failures": 0,
            "updated_at": None,
        }))
        for p in keys
    }


def reset_health() -> None:
    _health.clear()


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    payload: dict,
    *,
    timeout: "float | httpx.Timeout | None" = None,
    max_retries: int = 0,
    backoff_base: float = 0.5,
    max_retry_wait: float = 5.0,
) -> httpx.Response:
    """Execute POST with optional bounded exponential backoff and Retry-After respect.

    Cancellation (`asyncio.CancelledError`) propagates immediately without retry.
    """
    attempt = 0
    while True:
        post_kw: dict = {"headers": headers, "json": payload}
        if timeout is not None:
            post_kw["timeout"] = timeout
        try:
            resp = await client.post(url, **post_kw)
        except asyncio.CancelledError:
            raise
        except Exception:
            if attempt >= max_retries:
                raise
            delay = min(max_retry_wait, backoff_base * (2 ** attempt) + random.uniform(0, 0.25))
            attempt += 1
            await asyncio.sleep(delay)
            continue

        if resp.status_code not in _RETRYABLE_STATUSES or attempt >= max_retries:
            return resp

        retry_after = parse_retry_after(resp.headers)
        delay = retry_after if retry_after is not None else backoff_base * (2 ** attempt)
        if delay > max_retry_wait:
            return resp
        attempt += 1
        await asyncio.sleep(max(0.05, delay))


async def iter_sse_chunks(resp: httpx.Response) -> AsyncGenerator[dict, None]:
    """Yield parsed JSON SSE objects from an OpenAI-compatible streaming response."""
    async for line in resp.aiter_lines():
        if not line:
            continue
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if not data or data == "[DONE]":
            if data == "[DONE]":
                break
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj

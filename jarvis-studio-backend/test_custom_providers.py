"""Targeted integration tests for custom OpenAI-compatible AI providers.

Covers Vireonix AI (primary default), OVH Qwen AI (secondary), and Kilo AI (tertiary)
using mocked HTTP responses: independent routing, failover ladder, HTTP 429/500/503,
Retry-After & exponential backoff, invalid JSON, empty replies, native tool calls,
streaming + cancellation, unsupported vision capability gating, config persistence,
and prevention of duplicate action execution.
"""

import asyncio
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

import jarvis_paths
from llm import chatgpt_browser
from llm import groq_bridge as gb
from llm import model_discovery
from llm import openai_compat
from llm import quota


class _FakeHeaders(dict):
    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, text="", headers=None, json_error=False):
        self.status_code = status_code
        self._json_data = json_data
        self._json_error = json_error
        self.text = text if text else (json.dumps(json_data) if json_data is not None else "")
        self.headers = _FakeHeaders(headers or {})

    def json(self):
        if self._json_error:
            raise json.JSONDecodeError("bad json", self.text, 0)
        return self._json_data


class _FakeStreamResponse:
    def __init__(self, status_code=200, lines=None, text="", headers=None):
        self.status_code = status_code
        self._lines = list(lines or [])
        self.text = text
        self.headers = _FakeHeaders(headers or {})

    async def aread(self):
        return self.text.encode("utf-8")

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeClient:
    def __init__(self, post_handler=None, stream_handler=None):
        self.post_handler = post_handler
        self.stream_handler = stream_handler
        self.posts = []
        self.streams = []

    async def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return await self.post_handler(url, **kwargs)

    def stream(self, method, url, **kwargs):
        self.streams.append((method, url, kwargs))
        return self.stream_handler(method, url, **kwargs)


def _ok_body(content="Hello, sir.", tool_calls=None, finish_reason="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class CustomProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_dir = Path(self.tmp.name)
        self.cfg_path = self.cfg_dir / "config.json"
        saved_state = (
            copy.deepcopy(gb._config),
            gb._selected_model,
            list(gb._groq_keys),
            list(gb._gemini_keys),
            gb._api_key,
            gb._gemini_key,
            copy.deepcopy(gb._extra_keys),
            copy.deepcopy(model_discovery._cache),
        )

        def _restore():
            (
                gb._config,
                gb._selected_model,
                gb._groq_keys,
                gb._gemini_keys,
                gb._api_key,
                gb._gemini_key,
                gb._extra_keys,
                model_discovery._cache,
            ) = saved_state
            quota.reset()
            openai_compat.reset_health()
            gb._history.clear()

        self.addCleanup(_restore)
        self.patches = [
            mock.patch.object(jarvis_paths, "app_data_dir", return_value=self.cfg_dir),
            mock.patch.object(jarvis_paths, "config_path", return_value=self.cfg_path),
            mock.patch.object(gb, "CONFIG_PATH", self.cfg_path),
            mock.patch.object(gb, "_persist_history", lambda: None),
            mock.patch.object(gb, "vertex_auth", mock.Mock(enabled=lambda: False)),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(self.tmp.cleanup)
        for p in self.patches:
            self.addCleanup(p.stop)

        quota.reset()
        openai_compat.reset_health()
        gb._history.clear()
        gb._config = copy.deepcopy(gb.DEFAULT_CONFIG)
        gb._selected_model = "auto"
        gb._groq_keys = []
        gb._gemini_keys = []
        gb._api_key = ""
        gb._gemini_key = ""
        gb._extra_keys = {k: [] for k in gb.ALL_PREFIXED_PROVIDERS}

    def test_defaults_prioritize_vireonix_then_ovh_then_kilo(self):
        self.assertEqual(gb.DEFAULT_CONFIG["ai_provider"], "auto")
        self.assertEqual(gb.provider_priority(), ["vireonix_ai", "ovh_qwen", "kilo_ai"])
        self.assertEqual(gb.resolve_model("hello"), "vireonix_ai:auto")
        self.assertEqual(gb._model_ladder("hello"), [
            "vireonix_ai:auto",
            "ovh_qwen:Qwen3.8-27B",
            "kilo_ai:kilo-auto/free",
        ])
        self.assertEqual(gb.get_autopilot_model(), "vireonix_ai:auto")
        self.assertFalse(gb.autopilot_model_is_vision())
        self.assertTrue(gb.has_llm_credentials())

    def test_legacy_keys_do_not_hijack_custom_text_routing(self):
        gb._groq_keys = ["gsk_test"]
        gb._api_key = "gsk_test"
        gb._gemini_keys = ["AIza_test"]
        gb._gemini_key = "AIza_test"
        self.assertEqual(gb.resolve_model("explain binary search"), "vireonix_ai:auto")
        ladder = gb._model_ladder("explain binary search")
        self.assertEqual(ladder, [
            "vireonix_ai:auto",
            "ovh_qwen:Qwen3.8-27B",
            "kilo_ai:kilo-auto/free",
        ])

    async def test_each_provider_independently(self):
        expected = [
            ("vireonix_ai", "https://vireonix.ai/v1/chat/completions", "auto"),
            ("ovh_qwen", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions", "Qwen3.8-27B"),
            ("kilo_ai", "https://ai-gateway.kilo.ai/api/v1/chat/completions", "kilo-auto/free"),
        ]
        for pid, expected_url, expected_model in expected:
            with self.subTest(provider=pid):
                gb._config["ai_provider"] = pid
                async def handler(url, **kw):
                    return _FakeResponse(200, _ok_body(f"reply from {pid}"))

                client = _FakeClient(post_handler=handler)
                with mock.patch.object(gb, "_client", return_value=client):
                    out = await gb.send_prompt("hi")
                self.assertEqual(out, f"reply from {pid}")
                self.assertEqual(client.posts[0][0], expected_url)
                self.assertEqual(client.posts[0][1]["json"]["model"], expected_model)
                self.assertNotIn("Authorization", client.posts[0][1]["headers"])

    async def test_optional_api_key_sent_when_configured(self):
        gb._extra_keys["ovh_qwen"] = ["ovh-secret-token"]
        gb._config["ai_provider"] = "ovh_qwen"

        async def handler(url, **kw):
            return _FakeResponse(200, _ok_body("authenticated"))

        client = _FakeClient(post_handler=handler)
        with mock.patch.object(gb, "_client", return_value=client):
            out = await gb.send_prompt("test")
        self.assertEqual(out, "authenticated")
        self.assertEqual(client.posts[0][1]["headers"]["Authorization"], "Bearer ovh-secret-token")

    async def test_primary_success_and_fallbacks(self):
        # 1. Primary success
        async def ok_primary(url, **kw):
            return _FakeResponse(200, _ok_body("from vireonix"))
        c1 = _FakeClient(post_handler=ok_primary)
        with mock.patch.object(gb, "_client", return_value=c1):
            self.assertEqual(await gb.send_prompt("hello"), "from vireonix")
        self.assertEqual(len(c1.posts), 1)
        self.assertIn("vireonix.ai", c1.posts[0][0])

        # 2. Primary 500 -> secondary (OVH Qwen)
        quota.reset()
        async def fail_primary(url, **kw):
            if "vireonix.ai" in url:
                return _FakeResponse(500, text="internal server error")
            return _FakeResponse(200, _ok_body("from ovh"))
        c2 = _FakeClient(post_handler=fail_primary)
        with mock.patch.object(gb, "_client", return_value=c2):
            self.assertEqual(await gb.send_prompt("hello 2"), "from ovh")
        self.assertEqual([u for u, _ in c2.posts], [
            "https://vireonix.ai/v1/chat/completions",
            "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
        ])

        # 3. Primary 503 + Secondary 429 -> tertiary (Kilo AI)
        quota.reset()
        async def fail_two(url, **kw):
            if "vireonix.ai" in url:
                return _FakeResponse(503, text="service unavailable")
            if "ovh.net" in url:
                return _FakeResponse(429, headers={"Retry-After": "60"}, text="rate limit exceeded")
            return _FakeResponse(200, _ok_body("from kilo"))
        c3 = _FakeClient(post_handler=fail_two)
        with mock.patch.object(gb, "_client", return_value=c3):
            self.assertEqual(await gb.send_prompt("hello 3"), "from kilo")
        self.assertEqual([u for u, _ in c3.posts], [
            "https://vireonix.ai/v1/chat/completions",
            "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
            "https://ai-gateway.kilo.ai/api/v1/chat/completions",
        ])
        snap = openai_compat.health_snapshot()
        self.assertEqual(snap["vireonix_ai"]["status"], "degraded")
        self.assertEqual(snap["ovh_qwen"]["status"], "rate_limited")
        self.assertEqual(snap["kilo_ai"]["status"], "healthy")

    async def test_all_providers_unavailable_returns_recoverable_error(self):
        async def all_down(url, **kw):
            return _FakeResponse(503, headers={"Retry-After": "120"}, text="down")
        c = _FakeClient(post_handler=all_down)
        with mock.patch.object(gb, "_client", return_value=c):
            out = await gb.send_prompt("hello")
        self.assertIn("free quota", out.lower())
        self.assertEqual(len(c.posts), 3)

    async def test_invalid_json_and_empty_response_trigger_failover(self):
        async def handler(url, **kw):
            if "vireonix.ai" in url:
                return _FakeResponse(200, text="<html>bad gateway</html>", json_error=True)
            if "ovh.net" in url:
                return _FakeResponse(200, _ok_body(""))
            return _FakeResponse(200, _ok_body("recovered"))
        c = _FakeClient(post_handler=handler)
        with mock.patch.object(gb, "_client", return_value=c):
            out = await gb.send_prompt("hello")
        self.assertEqual(out, "recovered")
        self.assertEqual(len(c.posts), 3)

    async def test_retry_after_and_exponential_backoff_helper(self):
        sleeps = []
        calls = 0

        class _RetryClient:
            async def post(self, url, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return _FakeResponse(429, headers={"Retry-After": "0.25"}, text="slow down")
                if calls == 2:
                    return _FakeResponse(503, text="busy")
                return _FakeResponse(200, _ok_body("ok after backoff"))

        async def fake_sleep(delay):
            sleeps.append(delay)

        with mock.patch.object(asyncio, "sleep", fake_sleep):
            resp = await openai_compat.post_with_retries(
                _RetryClient(),
                "https://vireonix.ai/v1/chat/completions",
                {"Content-Type": "application/json"},
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                max_retries=3,
                backoff_base=0.5,
                max_retry_wait=5.0,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps[0], 0.25)   # Retry-After honored
        self.assertGreaterEqual(sleeps[1], 1.0)  # Exponential backoff 0.5 * 2^1

    async def test_streaming_with_vireonix_metadata_and_tool_calls_reassembly(self):
        sse_lines = [
            'data: {"vireonix":{"route":"auto","upstream_model":"MiniMax-M3.1-Flash"}}',
            'data: {"id":"1","choices":[{"index":0,"delta":{"content":"","role":"assistant"}}]}',
            'data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"open_application","arguments":""}}]}}]}',
            'data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"function":{"arguments":"{\\"name\\":\\"notepad\\"}"}}]}}]}',
            'data: [DONE]',
        ]

        def stream_handler(method, url, **kwargs):
            return _FakeStreamResponse(200, lines=sse_lines)

        c = _FakeClient(stream_handler=stream_handler)
        sink = []
        with mock.patch.object(gb, "_client", return_value=c):
            chunks = [full async for _d, full in gb.stream_prompt("open notepad", tool_sink=sink)]
        self.assertEqual(chunks, [])
        self.assertEqual(sink, [{"id": "call_1", "name": "open_application", "args": {"name": "notepad"}}])

    async def test_failover_before_tool_execution_prevents_duplicate_actions(self):
        sse_ok = [
            'data: {"id":"2","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"get_time","arguments":"{}"}}]}}]}',
            'data: [DONE]',
        ]
        attempts = []

        def stream_handler(method, url, **kwargs):
            attempts.append(url)
            if "vireonix.ai" in url:
                return _FakeStreamResponse(503, text="overloaded")
            return _FakeStreamResponse(200, lines=sse_ok)

        c = _FakeClient(stream_handler=stream_handler)
        sink = []
        with mock.patch.object(gb, "_client", return_value=c):
            _ = [full async for _d, full in gb.stream_prompt("what time is it", tool_sink=sink)]
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(sink), 1)
        self.assertEqual(sink[0]["name"], "get_time")

    async def test_cancellation_propagates_without_retry_or_failover(self):
        attempts = []

        class _CancelClient:
            def stream(self, method, url, **kwargs):
                attempts.append(url)
                raise asyncio.CancelledError()

        with mock.patch.object(gb, "_client", return_value=_CancelClient()):
            with self.assertRaises(asyncio.CancelledError):
                async for _ in gb.stream_prompt("cancel me"):
                    pass
        self.assertEqual(len(attempts), 1)

    async def test_unsupported_vision_is_not_routed_to_text_only_custom_providers(self):
        posted_urls = []

        async def handler(url, **kw):
            posted_urls.append(url)
            return _FakeResponse(200, _ok_body("should not happen"))

        c = _FakeClient(post_handler=handler)
        with mock.patch.object(gb, "_client", return_value=c):
            res = await gb.vision_query("data:image/png;base64,AAAA", "What is on screen?")
        self.assertEqual(res, "")
        self.assertEqual(posted_urls, [])

        # Meanwhile quick_completion strips image_url when falling back to text-only custom providers
        c2 = _FakeClient(post_handler=handler)
        with mock.patch.object(gb, "_client", return_value=c2):
            q = await gb.quick_completion("sys", "user text", image_b64="data:image/png;base64,AAAA")
        self.assertEqual(q, "should not happen")
        sent_msg = c2.posts[0][1]["json"]["messages"][-1]
        self.assertIsInstance(sent_msg["content"], str)

    async def test_conversation_continuity_across_fallback(self):
        seen_messages = []

        async def handler(url, **kw):
            seen_messages.append(kw["json"]["messages"])
            if len(seen_messages) == 1:
                return _FakeResponse(200, _ok_body("I'll remember cobalt blue, sir."))
            if "vireonix.ai" in url:
                return _FakeResponse(503, text="unavailable")
            return _FakeResponse(200, _ok_body("Your favorite color is cobalt blue, sir."))

        c = _FakeClient(post_handler=handler)
        with mock.patch.object(gb, "_client", return_value=c):
            r1 = await gb.send_prompt("My favorite color is cobalt blue.")
            r2 = await gb.send_prompt("What is my favorite color?")
        self.assertIn("cobalt blue", r1)
        self.assertIn("cobalt blue", r2)
        # Second turn sent via OVH Qwen includes prior turn history
        joined = " ".join(str(m.get("content", "")) for m in seen_messages[-1])
        self.assertIn("My favorite color is cobalt blue.", joined)

    def test_configuration_persistence_roundtrip(self):
        gb.set_ai_provider("ovh_qwen")
        gb.set_provider_priority(["ovh_qwen", "vireonix_ai", "kilo_ai"])
        gb.set_providers({"kilo_ai": {"enabled": False}})
        loaded = gb._load_config()
        self.assertEqual(loaded["ai_provider"], "ovh_qwen")
        self.assertEqual(loaded["provider_priority"], ["ovh_qwen", "vireonix_ai", "kilo_ai"])
        self.assertFalse(loaded["providers"]["kilo_ai"]["enabled"])
        self.assertTrue(loaded["providers"]["vireonix_ai"]["enabled"])

    async def test_model_discovery_exposes_custom_providers(self):
        model_discovery._cache = {"hash": None, "groups": None, "caps": {}}
        with mock.patch.object(gb, "_ollama_url", return_value=""):
            groups = await model_discovery.refresh(force=True)
        labels = [g["label"] for g in groups]
        self.assertEqual(labels[0], "Auto")
        self.assertIn("Custom AI Providers", labels)
        values = [o["value"] for o in groups[1]["opts"]]
        self.assertEqual(values, [
            "vireonix_ai:auto",
            "ovh_qwen:Qwen3.8-27B",
            "kilo_ai:kilo-auto/free",
            "chatgpt_browser:web",
        ])

    async def test_chatgpt_browser_handles_conversational_turn_via_mediator(self):
        gb.set_ai_provider("chatgpt_browser")
        seen = []

        async def mediator(prompt_text, url):
            seen.append((prompt_text, url))
            return "Binary search halves the sorted search space each step."

        chatgpt_browser.set_mediator(mediator)
        self.addCleanup(chatgpt_browser.set_mediator, None)

        out = await gb.send_prompt("Explain binary search in Python")
        self.assertEqual(out, "Binary search halves the sorted search space each step.")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1], "https://chatgpt.com")
        self.assertEqual(seen[0][0], "Explain binary search in Python")

    async def test_chatgpt_browser_never_intercepts_direct_commands_or_internal_calls(self):
        gb.set_ai_provider("chatgpt_browser")
        gb._selected_model = "chatgpt_browser:web"
        mediator_calls = []

        async def mediator(prompt_text, url):
            mediator_calls.append(prompt_text)
            return "unexpected"

        chatgpt_browser.set_mediator(mediator)
        self.addCleanup(chatgpt_browser.set_mediator, None)

        for cmd in ("open Chrome", "open VS Code", "increase volume", "search Google for Java"):
            self.assertEqual(gb.resolve_model(cmd, allow_browser=True), "vireonix_ai:auto")

        async def ok_api(url, **kw):
            return _FakeResponse(200, _ok_body("api response"))

        c = _FakeClient(post_handler=ok_api)
        with mock.patch.object(gb, "_client", return_value=c):
            q = await gb.quick_completion("sys", "Explain binary search")
        self.assertEqual(q, "api response")
        self.assertEqual(mediator_calls, [])

    async def test_chatgpt_browser_cancel_falls_back_to_vireonix(self):
        gb.set_ai_provider("chatgpt_browser")

        async def cancelled_mediator(prompt_text, url):
            return ""

        chatgpt_browser.set_mediator(cancelled_mediator)
        self.addCleanup(chatgpt_browser.set_mediator, None)

        async def ok_api(url, **kw):
            return _FakeResponse(200, _ok_body("fallback from vireonix"))

        c = _FakeClient(post_handler=ok_api)
        with mock.patch.object(gb, "_client", return_value=c):
            out = await gb.send_prompt("Explain binary search")
        self.assertEqual(out, "fallback from vireonix")
        self.assertIn("vireonix.ai", c.posts[0][0])


if __name__ == "__main__":
    unittest.main()

"""User-mediated ChatGPT Browser provider for compatible conversational turns.

This adapter integrates ChatGPT in the user's Chrome browser strictly as an
optional conversational provider without bypassing authentication, CAPTCHA,
Cloudflare, or anti-bot protections:

1. Direct PC, browser-automation, and system commands are never routed here;
   they continue using JARVIS's existing execution engine and tool-capable APIs.
2. When selected for a compatible conversational turn, JARVIS opens Chrome to
   https://chatgpt.com (after user approval) and asks the user to submit the
   prompt and paste/confirm ChatGPT's response through the existing HUD
   clarification workflow.
3. If the user declines, cancels, or skips, the route fails cleanly so JARVIS
   can fall back to automatic providers (Vireonix AI -> OVH Qwen -> Kilo AI)
   or report the cancellation without fabricating a reply.
"""

from __future__ import annotations

import asyncio
import subprocess
import webbrowser
from typing import Awaitable, Callable, Optional

PROVIDER_ID = "chatgpt_browser"
MODEL_ID = "chatgpt_browser:web"
CHATGPT_URL = "https://chatgpt.com"

CAPABILITIES = {
    "text": True,
    "system": False,
    "multiturn": True,
    "tools": False,
    "multi_tool": False,
    "structured_json": False,
    "streaming": False,
    "vision": False,
    "user_mediated": True,
}

# Async mediator registered by main.py:
#   async def mediator(prompt_text: str, url: str) -> str
MediatorFn = Callable[[str, str], Awaitable[str]]
_mediator: "Optional[MediatorFn]" = None


class ChatGPTBrowserError(Exception):
    """Raised when the user-mediated ChatGPT Browser turn cannot complete."""

    def __init__(self, message: str, *, cancelled: bool = False):
        super().__init__(message)
        self.cancelled = cancelled


def set_mediator(fn: "Optional[MediatorFn]") -> None:
    """Register (or clear) the UI/browser mediator callback."""
    global _mediator
    _mediator = fn


def is_chatgpt_browser_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return m == PROVIDER_ID or m.startswith(PROVIDER_ID + ":")


def build_conversational_prompt(messages: list) -> str:
    """Extract only the safe user/assistant conversational text for ChatGPT.

    System prompts, internal LIVE STATE, and private paths are intentionally
    excluded so no internal secrets or system instructions leak.
    """
    turns: list[str] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        text = str(content or "").strip()
        if not text:
            continue
        turns.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
    if not turns:
        return ""
    if len(turns) == 1 and turns[0].startswith("User: "):
        return turns[0][len("User: "):].strip()
    # Keep only the latest user turn plus concise recent context.
    recent = turns[-4:]
    return "\n".join(recent)


def open_chatgpt_in_chrome(url: str = CHATGPT_URL) -> "tuple[bool, str]":
    """Launch Chrome (or the OS default browser) to ChatGPT without bypassing gates."""
    target = (url or CHATGPT_URL).strip() or CHATGPT_URL
    try:
        from actions import browser
        exe = browser._find_chrome_exe()
    except Exception:  # noqa: BLE001
        exe = ""

    if exe:
        try:
            subprocess.Popen(
                [exe, "--new-tab", target],
                close_fds=True,
            )
            return True, f"Opened Chrome at {target}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Could not launch Chrome ({exc})"

    try:
        if webbrowser.open(target, new=2):
            return True, f"Opened browser at {target}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Could not open browser ({exc})"
    return False, "No browser available to open ChatGPT"


async def complete_conversational(messages: list, *, url: str = CHATGPT_URL) -> str:
    """Run one user-mediated ChatGPT Browser completion."""
    if _mediator is None:
        raise ChatGPTBrowserError(
            "ChatGPT Browser requires an active JARVIS HUD session for user-mediated responses."
        )
    prompt = build_conversational_prompt(messages)
    if not prompt:
        raise ChatGPTBrowserError("No conversational prompt to send to ChatGPT.")
    try:
        reply = await _mediator(prompt, url)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ChatGPTBrowserError(f"ChatGPT Browser mediation failed: {exc}") from exc

    cleaned = str(reply or "").strip()
    if not cleaned:
        raise ChatGPTBrowserError("No ChatGPT response was provided.", cancelled=True)
    return cleaned

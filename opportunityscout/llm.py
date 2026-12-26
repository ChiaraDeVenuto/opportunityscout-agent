"""
LLM client — OpenAI-compatible, multi-backend, zero required API key.

Backend resolution order:
  1. Ollama local server (http://localhost:11434/v1) if running — no key, no
     rate limit, fastest for dev and demo.
  2. Pollinations.ai public endpoint (free, anonymous) as fallback — works
     from anywhere (including cloud deploys) but rate-limited.

A user can override by setting OPENAI_API_KEY + OPENAI_BASE_URL in the
environment (or a .env file) to use any OpenAI-compatible provider.
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_OLLAMA_URL = "http://localhost:11434/v1"
_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
_POLLINATIONS_URL = "https://text.pollinations.ai/openai"
_POLLINATIONS_MODEL = os.getenv("LLM_MODEL", "openai-fast")
_POLLINATIONS_MIN_INTERVAL = 46  # seconds between calls (free tier)


def _ollama_available() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _resolve_backend() -> tuple[str, str, str]:
    """Return (base_url, model, api_key) for the best available backend."""
    # Explicit override wins.
    if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_BASE_URL"):
        return (
            os.environ["OPENAI_BASE_URL"],
            os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            os.environ["OPENAI_API_KEY"],
        )
    if _ollama_available():
        return (_OLLAMA_URL, _OLLAMA_MODEL, "ollama")
    return (_POLLINATIONS_URL, _POLLINATIONS_MODEL, "none")


_BASE_URL, _MODEL, _API_KEY = _resolve_backend()
_BACKEND = "ollama" if _BASE_URL == _OLLAMA_URL else (
    "override" if os.getenv("OPENAI_API_KEY") else "pollinations"
)

_client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)
_last_call_ts = 0.0


def _rate_limit() -> None:
    """Pollinations free tier: enforce min interval between calls."""
    global _last_call_ts
    if _BACKEND != "pollinations":
        return
    elapsed = time.time() - _last_call_ts
    if elapsed < _POLLINATIONS_MIN_INTERVAL:
        time.sleep(_POLLINATIONS_MIN_INTERVAL - elapsed)
    _last_call_ts = time.time()


def get_model_name() -> str:
    return _MODEL


def get_backend() -> str:
    return f"{_BACKEND} ({_BASE_URL})"


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict = "auto",
    temperature: float = 0.3,
    max_tokens: int = 1200,
) -> Any:
    """Run a chat completion with optional tool calling.

    Returns the raw ChatCompletion object so callers can inspect
    message.tool_calls, message.content, and finish_reason.
    """
    _rate_limit()
    kwargs: dict[str, Any] = {
        "model": _MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
    return _client.chat.completions.create(**kwargs)

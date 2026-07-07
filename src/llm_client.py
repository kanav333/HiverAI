"""Thin wrapper around the Gemini free-tier API used by every script in this project.

Centralizes: client construction, model selection, retry/backoff for the free tier's
rate limits, structured (schema-constrained) JSON output, and — because the free tier
caps requests **per day per model** — automatic rotation across a pool of models so a
full pipeline run can complete on a single free key.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Free-tier daily quotas are PER MODEL, so we rotate through a pool. If GEMINI_MODEL is
# set it is tried first, then the rest of the pool.
_DEFAULT_POOL = [
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]

_preferred = os.environ.get("GEMINI_MODEL")
MODEL_POOL = ([_preferred] if _preferred else []) + [m for m in _DEFAULT_POOL if m != _preferred]

_RATE_LIMIT_DELAY_SECONDS = float(os.environ.get("GEMINI_CALL_DELAY", "1.0"))

_client: Optional[genai.Client] = None
_exhausted_models: set[str] = set()  # models that hit their daily quota this run


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a free key at "
                "https://aistudio.google.com/apikey and put it in a .env file "
                "(see .env.example)."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _active_models() -> list[str]:
    models = [m for m in MODEL_POOL if m not in _exhausted_models]
    if not models:
        # All exhausted: reset and try again (per-minute limits may have recovered even
        # if daily ones haven't; worst case the caller sees the final error).
        _exhausted_models.clear()
        models = list(MODEL_POOL)
    return models


def _is_daily_quota_error(msg: str) -> bool:
    return "perday" in msg.replace(" ", "").lower() or "requestsperday" in msg.replace(" ", "").lower()


def _is_retryable(msg: str) -> bool:
    msg = msg.lower()
    return ("429" in msg or "rate" in msg or "resource_exhausted" in msg
            or "503" in msg or "500" in msg or "unavailable" in msg or "overloaded" in msg)


def _thinking_config(model_name: str) -> Optional[types.ThinkingConfig]:
    """Disable internal 'thinking' on models that support it.

    Thinking silently consumes the output-token budget and adds latency; for short
    support replies and rubric scoring we want plain, fast generation.
    """
    if "2.5" in model_name or "-latest" in model_name:
        return types.ThinkingConfig(thinking_budget=0)
    return None


def _call_with_rotation(make_call, *, max_rounds: int = 3) -> Any:
    """Try each non-exhausted model in the pool; on per-minute rate limits back off and
    retry the same model a couple of times, on daily-quota errors mark the model
    exhausted and move to the next one."""
    last_error: Optional[Exception] = None
    for _round in range(max_rounds):
        for model_name in _active_models():
            for attempt in range(3):
                try:
                    time.sleep(_RATE_LIMIT_DELAY_SECONDS)
                    return make_call(model_name)
                except Exception as e:  # noqa: BLE001 - free-tier errors vary
                    last_error = e
                    msg = str(e)
                    if _is_daily_quota_error(msg):
                        print(f"  [{model_name}: daily quota exhausted, rotating model]")
                        _exhausted_models.add(model_name)
                        break  # next model
                    if _is_retryable(msg):
                        wait = 2 ** (attempt + 1)
                        print(f"  [{model_name}: rate limited, retry in {wait}s]")
                        time.sleep(wait)
                        continue
                    if isinstance(e, json.JSONDecodeError) or "unterminated" in msg.lower():
                        # malformed/truncated JSON: retry once on same model, then rotate
                        print(f"  [{model_name}: malformed JSON response, retrying]")
                        continue
                    raise
            else:
                # 3 per-minute retries exhausted on this model - try the next one
                print(f"  [{model_name}: still rate limited, rotating model]")
                continue
    raise RuntimeError(f"All Gemini models in pool failed: {last_error}")


def generate_text(prompt: str, *, system_instruction: Optional[str] = None,
                   temperature: float = 0.8, max_output_tokens: int = 1024) -> str:
    """Plain text generation (used for the reply generator and dataset expansion)."""
    client = get_client()

    def _call(model_name: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=_thinking_config(model_name),
        )
        response = client.models.generate_content(
            model=model_name, contents=prompt, config=config
        )
        if not response.text:
            raise RuntimeError("empty response (503 unavailable equivalent)")
        return response.text

    return _call_with_rotation(_call).strip()


def generate_json(prompt: str, *, response_schema: dict[str, Any],
                   system_instruction: Optional[str] = None,
                   temperature: float = 0.2, max_output_tokens: int = 2048) -> dict[str, Any]:
    """Structured JSON generation (used for the LLM-judge and dataset expansion)."""
    client = get_client()

    def _call(model_name: str) -> dict[str, Any]:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=response_schema,
            thinking_config=_thinking_config(model_name),
        )
        response = client.models.generate_content(
            model=model_name, contents=prompt, config=config
        )
        return json.loads(response.text)

    return _call_with_rotation(_call)

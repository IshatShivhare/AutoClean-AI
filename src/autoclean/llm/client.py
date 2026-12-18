"""Thin wrapper around the google-genai SDK that returns validated pydantic objects."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from autoclean.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Gemini could not produce a usable answer (network, auth, quota or bad output)."""


class LLMClient(Protocol):
    model: str

    def generate(self, prompt: str, schema: type[T], *, system: str | None = None) -> T: ...


def _describe_error(exc: Exception) -> str:
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    message = " ".join(str(message).split())[:240]
    if code == 401 or code == 403:
        return f"Gemini rejected the API key ({code}). Check GOOGLE_API_KEY."
    if code == 429:
        return "Gemini quota or rate limit reached (429). Try again later."
    if code == 404:
        return f"Gemini model not found (404): {message}"
    return f"Gemini request failed: {message}"


class GeminiClient:
    """Calls Gemini with a JSON response schema so replies are always parseable."""

    def __init__(self, api_key: str, model: str, timeout_s: int = 60):
        from google import genai
        from google.genai import types

        self.model = model
        self._types = types
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000)
        )

    def generate(self, prompt: str, schema: type[T], *, system: str | None = None) -> T:
        config = self._types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
        )
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except Exception as exc:
            logger.warning("Gemini call failed: %s", exc.__class__.__name__)
            raise LLMError(_describe_error(exc)) from exc
        logger.info(
            "Gemini %s answered in %.1fs (prompt %d chars)",
            self.model,
            time.perf_counter() - started,
            len(prompt),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        text = getattr(response, "text", None)
        if not text:
            raise LLMError("Gemini returned an empty response.")
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMError("Gemini returned data in an unexpected format.") from exc


def get_llm(settings: Settings) -> LLMClient | None:
    """Return a client when AI is enabled and configured, otherwise ``None``."""
    if not settings.ai_available:
        return None
    return GeminiClient(
        settings.gemini_api_key or "", settings.gemini_model, settings.llm_timeout_s
    )


class RateLimiter:
    """Sliding-window limit on calls per key (for example per browser session)."""

    def __init__(self, max_calls: int, period_s: float = 3600.0):
        self.max_calls = max_calls
        self.period_s = period_s
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.max_calls <= 0:
            return False
        now = time.monotonic()
        with self._lock:
            if len(self._calls) > 1000:  # forget sessions with no recent calls
                stale = [k for k, c in self._calls.items() if not c or now - c[-1] > self.period_s]
                for k in stale:
                    del self._calls[k]
            calls = self._calls[key]
            while calls and now - calls[0] > self.period_s:
                calls.popleft()
            if len(calls) >= self.max_calls:
                return False
            calls.append(now)
            return True

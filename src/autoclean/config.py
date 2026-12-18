"""Runtime configuration, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

DEFAULT_MODEL = "gemini-flash-latest"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}")


def _int(value: str | None, default: int, *, minimum: int = 0) -> int:
    if value is None or not value.strip():
        return default
    number = int(value)
    if number < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {number}")
    return number


@dataclass(frozen=True)
class Settings:
    """All tunable settings. Defaults are safe for local development."""

    data_dir: Path = Path("data")
    # Kept out of repr() so a logged or printed Settings never shows them.
    secret_key: str | None = field(default=None, repr=False)
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = DEFAULT_MODEL
    ai_enabled: bool = True
    ai_calls_per_hour: int = 30
    ai_calls_per_hour_total: int = 300
    llm_timeout_s: int = 60
    sample_values_per_column: int = 30
    max_upload_mb: int = 100
    retention_hours: int = 24
    job_workers: int = 2
    cookie_secure: bool = False
    trust_proxy: bool = False
    log_level: str = "INFO"

    @property
    def ai_available(self) -> bool:
        """True when AI assistance is switched on and a key is configured."""
        return self.ai_enabled and bool(self.gemini_api_key)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ`` plus a .env file)."""
        if env is None:
            # Look for .env starting from the directory the command runs in.
            load_dotenv(find_dotenv(usecwd=True), override=False)
            env = os.environ
        key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or None
        return cls(
            data_dir=Path(env.get("AUTOCLEAN_DATA_DIR") or "data"),
            secret_key=env.get("AUTOCLEAN_SECRET_KEY") or None,
            gemini_api_key=key.strip() if key else None,
            gemini_model=env.get("AUTOCLEAN_GEMINI_MODEL") or DEFAULT_MODEL,
            ai_enabled=_bool(env.get("AUTOCLEAN_AI_ENABLED"), True),
            ai_calls_per_hour=_int(env.get("AUTOCLEAN_AI_CALLS_PER_HOUR"), 30),
            ai_calls_per_hour_total=_int(env.get("AUTOCLEAN_AI_CALLS_PER_HOUR_TOTAL"), 300),
            llm_timeout_s=_int(env.get("AUTOCLEAN_LLM_TIMEOUT_S"), 60, minimum=1),
            sample_values_per_column=_int(env.get("AUTOCLEAN_SAMPLE_VALUES"), 30),
            max_upload_mb=_int(env.get("AUTOCLEAN_MAX_UPLOAD_MB"), 100, minimum=1),
            retention_hours=_int(env.get("AUTOCLEAN_RETENTION_HOURS"), 24),
            job_workers=_int(env.get("AUTOCLEAN_JOB_WORKERS"), 2, minimum=1),
            cookie_secure=_bool(env.get("AUTOCLEAN_COOKIE_SECURE"), False),
            trust_proxy=_bool(env.get("AUTOCLEAN_TRUST_PROXY"), False),
            log_level=(env.get("AUTOCLEAN_LOG_LEVEL") or "INFO").upper(),
        )

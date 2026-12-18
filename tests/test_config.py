from pathlib import Path

import pytest

from autoclean.config import DEFAULT_MODEL, Settings


def test_settings_from_env_defaults():
    settings = Settings.from_env({})
    assert settings.data_dir == Path("data")
    assert settings.gemini_model == DEFAULT_MODEL
    assert settings.max_upload_mb == 100
    assert settings.ai_enabled is True
    assert settings.ai_available is False  # no key


def test_settings_reads_values():
    settings = Settings.from_env(
        {
            "GOOGLE_API_KEY": " key-123 ",
            "AUTOCLEAN_GEMINI_MODEL": "gemini-x",
            "AUTOCLEAN_MAX_UPLOAD_MB": "5",
            "AUTOCLEAN_COOKIE_SECURE": "yes",
            "AUTOCLEAN_DATA_DIR": "/tmp/ac",
        }
    )
    assert settings.gemini_api_key == "key-123"
    assert settings.gemini_model == "gemini-x"
    assert settings.max_upload_mb == 5
    assert settings.cookie_secure is True
    assert settings.ai_available is True


def test_settings_ai_disabled_even_with_key():
    settings = Settings.from_env({"GOOGLE_API_KEY": "k", "AUTOCLEAN_AI_ENABLED": "false"})
    assert settings.ai_available is False


def test_settings_rejects_bad_values():
    with pytest.raises(ValueError):
        Settings.from_env({"AUTOCLEAN_AI_ENABLED": "maybe"})
    with pytest.raises(ValueError):
        Settings.from_env({"AUTOCLEAN_MAX_UPLOAD_MB": "0"})

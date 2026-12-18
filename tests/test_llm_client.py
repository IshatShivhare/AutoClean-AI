from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from autoclean.config import Settings
from autoclean.llm.client import GeminiClient, LLMError, RateLimiter, get_llm


class Answer(BaseModel):
    value: int


def make_client(monkeypatch, response=None, error=None):
    client = GeminiClient(api_key="test-key", model="m", timeout_s=5)

    def generate_content(**kwargs):
        assert kwargs["config"].response_mime_type == "application/json"
        if error:
            raise error
        return response

    monkeypatch.setattr(client._client.models, "generate_content", generate_content)
    return client


def test_get_llm_none_without_key():
    assert get_llm(Settings.from_env({})) is None
    assert get_llm(Settings.from_env({"GOOGLE_API_KEY": "k", "AUTOCLEAN_AI_ENABLED": "0"})) is None


def test_get_llm_returns_client_with_key():
    client = get_llm(Settings.from_env({"GOOGLE_API_KEY": "k", "AUTOCLEAN_GEMINI_MODEL": "m1"}))
    assert isinstance(client, GeminiClient) and client.model == "m1"


def test_generate_uses_parsed_object(monkeypatch):
    client = make_client(monkeypatch, SimpleNamespace(parsed=Answer(value=3), text=None))
    assert client.generate("p", Answer).value == 3


def test_generate_falls_back_to_text(monkeypatch):
    client = make_client(monkeypatch, SimpleNamespace(parsed=None, text='{"value": 7}'))
    assert client.generate("p", Answer).value == 7


def test_generate_bad_json_raises(monkeypatch):
    client = make_client(monkeypatch, SimpleNamespace(parsed=None, text='{"value": "x"}'))
    with pytest.raises(LLMError, match="unexpected format"):
        client.generate("p", Answer)


def test_generate_sdk_error_is_wrapped(monkeypatch):
    err = RuntimeError("boom")
    err.code = 401
    client = make_client(monkeypatch, error=err)
    with pytest.raises(LLMError, match="rejected the API key"):
        client.generate("p", Answer)


def test_rate_limiter():
    limiter = RateLimiter(max_calls=2, period_s=60)
    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    assert not RateLimiter(0).allow("a")

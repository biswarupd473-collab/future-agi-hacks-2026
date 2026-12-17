# test_llm.py
# Tests backend/llm.py using a fake HTTP server (httpx.MockTransport), so no real key is needed.
# A real call to a provider is not tested here; it needs your key (see workflow.txt).

import json
import os

import httpx
import pytest
from pydantic import BaseModel

from backend import llm
from backend.llm import LLMError, call_llm, call_llm_json, load_env_file, load_prompt


class Answer(BaseModel):
    """Schema used in tests: a score from 0 to 5 and a reason."""
    score: int
    reason: str


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch):
    """Provide fake settings and stop the helper from reading a real .env file."""
    monkeypatch.setattr(llm, "load_env_file", lambda *a, **k: None)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")


def reply(text: str) -> httpx.Response:
    """Build an OpenAI-style 200 response containing text."""
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def transport_from(responses):
    """Fake server that returns the given responses/exceptions in order and records requests."""
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler), calls


def test_call_llm_returns_text_and_sends_expected_request():
    transport, calls = transport_from([reply("hello")])
    assert call_llm("be nice", [{"role": "user", "content": "hi"}], transport=transport) == "hello"
    request = calls[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert body["messages"][0] == {"role": "system", "content": "be nice"}
    assert body["model"] == "test-model"


def test_missing_settings_gives_clear_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY")
    with pytest.raises(LLMError, match="not configured"):
        call_llm("s", [])


def test_retries_after_timeout_then_succeeds():
    transport, calls = transport_from([httpx.ReadTimeout("slow"), reply("ok")])
    assert call_llm("s", [], transport=transport, backoff=0) == "ok"
    assert len(calls) == 2


def test_retries_on_429_and_500_then_gives_up():
    transport, calls = transport_from([httpx.Response(429), httpx.Response(500), httpx.Response(503)])
    with pytest.raises(LLMError, match="try again"):
        call_llm("s", [], transport=transport, backoff=0, retries=3)
    assert len(calls) == 3


def test_bad_key_is_not_retried():
    transport, calls = transport_from([httpx.Response(401)])
    with pytest.raises(LLMError, match="401"):
        call_llm("s", [], transport=transport, backoff=0)
    assert len(calls) == 1


def test_unexpected_or_empty_reply_is_an_error():
    for response in (httpx.Response(200, json={"nope": 1}), reply("   "), httpx.Response(200, text="not json")):
        transport, _ = transport_from([response])
        with pytest.raises(LLMError):
            call_llm("s", [], transport=transport, backoff=0)


def test_json_call_returns_validated_object():
    transport, _ = transport_from([reply('{"score": 4, "reason": "built a tool"}')])
    result = call_llm_json("s", [], Answer, transport=transport)
    assert result.score == 4 and result.reason == "built a tool"


def test_json_call_accepts_code_fences_and_extra_words():
    transport, _ = transport_from([reply('Here you go:\n```json\n{"score": 2, "reason": "ok"}\n```')])
    assert call_llm_json("s", [], Answer, transport=transport).score == 2


def test_json_call_retries_once_with_the_error_then_succeeds():
    transport, calls = transport_from([reply("not json"), reply('{"score": 3, "reason": "fixed"}')])
    result = call_llm_json("s", [{"role": "user", "content": "q"}], Answer, transport=transport)
    assert result.reason == "fixed"
    second_messages = json.loads(calls[1].content)["messages"]
    assert second_messages[-2] == {"role": "assistant", "content": "not json"}
    assert "not valid" in second_messages[-1]["content"]


def test_json_call_fails_after_two_invalid_replies():
    transport, calls = transport_from([reply('{"score": "high"}'), reply('{"score": "high"}')])
    with pytest.raises(LLMError, match="valid JSON"):
        call_llm_json("s", [], Answer, transport=transport)
    assert len(calls) == 2


def test_json_call_rejects_wrong_types_and_arrays():
    transport, _ = transport_from([reply("[1, 2]"), reply("[1, 2]")])
    with pytest.raises(LLMError):
        call_llm_json("s", [], Answer, transport=transport)


def test_load_prompt_fills_placeholders():
    assert "bad thing" in load_prompt("json_retry", error="bad thing")


def test_load_prompt_rejects_missing_file_and_path_tricks():
    with pytest.raises(LLMError, match="not found"):
        load_prompt("does_not_exist")
    with pytest.raises(LLMError, match="Invalid"):
        load_prompt("../README")


def test_load_env_file_does_not_overwrite_existing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTEST_NEW_VAR=\"abc\"\nTEST_OLD_VAR=file\n", encoding="utf-8")
    monkeypatch.setenv("TEST_OLD_VAR", "real")
    monkeypatch.delenv("TEST_NEW_VAR", raising=False)
    load_env_file(env_file)
    assert os.environ["TEST_NEW_VAR"] == "abc"
    assert os.environ["TEST_OLD_VAR"] == "real"
    monkeypatch.delenv("TEST_NEW_VAR")


def test_load_env_file_missing_file_is_fine(tmp_path):
    load_env_file(tmp_path / "missing.env")

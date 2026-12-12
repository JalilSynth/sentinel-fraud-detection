"""The provider-agnostic client, against a mocked OpenAI-compatible server (no network)."""

import json

import httpx
import pytest

from sentinel.agents.fake import FakeLLM
from sentinel.agents.llm import (
    FallbackLLM,
    LLMError,
    OpenAICompatibleLLM,
    RecordingLLM,
    ReplayLLM,
    extract_json,
    llm_from_env,
)
from sentinel.agents.schemas import TriageDecision

GOOD = '{"action": "investigate", "red_flags": ["fan-in"], "rationale": "many senders"}'
MSGS = [{"role": "user", "content": "triage this"}]


def _reply(content, status=200):
    body = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    return httpx.Response(status, json=body)


def _client(handler):
    return OpenAICompatibleLLM(
        "mock", "http://mock/v1", "m", transport=httpx.MockTransport(handler)
    )


def test_extract_json_handles_think_and_fences():
    assert json.loads(extract_json(f"<think>hmm {{no}}</think>\n```json\n{GOOD}\n```"))
    assert json.loads(extract_json(f"Sure! {GOOD} hope that helps"))["action"] == "investigate"


def test_schema_mode_falls_back_to_json_object():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body["response_format"]["type"])
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(400, text="response_format json_schema not supported")
        return _reply(GOOD)

    res = _client(handler).generate(MSGS, TriageDecision)
    assert seen == ["json_schema", "json_object"]
    assert res.parsed.action == "investigate" and res.prompt_tokens == 10


def test_repair_turn_fixes_invalid_json():
    calls = []

    def handler(req):
        calls.append(1)
        return _reply('{"action": "maybe"}' if len(calls) == 1 else GOOD)

    res = _client(handler).generate(MSGS, TriageDecision)
    assert len(calls) == 2 and res.parsed.action == "investigate"
    assert res.prompt_tokens == 20  # usage summed over both turns


def test_fallback_chain_on_rate_limit():
    limited = _client(lambda req: httpx.Response(429, text="rate limit"))
    ok = _client(lambda req: _reply(GOOD))
    res = FallbackLLM([limited, ok]).generate(MSGS, TriageDecision)
    assert res.parsed.action == "investigate"
    assert "HTTP 429" in res.attempts[0]
    with pytest.raises(LLMError):
        FallbackLLM([limited]).generate(MSGS, TriageDecision)


def test_record_and_replay(tmp_path):
    path = tmp_path / "answers.jsonl"
    rec = RecordingLLM(_client(lambda req: _reply(GOOD)), path)
    first = rec.generate(MSGS, TriageDecision, role="triage")
    replay = ReplayLLM(path)
    again = replay.generate(MSGS, TriageDecision, role="triage")
    assert again.parsed == first.parsed and again.provider == "replay/mock"
    with pytest.raises(LLMError):
        replay.generate([{"role": "user", "content": "other"}], TriageDecision, role="triage")


def test_llm_from_env(monkeypatch):
    monkeypatch.delenv("SENTINEL_LLM", raising=False)
    assert isinstance(llm_from_env(), FakeLLM)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("SENTINEL_OLLAMA_MODEL", "qwen3:4b")
    chain = llm_from_env("groq,ollama")  # groq has no key: skipped, ollama needs none
    assert chain.name == "ollama:qwen3:4b"
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert isinstance(llm_from_env("groq,fake"), FallbackLLM)
    with pytest.raises(ValueError):
        llm_from_env("nope")

"""Provider-agnostic LLM access with structured outputs and free-tier fallback.

Ollama, Groq, Gemini (AI Studio) and OpenRouter all speak the OpenAI ``/chat/completions``
dialect, so one small client covers them; no vendor SDK is needed. The provider is chosen with
an environment variable, and a comma-separated list is a fallback chain: when a free tier
returns 429 or is down, the next provider answers.

=====================  ======================================================================
``SENTINEL_LLM``       ``fake`` (default, offline), ``ollama``, ``groq``, ``gemini``,
                       ``openrouter``, or a chain such as ``groq,gemini,openrouter``
``SENTINEL_<P>_MODEL`` model id per provider (defaults in :data:`PROVIDERS`)
API keys               ``GROQ_API_KEY``, ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``),
                       ``OPENROUTER_API_KEY``; Ollama needs none (``OLLAMA_HOST`` to move it)
=====================  ======================================================================

Every call returns a validated Pydantic object. The client asks for ``json_schema`` output,
falls back to ``json_object`` for servers that reject schemas, strips ``<think>`` blocks of
reasoning models, and gives the model one chance to repair invalid JSON.

:class:`RecordingLLM` / :class:`ReplayLLM` save and replay answers, so the public demo can run
real model outputs without any key ("replay mode").
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ProviderSpec:
    base_url: str
    model: str
    key_env: tuple[str, ...] = ()


# Free options as of December 2026. Override the model with SENTINEL_<PROVIDER>_MODEL.
PROVIDERS: dict[str, ProviderSpec] = {
    "ollama": ProviderSpec("http://localhost:11434/v1", "qwen3:8b"),
    "groq": ProviderSpec(
        "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", ("GROQ_API_KEY",)
    ),
    "gemini": ProviderSpec(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-3.8-flash",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    ),
    "openrouter": ProviderSpec(
        "https://openrouter.ai/api/v1", "openai/gpt-oss-120b:free", ("OPENROUTER_API_KEY",)
    ),
}


class LLMError(RuntimeError):
    """A provider failed; ``retryable`` errors (429, 5xx, timeouts) trigger the fallback."""

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class LLMResult:
    parsed: BaseModel
    raw: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    attempts: list[str] = field(default_factory=list)

    def usage(self, role: str) -> dict:
        return {
            "role": role,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": round(self.latency_ms, 1),
        }


class LLM(Protocol):
    name: str

    def generate(
        self,
        messages: list[dict],
        schema: type[T],
        *,
        role: str = "",
        context: dict | None = None,
    ) -> LLMResult:
        """Return ``schema`` filled in. ``context`` is the structured data the prompt was
        rendered from; real models ignore it, the offline fake uses it."""
        ...


# --------------------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> str:
    """The first JSON object in a model answer (handles think blocks and code fences)."""
    text = _THINK.sub("", text or "").strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    if start < 0:
        return text
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def parse_structured(text: str, schema: type[T]) -> T:
    return schema.model_validate_json(extract_json(text))


def schema_prompt(schema: type[BaseModel]) -> str:
    return (
        "Reply with a single JSON object and nothing else. It must validate against this "
        f"JSON schema:\n{json.dumps(schema.model_json_schema())}"
    )


# --------------------------------------------------------------------------- real providers
class OpenAICompatibleLLM:
    """Any server with an OpenAI-style ``/chat/completions`` endpoint."""

    def __init__(
        self,
        provider: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 2_048,
        transport: httpx.BaseTransport | None = None,
    ):
        self.provider, self.model = provider, model
        self.name = f"{provider}:{model}"
        self.temperature, self.max_tokens = temperature, max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )
        self._schema_mode = True  # flips to json_object if the server rejects json_schema

    def _post(self, messages: list[dict], schema: type[BaseModel]) -> dict:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self._schema_mode:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            }
        else:
            body["response_format"] = {"type": "json_object"}
        try:
            r = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as e:  # connection refused, timeout, ...
            raise LLMError(f"{self.name}: {type(e).__name__}: {e}") from e
        if r.status_code == 400 and self._schema_mode and "response_format" in r.text:
            self._schema_mode = False
            return self._post(messages, schema)
        if r.status_code >= 400:
            retryable = r.status_code in (408, 409, 429) or r.status_code >= 500
            raise LLMError(f"{self.name}: HTTP {r.status_code}: {r.text[:300]}", retryable)
        return r.json()

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        msgs = [{"role": "system", "content": schema_prompt(schema)}, *messages]
        t0 = time.perf_counter()
        pt = ct = 0
        last_err: Exception | None = None
        for _ in range(2):  # one repair turn
            data = self._post(msgs, schema)
            usage = data.get("usage") or {}
            pt += int(usage.get("prompt_tokens") or 0)
            ct += int(usage.get("completion_tokens") or 0)
            raw = (data["choices"][0]["message"].get("content") or "").strip()
            try:
                parsed = parse_structured(raw, schema)
            except (ValidationError, ValueError) as e:
                last_err = e
                msgs = [
                    *msgs,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"That JSON is invalid: {str(e)[:500]}. "
                        "Reply again with only the corrected JSON object.",
                    },
                ]
                continue
            return LLMResult(
                parsed,
                raw,
                self.provider,
                self.model,
                pt,
                ct,
                (time.perf_counter() - t0) * 1_000,
                [self.name],
            )
        raise LLMError(f"{self.name}: invalid structured output: {last_err}", retryable=True)


class FallbackLLM:
    """Try providers in order; move on when one fails (free-tier limits, outages)."""

    def __init__(self, chain: Sequence[LLM]):
        if not chain:
            raise ValueError("empty LLM chain")
        self.chain = list(chain)
        self.name = " > ".join(c.name for c in self.chain)

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        errors = []
        for llm in self.chain:
            try:
                res = llm.generate(messages, schema, role=role, context=context)
                res.attempts = [*errors, *res.attempts]
                return res
            except LLMError as e:
                errors.append(str(e)[:200])
                if not e.retryable:
                    raise
        raise LLMError("all providers failed: " + " | ".join(errors), retryable=False)


# --------------------------------------------------------------------------- record / replay
def _key(role: str, messages: list[dict], schema: type[BaseModel]) -> str:
    blob = json.dumps([role, schema.__name__, messages], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


class RecordingLLM:
    """Wrap a real model and append every answer to a JSONL file for later replay."""

    def __init__(self, inner: LLM, path: str | Path):
        self.inner, self.path = inner, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.name = f"record({inner.name})"

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        res = self.inner.generate(messages, schema, role=role, context=context)
        rec = {
            "key": _key(role, messages, schema),
            "role": role,
            "raw": res.parsed.model_dump_json(),
            **{k: getattr(res, k) for k in ("provider", "model")},
            **{k: getattr(res, k) for k in ("prompt_tokens", "completion_tokens", "latency_ms")},
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return res


class ReplayLLM:
    """Serve recorded answers. Unknown prompts fall back to ``fallback`` (or fail)."""

    def __init__(self, path: str | Path, fallback: LLM | None = None):
        self.records: dict[str, dict] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.records[rec["key"]] = rec
        self.fallback = fallback
        self.name = f"replay({Path(path).name})"

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        rec = self.records.get(_key(role, messages, schema))
        if rec is None:
            if self.fallback is None:
                raise LLMError("replay: no recorded answer for this prompt", retryable=False)
            return self.fallback.generate(messages, schema, role=role, context=context)
        return LLMResult(
            schema.model_validate_json(rec["raw"]),
            rec["raw"],
            f"replay/{rec['provider']}",
            rec["model"],
            rec["prompt_tokens"],
            rec["completion_tokens"],
            0.0,
            [self.name],
        )


# --------------------------------------------------------------------------- factory
def make_provider(name: str, model: str | None = None, **kwargs) -> OpenAICompatibleLLM:
    name = name.strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)} or 'fake'")
    spec = PROVIDERS[name]
    base = spec.base_url
    if name == "ollama" and os.getenv("OLLAMA_HOST"):
        host = os.environ["OLLAMA_HOST"]
        base = (host if host.startswith("http") else f"http://{host}").rstrip("/") + "/v1"
    key = next((os.environ[k] for k in spec.key_env if os.getenv(k)), None)
    if spec.key_env and not key:
        raise LLMError(f"{name}: set {' or '.join(spec.key_env)}", retryable=True)
    model = model or os.getenv(f"SENTINEL_{name.upper()}_MODEL") or spec.model
    return OpenAICompatibleLLM(name, base, model, key, **kwargs)


def llm_from_env(spec: str | None = None, model: str | None = None) -> LLM:
    """Build the model (or fallback chain) named by ``spec`` / ``SENTINEL_LLM``."""
    spec = (spec or os.getenv("SENTINEL_LLM") or "fake").strip()
    if spec.startswith("replay:"):
        from sentinel.agents.fake import FakeLLM

        return ReplayLLM(spec.split(":", 1)[1], fallback=FakeLLM())
    names = [s for s in spec.split(",") if s.strip()]
    chain: list[LLM] = []
    missing = []
    for n in names:
        if n.strip().lower() == "fake":
            from sentinel.agents.fake import FakeLLM

            chain.append(FakeLLM())
            continue
        try:
            chain.append(make_provider(n, model if len(names) == 1 else None))
        except LLMError as e:  # missing key: skip it, keep the rest of the chain
            missing.append(str(e))
    if not chain:
        raise LLMError("no usable provider: " + "; ".join(missing), retryable=False)
    return chain[0] if len(chain) == 1 else FallbackLLM(chain)

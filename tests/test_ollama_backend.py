from __future__ import annotations

import json
from functools import partial

import pytest

import rag
from docs_samples import DOC_CHUNKS, RETRIES
from retrieval.bm25 import BM25Index

INDEX = BM25Index(DOC_CHUNKS)
QUESTION = "How do I set num_retries?"
GROUNDED = "`num_retries` is the number of extra attempts after the first one [1]."


class FakeOllama:
    """Stands in for the HTTP call to Ollama; records each request."""

    def __init__(self, content: str):
        self.content = content
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, url: str, body: dict) -> dict:
        self.requests.append((url, body))
        return {"message": {"role": "assistant", "content": self.content}}


def test_request_goes_to_local_ollama_with_prompt_and_schema():
    fake = FakeOllama(json.dumps({"status": "answered", "citations": [1], "answer": GROUNDED}))
    reply = rag.call_ollama(QUESTION, [RETRIES], model="test-model", post=fake)
    assert reply["status"] == "answered"
    url, body = fake.requests[0]
    assert url == "http://localhost:11434/api/chat"
    assert body["model"] == "test-model" and body["stream"] is False
    assert body["format"] == rag.ANSWER_SCHEMA
    assert body["messages"][0] == {"role": "system", "content": rag.SYSTEM}
    assert f'<source id="1" url="{RETRIES["url"]}">' in body["messages"][1]["content"]


def test_invalid_json_from_local_model_becomes_unknown():
    reply = rag.call_ollama(QUESTION, [RETRIES], post=FakeOllama("not json"))
    assert reply["status"] == "unknown" and "valid JSON" in reply["_reason"]


def test_ollama_answers_pass_the_same_checks():
    ok = FakeOllama(json.dumps({"status": "answered", "citations": [1], "answer": GROUNDED}))
    a = rag.ask(QUESTION, INDEX, generate=partial(rag.call_ollama, post=ok))
    assert a.status == "answered" and RETRIES["url"] in a.render()

    invented = GROUNDED.replace(".", ", and `retry_backoff_ms` sets the delay.")
    bad = FakeOllama(json.dumps({"status": "answered", "citations": [1], "answer": invented}))
    a = rag.ask(QUESTION, INDEX, generate=partial(rag.call_ollama, post=bad))
    assert a.status == "unknown" and "retry_backoff_ms" in a.reasons[0]


def test_make_generate_reads_llm_backend(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "some-local-model")
    gen = rag.make_generate()
    assert gen.func is rag.call_ollama and gen.keywords["model"] == "some-local-model"
    with pytest.raises(ValueError):
        rag.make_generate("not-a-backend")


def test_local_model_is_the_default_backend(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    gen = rag.make_generate()
    assert gen.func is rag.call_ollama and gen.keywords["model"] == rag.OLLAMA_DEFAULT_MODEL

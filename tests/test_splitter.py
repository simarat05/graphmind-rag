from __future__ import annotations

import json
import socket

from retrieval.splitter import MAX_SUB_QUESTIONS, SPLIT_SCHEMA, parse_split, split_question, splitting_enabled

Q = "How do I deploy the proxy with Docker and expose Prometheus metrics?"
PARTS = ["How do I deploy the proxy with Docker?", "How do I expose Prometheus metrics?"]


def reply(subs) -> str:
    return json.dumps({"sub_questions": subs})


class FakeOllama:
    """Stands in for the HTTP call to Ollama; records each request."""

    def __init__(self, content=None, error: Exception | None = None):
        self.content, self.error = content, error
        self.requests = []

    def __call__(self, url, body):
        self.requests.append((url, body))
        if self.error:
            raise self.error
        return {"message": {"role": "assistant", "content": self.content}}


def test_good_split_is_kept():
    s = parse_split(Q, reply(PARTS))
    assert s.sub_questions == PARTS and not s.broken


def test_duplicates_and_repeats_of_the_question_are_removed():
    s = parse_split(Q, reply([PARTS[0], Q.upper(), PARTS[0] + "  ", PARTS[1]]))
    assert s.sub_questions == PARTS and not s.broken
    # A one-part question that the model returns unchanged means "no split".
    one = "How do I set num_retries?"
    s = parse_split(one, reply([one]))
    assert s.sub_questions == [] and not s.broken


def test_broken_splits_fall_back_to_the_original_question():
    cases = {
        "not json": "valid JSON",
        json.dumps(["a list, not an object"]): "not a list of questions",
        json.dumps({"sub_questions": [1, 2]}): "not a list of questions",
        reply([]): "no sub-questions",
        reply([f"question {i}?" for i in range(MAX_SUB_QUESTIONS + 1)]): "the limit is 4",
        reply([PARTS[0], "   "]): "empty sub-question",
    }
    for raw, why in cases.items():
        s = parse_split(Q, raw)
        assert s.broken and s.sub_questions == [] and why in s.fallback_reason, raw


def test_split_question_sends_schema_to_local_ollama():
    fake = FakeOllama(reply(PARTS))
    s = split_question(Q, model="test-model", post=fake)
    assert s.sub_questions == PARTS
    url, body = fake.requests[0]
    assert url == "http://localhost:11434/api/chat"
    assert body["model"] == "test-model" and body["format"] == SPLIT_SCHEMA
    assert body["messages"][-1] == {"role": "user", "content": Q}


def test_failed_or_timed_out_call_never_raises():
    for error in (socket.timeout("timed out"), ConnectionRefusedError()):
        s = split_question(Q, post=FakeOllama(error=error))
        assert s.broken and s.sub_questions == [] and "call failed" in s.fallback_reason
    s = split_question(Q, post=lambda url, body: {"no message": True})
    assert s.broken


def test_switch_reads_split_questions(monkeypatch):
    monkeypatch.delenv("SPLIT_QUESTIONS", raising=False)
    assert splitting_enabled()
    for off in ("off", "0", "false", "NO"):
        monkeypatch.setenv("SPLIT_QUESTIONS", off)
        assert not splitting_enabled()

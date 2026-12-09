from __future__ import annotations

import urllib.error

from fastapi.testclient import TestClient

from api import Pipeline, create_app
from docs_samples import DOC_CHUNKS, RETRIES
from retrieval.bm25 import BM25Index
from retrieval.hybrid import SingleSearch
from retrieval.splitter import Split

INDEX = BM25Index(DOC_CHUNKS)
QUESTION = "How do I set num_retries?"
GROUNDED = "`num_retries` is the number of extra attempts after the first one [1]."


class FakeGenerate:
    """Stands in for the answering model; records the questions it gets."""

    def __init__(self, reply=None, error=None):
        self.reply = reply or {"status": "answered", "citations": [1], "answer": GROUNDED}
        self.error = error
        self.questions = []

    def __call__(self, question, chunks):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.reply


def client_for(generate=None, split_default=False, splits=None):
    splits = splits if splits is not None else []
    pipeline = Pipeline(INDEX, SingleSearch(INDEX), generate or FakeGenerate(),
                        split_fn=lambda q: (splits.append(q), Split(q))[1],
                        split_default=split_default)
    return TestClient(create_app(pipeline))


def test_health():
    with client_for() as client:
        assert client.get("/health").json() == {"ok": True}


def test_answer_comes_with_citations_chunks_claims_and_graph():
    with client_for() as client:
        body = client.post("/ask", json={"question": QUESTION}).json()
    assert body["status"] == "answered" and body["answer"] == GROUNDED and body["reasons"] == []
    assert body["citations"] == [{"n": 1, "title": RETRIES["title"], "url": RETRIES["url"]}]
    assert body["chunks"][0]["id"] == RETRIES["id"] and body["chunks"][0]["cited"] is True
    assert all(not c["cited"] for c in body["chunks"][1:])
    assert body["claims"][0]["sources"] == [1]
    assert body["graph"]["nodes"][0] == {"id": "question", "kind": "question", "label": QUESTION,
                                         "url": None, "selected": False}


def test_refusal_carries_its_reason_and_skips_the_model():
    generate = FakeGenerate()
    with client_for(generate) as client:
        body = client.post("/ask", json={"question": "What does `retry_jitter_factor` do?"}).json()
    assert body["status"] == "unknown" and "retry_jitter_factor" in body["reasons"][0]
    assert body["citations"] == [] and generate.questions == []


def test_empty_question_is_rejected():
    with client_for() as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/ask", json={"question": "   "}).status_code == 422
        assert client.post("/ask", json={}).status_code == 422


def test_ollama_not_running_is_a_clear_503():
    down = FakeGenerate(error=urllib.error.URLError("connection refused"))
    with client_for(down) as client:
        r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 503 and "Ollama is not reachable" in r.json()["detail"]


def test_split_switch_per_request():
    splits = []
    with client_for(split_default=False, splits=splits) as client:
        client.post("/ask", json={"question": QUESTION})
        assert splits == []                              # server default: off
        client.post("/ask", json={"question": QUESTION, "split": True})
        assert splits == [QUESTION]                      # turned on for this request

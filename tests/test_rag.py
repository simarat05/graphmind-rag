from __future__ import annotations

import json
from types import SimpleNamespace

import rag
from docs_samples import DOC_CHUNKS, RETRIES
from retrieval.bm25 import BM25Index, Hit

INDEX = BM25Index(DOC_CHUNKS)
QUESTION = "How do I set num_retries?"
# Copied from RETRIES, the chunk BM25 ranks first for QUESTION.
GROUNDED = "`num_retries` is the number of extra attempts after the first one [1]."


class FakeClient:
    """Stands in for anthropic.Anthropic(); records the request it gets."""

    def __init__(self, reply: dict, stop_reason: str = "end_turn"):
        self.calls = []
        create = lambda **kw: (self.calls.append(kw), SimpleNamespace(
            stop_reason=stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=json.dumps(reply))]))[1]
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def test_grounded_answer_is_returned_with_sources():
    client = FakeClient({"status": "answered", "citations": [1], "answer": GROUNDED})
    a = rag.ask(QUESTION, INDEX, client)
    assert a.status == "answered"
    assert f"Sources:\n[1] {RETRIES['title']}: {RETRIES['url']}" in a.render()
    req = client.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert f'<source id="1" url="{RETRIES["url"]}">' in req["messages"][0]["content"]


def test_fake_parameter_never_reaches_the_model():
    client = FakeClient({"status": "answered", "citations": [1], "answer": GROUNDED})
    a = rag.ask("What does `retry_jitter_factor` do?", INDEX, client)
    assert a.status == "unknown" and a.text == rag.IDK and client.calls == []


def test_invented_name_in_answer_is_rejected():
    invented = GROUNDED.replace(".", ", and `retry_backoff_ms` sets the delay.")
    client = FakeClient({"status": "answered", "citations": [1], "answer": invented})
    a = rag.ask(QUESTION, INDEX, client)
    assert a.status == "unknown" and "retry_backoff_ms" in a.reasons[0]


def test_model_unknown_and_refusal_become_idk():
    for client in (FakeClient({"status": "unknown", "citations": [], "answer": ""}),
                   FakeClient({}, stop_reason="refusal")):
        assert rag.ask(QUESTION, INDEX, client).status == "unknown"


def test_ask_uses_the_search_it_is_given():
    # The given search is called instead of BM25, with the question and k,
    # and its hits become the numbered sources.
    from docs_samples import REDIS
    calls = []

    def search(question, k):
        calls.append((question, k))
        return [Hit(1.0, REDIS)]

    answer = "Set either `REDIS_URL` or the `REDIS_HOST` in your os environment, to enable caching [1]."
    client = FakeClient({"status": "answered", "citations": [1], "answer": answer})
    a = rag.ask("How do I enable redis caching?", INDEX, client, search=search)
    assert calls == [("How do I enable redis caching?", rag.TOP_K)]
    assert a.status == "answered" and a.sources == [(1, REDIS)]

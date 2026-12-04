import json
from types import SimpleNamespace

import rag
from retrieval.bm25 import BM25Index

CHUNKS = [
    {"id": "a#0", "url": "https://docs.litellm.ai/docs/routing#retries", "title": "Router",
     "heading_path": ["Router", "Retries"],
     "text": "Set `num_retries` on the Router to retry failed calls before a fallback."},
    {"id": "b#0", "url": "https://docs.litellm.ai/docs/caching", "title": "Caching",
     "heading_path": ["Caching"], "text": "Enable Redis caching with REDIS_HOST."},
]
INDEX = BM25Index(CHUNKS)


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
    client = FakeClient({"status": "answered", "citations": [1],
                         "answer": "Set `num_retries` on the Router [1]."})
    a = rag.ask("How do I set num_retries on the router?", INDEX, client)
    assert a.status == "answered"
    assert "Sources:\n[1] Router: https://docs.litellm.ai/docs/routing#retries" in a.render()
    req = client.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert '<source id="1" url="https://docs.litellm.ai/docs/routing#retries">' in req["messages"][0]["content"]


def test_fake_parameter_never_reaches_the_model():
    client = FakeClient({"status": "answered", "citations": [1], "answer": "x [1]"})
    a = rag.ask("What does `retry_jitter_factor` do?", INDEX, client)
    assert a.status == "unknown" and a.text == rag.IDK and client.calls == []


def test_invented_name_in_answer_is_rejected():
    client = FakeClient({"status": "answered", "citations": [1],
                         "answer": "Set `num_retries` and `retry_backoff_ms` [1]."})
    a = rag.ask("How do I set num_retries on the router?", INDEX, client)
    assert a.status == "unknown" and "retry_backoff_ms" in a.reasons[0]


def test_model_unknown_and_refusal_become_idk():
    for client in (FakeClient({"status": "unknown", "citations": [], "answer": ""}),
                   FakeClient({}, stop_reason="refusal")):
        assert rag.ask("How do I set num_retries on the router?", INDEX, client).status == "unknown"

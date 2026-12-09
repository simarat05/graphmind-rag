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


class FakeRetriever:
    """Stands in for the hybrid search: fixed hits per query, and records queries."""

    def __init__(self, hits_by_query: dict[str, list[dict]]):
        self.hits_by_query = hits_by_query
        self.asked = []

    def ranked_lists(self, query):
        self.asked.append(query)
        return [[Hit(1.0, c) for c in self.hits_by_query.get(query, [])]]


REDIS_ANSWER = "Set either `REDIS_URL` or the `REDIS_HOST` in your os environment, to enable caching [1]."


def test_ask_uses_the_retriever_it_is_given():
    # The given retriever is asked instead of BM25, and its hits become the sources.
    from docs_samples import REDIS
    retriever = FakeRetriever({"How do I enable redis caching?": [REDIS]})
    client = FakeClient({"status": "answered", "citations": [1], "answer": REDIS_ANSWER})
    a = rag.ask("How do I enable redis caching?", INDEX, client, retriever=retriever)
    assert retriever.asked == ["How do I enable redis caching?"]
    assert a.status == "answered" and a.sources == [(1, REDIS)] and a.chunks == [REDIS]
    assert a.sub_questions == [] and a.graph["nodes"][0]["kind"] == "question"


def test_sub_questions_are_searched_and_shown_in_the_graph():
    from docs_samples import FALLBACKS, REDIS
    from retrieval.splitter import Split
    q = "How do I enable redis caching and configure fallbacks?"
    subs = ["How do I enable redis caching?", "How do I configure fallbacks?"]
    retriever = FakeRetriever({q: [REDIS], subs[0]: [REDIS], subs[1]: [FALLBACKS]})
    client = FakeClient({"status": "answered", "citations": [1], "answer": REDIS_ANSWER})
    a = rag.ask(q, INDEX, client, retriever=retriever, splitter=lambda question: Split(question, subs))
    assert retriever.asked == [q, *subs]
    assert a.status == "answered" and a.sub_questions == subs
    assert {c["id"] for c in a.chunks} == {REDIS["id"], FALLBACKS["id"]}
    assert [n["label"] for n in a.graph["nodes"] if n["kind"] == "sub_question"] == subs


def test_broken_split_still_answers_from_the_original_question():
    from docs_samples import REDIS
    from retrieval.splitter import Split
    q = "How do I enable redis caching?"
    retriever = FakeRetriever({q: [REDIS]})
    client = FakeClient({"status": "answered", "citations": [1], "answer": REDIS_ANSWER})
    broken = lambda question: Split(question, fallback_reason="the splitter did not return valid JSON")
    a = rag.ask(q, INDEX, client, retriever=retriever, splitter=broken)
    assert a.status == "answered" and retriever.asked == [q]
    assert a.split_note == "the splitter did not return valid JSON"


def test_fake_parameter_is_refused_before_any_split():
    calls = []
    a = rag.ask("What does `retry_jitter_factor` do?", INDEX, FakeClient({}),
                splitter=lambda question: calls.append(question))
    assert a.status == "unknown" and calls == []


def test_non_integer_citations_become_idk_not_a_crash():
    # Bug: ["1", 1] made sorting raise TypeError instead of refusing.
    for bad in (["1", 1], ["1"], [1.5], [True], 1, "1"):
        client = FakeClient({"status": "answered", "citations": bad, "answer": GROUNDED})
        a = rag.ask(QUESTION, INDEX, client)
        assert a.status == "unknown" and "whole numbers" in a.reasons[0], bad


def test_failed_claim_checker_withholds_the_draft():
    class Broken:
        def check(self, answer, citations, chunks):
            raise RuntimeError("model file missing")

    client = FakeClient({"status": "answered", "citations": [1], "answer": GROUNDED})
    a = rag.ask(QUESTION, INDEX, client, checker=Broken())
    assert a.status == "unknown" and a.reasons == [rag.CHECKER_FAILED]
    assert GROUNDED not in a.render() and "withheld" in a.render()


def test_unsupported_or_conflicting_claims_become_idk():
    from verify.claims import ClaimChecker

    def unsupported(pairs):
        return [{"entailment": 0.1, "contradiction": 0.1, "neutral": 0.8} for _ in pairs]

    client = FakeClient({"status": "answered", "citations": [1], "answer": GROUNDED})
    a = rag.ask(QUESTION, INDEX, client, checker=ClaimChecker(unsupported))
    assert a.status == "unknown" and "not supported" in a.reasons[0]
    assert a.claims[0]["support"] == 0.1 and GROUNDED not in a.render()

    # Source 1 supports the claim, source 2 contradicts it: the docs disagree.
    from docs_samples import REDIS
    retriever = FakeRetriever({QUESTION: [RETRIES, REDIS]})

    def disagree(pairs):
        return [{"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05} if RETRIES["text"][:30] in p
                else {"entailment": 0.02, "contradiction": 0.95, "neutral": 0.03} for p, h in pairs]

    answer = GROUNDED.replace("[1]", "[1][2]")
    client = FakeClient({"status": "answered", "citations": [1, 2], "answer": answer})
    a = rag.ask(QUESTION, INDEX, client, retriever=retriever, checker=ClaimChecker(disagree))
    assert a.status == "unknown" and "the docs disagree" in a.reasons[0]


def test_checked_claims_come_back_with_the_answer():
    client = FakeClient({"status": "answered", "citations": [1], "answer": GROUNDED})
    a = rag.ask(QUESTION, INDEX, client)   # the default checker, a stand-in in tests
    assert a.status == "answered" and a.claims[0]["sources"] == [1] and a.claims[0]["support"] == 1.0

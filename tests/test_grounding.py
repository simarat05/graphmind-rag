from __future__ import annotations

from docs_samples import DOC_CHUNKS
from retrieval.bm25 import BM25Index
from verify.grounding import check_answer, check_question, check_retrieval, identifiers

INDEX = BM25Index(DOC_CHUNKS)


def test_identifiers_extracts_code_like_names():
    ids = identifiers("Does `stream_timeout` work with REDIS_HOST, --config and x-litellm-api-key?")
    assert {"stream_timeout", "redis_host", "config", "x-litellm-api-key"} <= set(ids)
    assert identifiers("How does load balancing work?") == []


def test_fake_parameter_is_refused_before_retrieval():
    v = check_question("What does the `retry_jitter_factor` parameter do?", INDEX)
    assert not v.ok and "retry_jitter_factor" in v.reasons[0]
    assert check_question("How do I set num_retries?", INDEX).ok


def test_off_topic_question_fails_coverage():
    hits = INDEX.search("Can LiteLLM compile COBOL on a mainframe?")
    assert not check_retrieval("Can LiteLLM compile COBOL on a mainframe?", hits, INDEX).ok
    q = "How do I enable redis caching?"
    assert check_retrieval(q, INDEX.search(q), INDEX).ok


def test_answer_must_cite_and_stay_in_sources():
    # Source 1 is RETRIES; the answer sentence is copied from it.
    answer = "`num_retries` is the number of extra attempts after the first one [1]."
    ok = check_answer(answer, [1], DOC_CHUNKS)
    assert ok.ok, ok.reasons
    assert not check_answer(answer, [], DOC_CHUNKS).ok           # no citation
    assert not check_answer(answer.replace("[1]", "[9]"), [9], DOC_CHUNKS).ok  # no source 9
    invented = check_answer(answer.replace(".", ", and `retry_backoff_ms` sets the delay."), [1], DOC_CHUNKS)
    assert not invented.ok and "retry_backoff_ms" in invented.reasons[0]


def test_cited_chunk_must_have_a_docs_url():
    answer = "`num_retries` is the number of extra attempts after the first one [1]."
    no_url = [dict(DOC_CHUNKS[0], url="")]
    elsewhere = [dict(DOC_CHUNKS[0], url="https://example.com/retries")]
    for sources in (no_url, elsewhere):
        v = check_answer(answer, [1], sources)
        assert not v.ok and "not a docs.litellm.ai URL" in v.reasons[0]

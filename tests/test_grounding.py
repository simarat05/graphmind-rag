from retrieval.bm25 import BM25Index
from verify.grounding import check_answer, check_question, check_retrieval, identifiers

CHUNKS = [
    {"id": "a#0", "url": "u/a", "title": "Reliability", "heading_path": ["Reliability", "Retries"],
     "text": "Set `num_retries` on the Router to retry failed calls. Fallbacks switch model groups."},
    {"id": "b#0", "url": "u/b", "title": "Caching", "heading_path": ["Caching"],
     "text": "Enable Redis caching with REDIS_HOST and `cache: true`. Start with litellm --config."},
]
INDEX = BM25Index(CHUNKS)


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
    ok = check_answer("Set `num_retries` on the Router [1].", [1], CHUNKS)
    assert ok.ok, ok.reasons
    assert not check_answer("Set `num_retries` [1].", [], CHUNKS).ok
    assert not check_answer("Set `num_retries` [3].", [3], CHUNKS).ok
    invented = check_answer("Also set `retry_backoff_ms` [1].", [1], CHUNKS)
    assert not invented.ok and "retry_backoff_ms" in invented.reasons[0]

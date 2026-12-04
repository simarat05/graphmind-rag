from retrieval.bm25 import BM25Index, tokenize

CHUNKS = [
    {"id": "a#0", "url": "u/a", "title": "Reliability", "heading_path": ["Reliability", "Retries"],
     "text": "Set `num_retries` to retry failed calls. Fallbacks switch to another model."},
    {"id": "b#0", "url": "u/b", "title": "Caching", "heading_path": ["Caching"],
     "text": "Enable Redis caching with `cache: true` in config.yaml."},
    {"id": "c#0", "url": "u/c", "title": "Keys", "heading_path": ["Virtual keys"],
     "text": "Send x-litellm-api-key with every request to the proxy."},
]


def test_tokenize_keeps_whole_identifiers_and_parts():
    toks = tokenize("How do I set num_retries and x-litellm-api-key?")
    assert "num_retries" in toks and "num" in toks and "retries" in toks
    assert "x-litellm-api-key" in toks and "how" not in toks


def test_search_ranks_exact_identifier_first():
    idx = BM25Index(CHUNKS)
    assert idx.search("what does num_retries do")[0].chunk["id"] == "a#0"
    assert idx.search("redis cache")[0].chunk["id"] == "b#0"
    assert idx.search("x-litellm-api-key header")[0].chunk["id"] == "c#0"


def test_unknown_terms_give_no_hits():
    assert BM25Index(CHUNKS).search("quantum teleportation") == []

from __future__ import annotations

from docs_samples import DOC_CHUNKS, MCP_AUTH, REDIS, RETRIES
from retrieval.bm25 import BM25Index, tokenize


def test_tokenize_keeps_whole_identifiers_and_parts():
    toks = tokenize("How do I set num_retries and x-litellm-api-key?")
    assert "num_retries" in toks and "num" in toks and "retries" in toks
    assert "x-litellm-api-key" in toks and "how" not in toks


def test_search_ranks_exact_identifier_first():
    idx = BM25Index(DOC_CHUNKS)
    assert idx.search("what does num_retries do")[0].chunk["id"] == RETRIES["id"]
    assert idx.search("redis caching")[0].chunk["id"] == REDIS["id"]
    assert idx.search("x-litellm-api-key header")[0].chunk["id"] == MCP_AUTH["id"]


def test_unknown_terms_give_no_hits():
    assert BM25Index(DOC_CHUNKS).search("quantum teleportation") == []

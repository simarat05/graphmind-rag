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


def test_page_with_several_matching_chunks_rises():
    # Neutral words; only the shape matters. p1 matches in two chunks,
    # p2 has the single best-matching chunk.
    chunks = [
        {"id": "p1#0", "url": "u/p1#a", "heading_path": ["P1"], "text": "alpha gamma delta epsilon"},
        {"id": "p1#1", "url": "u/p1#b", "heading_path": ["P1"], "text": "alpha zeta eta theta"},
        {"id": "p2#0", "url": "u/p2", "heading_path": ["P2"], "text": "alpha alpha iota kappa"},
    ] + [{"id": f"f#{i}", "url": f"u/f{i}", "heading_path": ["F"], "text": "filler words only"}
         for i in range(5)]
    assert BM25Index(chunks, page_boost=0).search("alpha")[0].chunk["id"] == "p2#0"
    assert BM25Index(chunks).search("alpha")[0].chunk["id"].startswith("p1")


def test_unknown_terms_give_no_hits():
    assert BM25Index(DOC_CHUNKS).search("quantum teleportation") == []

from __future__ import annotations

from docs_samples import DOC_CHUNKS, FALLBACKS, GNANI, MCP_AUTH, REDIS, RETRIES
from retrieval.bm25 import BM25Index, Hit
from retrieval.hybrid import RRF_K, HybridSearch, rrf


def hits(*chunks):
    return [Hit(0.0, c) for c in chunks]


def ids(result):
    return [h.chunk["id"] for h in result]


def test_chunk_found_by_both_lists_rises_to_the_top():
    # REDIS is only 3rd and 2nd in the two lists, but it is the one chunk in both.
    a = hits(RETRIES, GNANI, REDIS)
    b = hits(MCP_AUTH, REDIS, FALLBACKS)
    fused = rrf([a, b])
    assert ids(fused)[0] == REDIS["id"]
    assert fused[0].score == 1 / (RRF_K + 3) + 1 / (RRF_K + 2)


def test_everything_is_kept_and_k_cuts_the_list():
    a = hits(RETRIES, GNANI)
    b = hits(MCP_AUTH, FALLBACKS)
    assert set(ids(rrf([a, b]))) == {c["id"] for c in (RETRIES, GNANI, MCP_AUTH, FALLBACKS)}
    assert len(rrf([a, b], k=3)) == 3


def test_ties_keep_first_seen_order():
    # Same rank in each list gives equal scores; the first list's chunk comes first.
    assert ids(rrf([hits(RETRIES), hits(GNANI)])) == [RETRIES["id"], GNANI["id"]]
    assert rrf([]) == [] and rrf([[], []]) == []


class FakeEmbedSearch:
    """Stands in for EmbeddingIndex: always returns the same ranking."""

    def __init__(self, *chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, query, k=8):
        self.calls.append((query, k))
        return hits(*self.chunks)[:k]


def test_hybrid_merges_bm25_and_embedding_results():
    embed = FakeEmbedSearch(FALLBACKS, REDIS)
    hybrid = HybridSearch(BM25Index(DOC_CHUNKS), embed, depth=10)
    result = hybrid.search("redis caching", k=8)
    assert ids(result)[0] == REDIS["id"]            # BM25 rank 1 and embedding rank 2
    assert FALLBACKS["id"] in ids(result)            # found only by the embedding search
    assert embed.calls == [("redis caching", 10)]   # each search is asked for `depth` results

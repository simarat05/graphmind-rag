"""Hybrid search: BM25 and embedding results merged by reciprocal rank fusion.

BM25 is good when a question names an exact parameter (`rpm_limit`);
embeddings are good when it is worded plainly. They miss different questions
(see eval/RESULTS.md, step 2), so the hybrid asks both and merges.

Reciprocal rank fusion (RRF) merges ranked lists using only the ranks, so the
two searches' scores, which are on different scales, never need comparing.
Every chunk from every list is kept. A chunk earns 1 / (RRF_K + rank) points
from each list it appears in (rank 1 is the top), and chunks are sorted by
their total. A chunk found by both searches collects points twice, so it
rises above chunks only one search found. RRF_K = 60 is the value from the
paper that introduced RRF; it keeps the top rank from outweighing everything
else.

    python src/retrieval/hybrid.py "redis caching"
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

if __package__ in (None, ""):  # run as a script: make `retrieval` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.bm25 import BM25Index, Hit  # noqa: E402

RRF_K = 60
DEPTH = 20  # results each search returns before merging; chosen on the tuning set (eval/RESULTS.md)


class Searcher(Protocol):
    def search(self, query: str, k: int = 8) -> list[Hit]: ...


def rrf(ranked_lists: list[list[Hit]], k: int | None = None, rrf_k: int = RRF_K) -> list[Hit]:
    """Merge ranked lists of hits into one. Hit.score becomes the fused score.

    Ties keep the order in which chunks were first seen, list by list, so the
    result is the same on every run.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, dict] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, 1):
            cid = hit.chunk["id"]
            chunks.setdefault(cid, hit.chunk)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    fused = sorted(scores, key=lambda cid: scores[cid], reverse=True)  # stable sort
    if k is not None:
        fused = fused[:k]
    return [Hit(scores[cid], chunks[cid]) for cid in fused]


@dataclass
class HybridSearch:
    bm25: BM25Index
    embed: Searcher
    depth: int = DEPTH

    @classmethod
    def from_files(cls, depth: int = DEPTH) -> "HybridSearch":
        from retrieval.embeddings import EmbeddingIndex
        return cls(BM25Index.from_files(), EmbeddingIndex.from_files(), depth)

    def ranked_lists(self, query: str) -> list[list[Hit]]:
        """Each search's own ranking, before merging."""
        return [self.bm25.search(query, self.depth), self.embed.search(query, self.depth)]

    def search(self, query: str, k: int = 8) -> list[Hit]:
        return rrf(self.ranked_lists(query), k)


@dataclass
class SingleSearch:
    """One search behind the same interface as HybridSearch (BM25 or embeddings alone)."""
    searcher: Searcher
    depth: int = DEPTH

    def ranked_lists(self, query: str) -> list[list[Hit]]:
        return [self.searcher.search(query, self.depth)]

    def search(self, query: str, k: int = 8) -> list[Hit]:
        return self.searcher.search(query, k)


def main() -> None:
    import argparse
    import logging
    ap = argparse.ArgumentParser(description="Search the docs chunks with BM25 + embeddings (RRF)")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for h in HybridSearch.from_files().search(args.query, args.k):
        print(f"{h.score:.4f}  {h.chunk['url']}\n        {' > '.join(h.chunk['heading_path'])}")


if __name__ == "__main__":
    main()

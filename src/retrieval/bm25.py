"""BM25 keyword search over the chunks written by src/ingest/load_docs.py.

Keyword search fits this corpus well: questions name exact parameters,
environment variables and endpoints (`num_retries`, `LITELLM_MASTER_KEY`,
`/v1/agents`), and BM25 rewards exact matches. Identifiers are indexed both
whole (`num_retries`) and by part (`num`, `retries`), so a question can match
either form.

Scores also get a page boost: each chunk adds `page_boost` times the best
score among the other matching chunks of the same page. A page with several
matching sections is usually the page about the topic, so it rises above a
page that mentions the topic once. Measured with src/evaluate.py, 0.5 lifted
hit@1 from 10/18 to 15/18 on eval/questions.jsonl and from 3/14 to 5/14 on
eval/heldout.jsonl, with hit@8 unchanged on both. Those numbers come from an
older docs snapshot; eval/RESULTS.md holds the current ones.

from_files() saves the built index to data/bm25_index.pkl and reuses it while
the chunk files and this module are unchanged (about 0.5 s to load instead of
about 2 s to build).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNK_FILES = [
    REPO_ROOT / "data" / "chunks.jsonl",
    REPO_ROOT / "data" / "chunks_release_notes.jsonl",
]
CACHE_FILE = REPO_ROOT / "data" / "bm25_index.pkl"

STOPWORDS = frozenset("""
a an and are as at be by can do does for from how i if in is it its me my of on or
so that the their then there these this to use used using via was what when where
which who why will with you your should could would we our has have into than
""".split())

# An identifier: letters/digits joined by _ . - / : (e.g. litellm.completion,
# x-litellm-api-key, gpt-6-luna, /v1/agents). Plain words match it too.
WORD_RE = re.compile(r"[a-z0-9]+(?:[_.\-/:][a-z0-9]+)*")
PART_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in WORD_RE.findall(text.lower()):
        parts = PART_RE.findall(word)
        if len(parts) > 1:
            tokens.append(word)  # the whole identifier, for exact matches
        tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


def _cache_key(files: list[Path]) -> tuple:
    """Changes whenever a chunk file or this module's code changes."""
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stats = tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
    return code, stats


@dataclass
class Hit:
    score: float
    chunk: dict


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.2, b: float = 0.75,
                 page_boost: float = 0.5) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.page_boost = page_boost
        self.page_of = [c.get("source_path") or c["url"].split("#")[0] for c in chunks]
        self.doc_tf: list[Counter] = []
        self.doc_len: list[int] = []
        df: Counter = Counter()
        for c in chunks:
            # Headings say what a chunk is about; count them twice.
            headings = " ".join(c.get("heading_path") or [c.get("title", "")])
            tf = Counter(tokenize(c["text"]) + tokenize(headings) * 2)
            self.doc_tf.append(tf)
            self.doc_len.append(sum(tf.values()))
            df.update(tf.keys())
        n = len(chunks)
        self.avg_len = sum(self.doc_len) / n if n else 0.0
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.doc_tf):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    @classmethod
    def from_files(cls, paths: list[Path] | None = None,
                   cache: Path | None = CACHE_FILE) -> "BM25Index":
        """Build an index from chunk JSONL files, reusing `cache` when it is current.

        Pass cache=None to always build. The cache is only a speed-up: if it
        is missing, stale or unreadable, the index is built from the files.
        """
        files = [Path(p) for p in (paths or DEFAULT_CHUNK_FILES) if Path(p).is_file()]
        if not files:
            raise FileNotFoundError("no chunk files found; run src/ingest/load_docs.py first")
        key = _cache_key(files)
        if cache is not None and cache.is_file():
            try:
                saved_key, state = pickle.loads(cache.read_bytes())
                if saved_key == key:
                    # Only plain data is saved, so the cache works whether this
                    # module runs as a script or is imported by rag.py.
                    index = cls.__new__(cls)
                    index.__dict__.update(state)
                    log.info("loaded search index from %s", cache)
                    return index
                log.info("search index cache is stale; rebuilding")
            except Exception as exc:  # a broken cache must never stop a search
                log.warning("ignoring unreadable index cache %s (%s)", cache, exc)

        chunks: list[dict] = []
        for p in files:
            with open(p, encoding="utf-8") as f:
                chunks.extend(json.loads(line) for line in f if line.strip())
        index = cls(chunks)
        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps((key, index.__dict__), protocol=pickle.HIGHEST_PROTOCOL))
                tmp.replace(cache)  # never leave a half-written cache behind
            except OSError as exc:
                log.warning("could not save index cache %s (%s)", cache, exc)
        return index

    def knows(self, token: str) -> bool:
        return token in self.idf

    def search(self, query: str, k: int = 8) -> list[Hit]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        scores: dict[int, float] = {}
        for t in terms:
            idf = self.idf[t]
            for i in self.postings[t]:
                tf = self.doc_tf[i][t]
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / norm
        if self.page_boost:
            scores = self._boost_pages(scores)
        best = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(s, self.chunks[i]) for i, s in best]

    def _boost_pages(self, scores: dict[int, float]) -> dict[int, float]:
        """Add page_boost x the best score of the page's *other* matching chunks."""
        top_two: dict[str, list[float]] = {}
        for i, s in scores.items():
            pair = top_two.setdefault(self.page_of[i], [0.0, 0.0])
            if s > pair[0]:
                pair[:] = [s, pair[0]]
            elif s > pair[1]:
                pair[1] = s
        boosted = {}
        for i, s in scores.items():
            first, second = top_two[self.page_of[i]]
            other_best = second if s == first else first
            boosted[i] = s + self.page_boost * other_best
        return boosted


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Search the docs chunks with BM25")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    index = BM25Index.from_files()
    for h in index.search(args.query, args.k):
        print(f"{h.score:6.2f}  {h.chunk['url']}\n        {' > '.join(h.chunk['heading_path'])}")


if __name__ == "__main__":
    main()

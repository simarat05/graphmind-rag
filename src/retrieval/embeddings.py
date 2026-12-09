"""Embedding search over the chunks, stored in a local ChromaDB folder.

An embedding is a list of numbers (here 384) that stands for the meaning of a
text. Texts about the same thing get nearby embeddings even when they share
no words, so "How do I make the proxy remember answers?" can find the Redis
caching section that BM25 would miss. The embedding model is
all-MiniLM-L6-v2: small, free, and it runs on the CPU.

Each chunk is embedded as its heading path plus its text, so a section's
headings count towards what it is about. MiniLM reads the first 256 word
pieces of that and ignores the rest.

The embeddings live in a ChromaDB collection under data/chroma (gitignored).
The collection remembers a fingerprint of the chunk files and the model. When
either changes, for example after a re-ingest, from_files() deletes the whole
collection and embeds every chunk again, so no stale chunk can linger.

    python src/retrieval/embeddings.py "redis caching"           # search
    python src/retrieval/embeddings.py --rebuild "redis caching" # re-embed first
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

if __package__ in (None, ""):  # run as a script: make `retrieval` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.bm25 import DEFAULT_CHUNK_FILES, REPO_ROOT, Hit  # noqa: E402

log = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = REPO_ROOT / "data" / "chroma"
COLLECTION = "litellm_docs"
BATCH = 1000          # chunks per write to ChromaDB (its limit is a few thousand)
TEXT_FORMAT = "v1"    # bump when embed_text() changes, so the index is rebuilt

# Takes texts, returns one embedding per text. Tests pass a fake one.
EmbedFn = Callable[[Sequence[str]], list[list[float]]]


def embed_text(chunk: dict) -> str:
    """What gets embedded for a chunk: its heading path, then its text."""
    path = " > ".join(chunk.get("heading_path") or [chunk.get("title", "")])
    return f"{path}\n\n{chunk['text']}"


class MiniLM:
    """all-MiniLM-L6-v2, loaded on first use. Embeddings are normalised to length 1."""

    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu") -> None:
        self.model_name, self.device = model_name, device
        self._model = None

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import; only when needed
            self._model = SentenceTransformer(self.model_name, device=self.device)
        vectors = self._model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=len(texts) > 1000)
        return vectors.tolist()


def load_chunks(paths: list[Path]) -> list[dict]:
    chunks: list[dict] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            chunks.extend(json.loads(line) for line in f if line.strip())
    return chunks


def fingerprint(files: list[Path], model_name: str) -> str:
    """Changes whenever a chunk file's content, the model or embed_text() changes."""
    h = hashlib.sha256(f"{model_name}|{TEXT_FORMAT}".encode())
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class EmbeddingIndex:
    def __init__(self, chunks: list[dict], collection, embed: EmbedFn) -> None:
        self.chunks = chunks
        self.collection = collection
        self.embed = embed
        self.by_id = {c["id"]: c for c in chunks}
        if len(self.by_id) != len(chunks):
            # ChromaDB would keep one chunk per id and silently drop the rest.
            counts = Counter(c["id"] for c in chunks)
            dupes = sorted(i for i, n in counts.items() if n > 1)
            raise ValueError(f"duplicate chunk ids {dupes[:5]}; re-run src/ingest/load_docs.py")

    @classmethod
    def from_files(cls, paths: list[Path] | None = None, chroma_dir: Path = CHROMA_DIR,
                   embed: EmbedFn | None = None, model_name: str = MODEL_NAME,
                   rebuild: bool = False) -> "EmbeddingIndex":
        """Open the stored embeddings, or embed every chunk if they are missing or stale."""
        import chromadb
        from chromadb.config import Settings

        files = [Path(p) for p in (paths or DEFAULT_CHUNK_FILES) if Path(p).is_file()]
        if not files:
            raise FileNotFoundError("no chunk files found; run src/ingest/load_docs.py first")
        embed = embed or MiniLM(model_name)
        key = fingerprint(files, model_name)
        chunks = load_chunks(files)

        client = chromadb.PersistentClient(path=str(chroma_dir),
                                           settings=Settings(anonymized_telemetry=False))
        existing = {c.name if hasattr(c, "name") else c for c in client.list_collections()}
        if COLLECTION in existing and not rebuild:
            collection = client.get_collection(COLLECTION, embedding_function=None)
            if (collection.metadata or {}).get("fingerprint") == key and collection.count() == len(chunks):
                log.info("loaded %d embeddings from %s", collection.count(), chroma_dir)
                return cls(chunks, collection, embed)
            log.info("stored embeddings are stale; rebuilding")
        if COLLECTION in existing:
            client.delete_collection(COLLECTION)  # rebuild from scratch: nothing old survives
        collection = client.create_collection(
            COLLECTION, embedding_function=None,
            metadata={"hnsw:space": "cosine", "fingerprint": key, "model": model_name})
        index = cls(chunks, collection, embed)
        index._add_all()
        return index

    def _add_all(self) -> None:
        log.info("embedding %d chunks", len(self.chunks))
        for start in range(0, len(self.chunks), BATCH):
            batch = self.chunks[start:start + BATCH]
            self.collection.add(
                ids=[c["id"] for c in batch],
                embeddings=self.embed([embed_text(c) for c in batch]),
                metadatas=[{"url": c["url"], "source_path": c.get("source_path", "")} for c in batch],
            )

    def search(self, query: str, k: int = 8) -> list[Hit]:
        """The k chunks closest in meaning to the query. score is cosine similarity (1 = same)."""
        if not query.strip() or not self.chunks:
            return []
        result = self.collection.query(query_embeddings=self.embed([query]),
                                       n_results=min(k, len(self.chunks)))
        return [Hit(1.0 - dist, self.by_id[cid])
                for cid, dist in zip(result["ids"][0], result["distances"][0])
                if cid in self.by_id]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Search the docs chunks by meaning (MiniLM + ChromaDB)")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--rebuild", action="store_true", help="re-embed every chunk first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    index = EmbeddingIndex.from_files(rebuild=args.rebuild)
    for h in index.search(args.query, args.k):
        print(f"{h.score:6.3f}  {h.chunk['url']}\n        {' > '.join(h.chunk['heading_path'])}")


if __name__ == "__main__":
    main()

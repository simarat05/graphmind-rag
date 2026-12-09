from __future__ import annotations

import json
import math
import re
import zlib

from docs_samples import DOC_CHUNKS, REDIS, RETRIES
from retrieval.embeddings import EmbeddingIndex, embed_text

DIMS = 64


class FakeEmbed:
    """Stands in for MiniLM: hashes each word into one of 64 slots.

    Texts that share words get close vectors, which is all these tests need.
    It counts how many texts it was asked to embed.
    """

    def __init__(self):
        self.texts_seen = 0

    def __call__(self, texts):
        self.texts_seen += len(texts)
        out = []
        for t in texts:
            v = [0.0] * DIMS
            for w in re.findall(r"[a-z0-9_]+", t.lower()):
                v[zlib.crc32(w.encode()) % DIMS] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


def write_chunks(path, chunks):
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")


def test_embed_text_puts_headings_first():
    assert embed_text(REDIS) == "Redis and Valkey Cache > Connect the proxy to Redis\n\n" + REDIS["text"]


def test_search_returns_the_closest_chunk(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    write_chunks(chunks, DOC_CHUNKS)
    index = EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=FakeEmbed())
    hits = index.search("connect the proxy to redis", k=3)
    assert hits[0].chunk["id"] == REDIS["id"]
    assert len(hits) == 3 and hits[0].score >= hits[1].score >= hits[2].score
    assert index.search("   ") == []


def test_stored_embeddings_are_reused(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    write_chunks(chunks, DOC_CHUNKS)
    EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=FakeEmbed())

    second = FakeEmbed()
    index = EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=second)
    assert second.texts_seen == 0               # no chunk was embedded again
    assert index.search("num_retries extra attempts")[0].chunk["id"] == RETRIES["id"]


def test_changed_chunks_rebuild_from_scratch(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    write_chunks(chunks, DOC_CHUNKS)
    EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=FakeEmbed())

    # A re-ingest that drops the Redis chunk: it must not survive in the store.
    write_chunks(chunks, [c for c in DOC_CHUNKS if c is not REDIS])
    embed = FakeEmbed()
    index = EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=embed)
    assert embed.texts_seen == len(DOC_CHUNKS) - 1      # every remaining chunk re-embedded
    ids = [h.chunk["id"] for h in index.search("redis", k=10)]
    assert REDIS["id"] not in ids and index.collection.count() == len(DOC_CHUNKS) - 1


def test_duplicate_chunk_ids_are_rejected(tmp_path):
    import pytest
    chunks = tmp_path / "chunks.jsonl"
    write_chunks(chunks, DOC_CHUNKS + [dict(REDIS, text="another chunk with the same id")])
    with pytest.raises(ValueError, match="duplicate chunk ids"):
        EmbeddingIndex.from_files([chunks], chroma_dir=tmp_path / "chroma", embed=FakeEmbed())

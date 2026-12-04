from __future__ import annotations

import json

import pytest

from retrieval.bm25 import BM25Index


def write_chunks(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"c#{i}", "url": f"u/{i}", "heading_path": ["T"], "text": t}) + "\n")


def test_second_load_uses_the_cache(tmp_path, monkeypatch):
    chunks, cache = tmp_path / "chunks.jsonl", tmp_path / "index.pkl"
    write_chunks(chunks, ["alpha beta", "gamma delta"])
    first = BM25Index.from_files([chunks], cache=cache)
    assert cache.is_file()

    # If from_files tried to build again, this would raise.
    monkeypatch.setattr(BM25Index, "__init__", lambda *a, **k: pytest.fail("index was rebuilt"))
    second = BM25Index.from_files([chunks], cache=cache)
    assert [h.chunk["id"] for h in second.search("alpha")] == [h.chunk["id"] for h in first.search("alpha")]


def test_changed_chunk_file_rebuilds(tmp_path):
    chunks, cache = tmp_path / "chunks.jsonl", tmp_path / "index.pkl"
    write_chunks(chunks, ["alpha beta"])
    BM25Index.from_files([chunks], cache=cache)
    write_chunks(chunks, ["alpha beta", "omega appears only after the change"])
    assert BM25Index.from_files([chunks], cache=cache).search("omega")


def test_broken_cache_is_ignored(tmp_path):
    chunks, cache = tmp_path / "chunks.jsonl", tmp_path / "index.pkl"
    write_chunks(chunks, ["alpha beta"])
    cache.write_bytes(b"not a pickle")
    assert BM25Index.from_files([chunks], cache=cache).search("alpha")

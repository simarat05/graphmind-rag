from __future__ import annotations

import json
from pathlib import Path

import pytest

from docs_samples import DOC_CHUNKS

CHUNKS_FILE = Path(__file__).resolve().parents[1] / "data" / "chunks.jsonl"


@pytest.mark.skipif(not CHUNKS_FILE.is_file(), reason="run src/ingest/load_docs.py first")
def test_samples_are_copied_from_the_real_chunks():
    by_url: dict[str, list[dict]] = {}
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_url.setdefault(row["url"], []).append(row)
    for sample in DOC_CHUNKS:
        real = by_url.get(sample["url"])
        assert real, f"no chunk has url {sample['url']}"
        assert any(sample["text"] in r["text"] and r["heading_path"] == sample["heading_path"]
                   and r["source_path"] == sample["source_path"] for r in real), sample["url"]

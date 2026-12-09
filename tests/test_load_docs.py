import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingest"))

import load_docs as ld  # noqa: E402

# Synthetic MDX for parser tests. It uses the docs' MDX syntax but states
# nothing about LiteLLM; the version number is a placeholder.
PAGE = """---
title: Example page
---
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Example page <SinceVersion v="9.9.9" />

Intro paragraph of the example page. Send <YOUR_API_KEY> in the header.

:::info[Heads up]
Admonition body text.
:::

## Setup {#setup-example}

<Tabs>
<TabItem value="py" label="Python SDK">

```python
print("example code")
```

</TabItem>
</Tabs>

## Setup

Second setup heading, which should get a -1 suffix on its anchor.
"""


def write(tmp_path, rel, text):
    p = tmp_path / "docs" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_page_route_rules():
    r = ld.page_route
    assert r(Path("index.md"), {"id": "index"}) == "/docs"
    assert r(Path("proxy/caching.md"), {}) == "/docs/proxy/caching"
    assert r(Path("proxy/alerting.md"), {"slug": "/proxy/alerts"}) == "/docs/proxy/alerts"
    assert r(Path("integrations/observability_index.md"), {"slug": "observability_integrations"}) \
        == "/docs/integrations/observability_integrations"
    assert r(Path("auto_router/index.md"), {}) == "/docs/auto_router"
    assert r(Path("a/b.md"), {"id": "c"}) == "/docs/a/c"
    assert r(Path("v1.2.0/index.md"), {}, "/release_notes") == "/release_notes/v1.2.0"


def test_clean_and_chunk(tmp_path):
    write(tmp_path, "guide/example.mdx", PAGE)
    write(tmp_path, "guide/_partial.mdx", "# hidden\n\nnot published")
    write(tmp_path, "guide/wip.md", "---\ndraft: true\n---\n# WIP\n\ntext")
    records, stats = ld.load_docs(tmp_path / "docs")

    assert stats["skipped_partial"] == 1 and stats["skipped_draft"] == 1
    assert {r["source_path"] for r in records} == {"docs/guide/example.mdx"}
    text = "\n".join(r["text"] for r in records)
    assert "import " not in text and "@theme" not in text
    assert ":::" not in text and "<Tabs" not in text and "<TabItem" not in text
    assert "<YOUR_API_KEY>" in text          # placeholders survive
    assert "Tab: Python SDK" in text          # tab label kept
    assert "Heads up" in text                 # admonition title kept
    assert "Admonition body text." in text
    assert 'print("example code")' in text    # code kept
    for r in records:
        assert r["text"].count("```") % 2 == 0
        assert r["title"] == "Example page (since LiteLLM v9.9.9)"
    urls = {r["url"] for r in records}
    base = "https://docs.litellm.ai/docs/guide/example"
    assert urls == {base}  # sections under 20 words merge into the chunk above
    assert "## Setup\n\nTab: Python SDK" in text

    h1, sections = ld.parse_page(PAGE.split("---\n", 2)[2], "example.mdx")
    assert h1 == "Example page (since LiteLLM v9.9.9)"
    assert [s.anchor for s in sections] == [None, "setup-example", "setup"]


def test_slugger_duplicates():
    s = ld.Slugger()
    assert s.slug("Quick Start!") == "quick-start"
    assert s.slug("Quick Start") == "quick-start-1"
    assert s.slug("Usage", explicit="custom") == "custom"


def test_jsx_comment_spanning_code_is_dropped():
    body = "Kept.\n\n{/*\n## Old section\n\n```python\nold()\n```\n*/}\n\nAlso kept."
    _, sections = ld.parse_page(body, "x.md")
    text = "\n".join(b.text for s in sections for b in s.blocks)
    assert "old()" not in text and "Old section" not in text
    assert "Kept." in text and "Also kept." in text


def test_model_roles_filled_only_when_known():
    roles = {"openai_small": "gpt-x"}
    assert ld.fill_model_roles('model="{{openai_small}}" {{ user_message }}', roles) \
        == 'model="gpt-x" {{ user_message }}'


def test_consecutive_tab_labels_do_not_chain():
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| row {i} word word | x y z |" for i in range(40))
    sec = ld.Section(path=["T"], anchor="t", blocks=[
        ld.Block("para", "Tab: Okta"), ld.Block("para", table),
        ld.Block("para", "Tab: Entra"), ld.Block("para", table)])
    units = ld.section_units(sec)
    # Each label sticks to its own table, never to the other label. The
    # tables may be split into pieces, depending on MAX_WORDS.
    assert units[0].startswith("Tab: Okta")
    assert any(u.startswith("Tab: Entra") for u in units)
    assert not any("Tab: Okta" in u and "Tab: Entra" in u for u in units)


def test_big_code_block_split_keeps_fences():
    code = "```python\n" + "\n".join(f"x{i} = {i}  # word word word" for i in range(400)) + "\n```"
    pieces = ld.split_block(ld.Block("code", code, "```", "python"))
    assert len(pieces) > 1
    for p in pieces:
        assert p.startswith("```python\n") and p.endswith("\n```")
        assert ld.word_count(p) <= ld.MAX_WORDS


def test_meta_records_the_docs_commit(tmp_path):
    import shutil
    import subprocess

    import pytest
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    docs = tmp_path / "docs"
    write(tmp_path, "page.md", PAGE)
    out = tmp_path / "chunks.jsonl"
    assert ld.main(["--docs-dir", str(docs), "--out", str(out)]) == 0
    meta = ld.json.loads(ld.meta_path(out).read_text(encoding="utf-8"))
    assert meta["docs_commit"] is None and meta["chunks"] > 0   # not a git checkout yet

    git = ["git", "-C", str(docs), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "snapshot"], check=True)
    head = subprocess.run(git[:3] + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert ld.main(["--docs-dir", str(docs), "--out", str(out)]) == 0
    assert ld.json.loads(ld.meta_path(out).read_text(encoding="utf-8"))["docs_commit"] == head


def test_chunk_ids_are_unique_across_docs_and_release_notes(tmp_path):
    # Both folders have an index.md; their chunks must not share an id.
    for folder in ("docs", "release_notes"):
        p = tmp_path / folder / "index.md"
        p.parent.mkdir(parents=True)
        p.write_text("# Home\n\nSome text for the index page of this folder.", encoding="utf-8")
    docs, _ = ld.load_docs(tmp_path / "docs")
    notes, _ = ld.load_docs(tmp_path / "release_notes", "/release_notes")
    ids = [r["id"] for r in docs + notes]
    assert len(ids) == len(set(ids))
    assert ids[0] == "docs/index#000" and notes[0]["id"] == "release_notes/index#000"

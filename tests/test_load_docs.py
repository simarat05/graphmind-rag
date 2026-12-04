import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingest"))

import load_docs as ld  # noqa: E402

PAGE = """---
title: Caching
---
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Caching <SinceVersion v="1.110.0" />

Intro paragraph about caching responses. Send <YOUR_API_KEY> in the header.

:::info[Heads up]
Redis is required for this feature to work across multiple proxy instances.
:::

## Setup {#setup-redis}

<Tabs>
<TabItem value="py" label="Python SDK">

```python
import litellm
litellm.cache = litellm.Cache(type="redis")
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
    write(tmp_path, "proxy/caching.mdx", PAGE)
    write(tmp_path, "proxy/_partial.mdx", "# hidden\n\nnot published")
    write(tmp_path, "proxy/wip.md", "---\ndraft: true\n---\n# WIP\n\ntext")
    records, stats = ld.load_docs(tmp_path / "docs")

    assert stats["skipped_partial"] == 1 and stats["skipped_draft"] == 1
    assert {r["source_path"] for r in records} == {"docs/proxy/caching.mdx"}
    text = "\n".join(r["text"] for r in records)
    assert "import " not in text.replace("import litellm", "")
    assert ":::" not in text and "<Tabs" not in text and "<TabItem" not in text
    assert "<YOUR_API_KEY>" in text          # placeholders survive
    assert "Tab: Python SDK" in text          # tab label kept
    assert "Heads up" in text                 # admonition title kept
    assert "Redis is required" in text
    for r in records:
        assert r["text"].count("```") % 2 == 0
        assert r["title"] == "Caching (since LiteLLM v1.110.0)"
    urls = {r["url"] for r in records}
    base = "https://docs.litellm.ai/docs/proxy/caching"
    assert urls == {base}  # sections under 20 words merge into the chunk above
    assert "## Setup\n\nTab: Python SDK" in text

    h1, sections = ld.parse_page(PAGE.split("---\n", 2)[2], "caching.mdx")
    assert h1 == "Caching (since LiteLLM v1.110.0)"
    assert [s.anchor for s in sections] == [None, "setup-redis", "setup"]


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
    assert len(units) == 2 and units[1].startswith("Tab: Entra")


def test_big_code_block_split_keeps_fences():
    code = "```python\n" + "\n".join(f"x{i} = {i}  # word word word" for i in range(400)) + "\n```"
    pieces = ld.split_block(ld.Block("code", code, "```", "python"))
    assert len(pieces) > 1
    for p in pieces:
        assert p.startswith("```python\n") and p.endswith("\n```")
        assert ld.word_count(p) <= ld.MAX_WORDS

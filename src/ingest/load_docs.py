"""Turn the LiteLLM Docusaurus docs into retrieval chunks.

Reads every published .md/.mdx page under --docs-dir, removes MDX-only syntax
(imports, admonition markers, JSX wrappers, comments) while keeping code blocks,
tab labels and version badges, splits each page on its headings, and packs the
paragraphs of each section into ~160-word chunks. A code fence is never cut in
two: an oversized code block is split at line boundaries and every piece gets
its own opening and closing fence.

Output: one JSON object per line in --out, with the keys
    id, url, title, heading_path, text, source_path

Next to it, <out stem>.meta.json records the docs snapshot the chunks came
from: the git commit of the docs clone, the folder, and the chunk count. The
docs stay frozen at that commit until the owner re-ingests on purpose, and
each ingest rewrites the chunk file whole, so no stale chunk survives.

URLs follow Docusaurus routing (front matter `slug` and `id`, index pages) and
end with the heading anchor Docusaurus generates, so a citation lands on the
section the chunk came from.
"""

from __future__ import annotations

import argparse
import json
import logging
import posixpath
import re
import subprocess
import sys
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger("load_docs")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = REPO_ROOT / "data" / "litellm-docs" / "docs"
DEFAULT_OUT = REPO_ROOT / "data" / "chunks.jsonl"

SITE_URL = "https://docs.litellm.ai"
ROUTE_BASE = "/docs"  # Docusaurus docs plugin default routeBasePath

TARGET_WORDS = 160  # pack units into a chunk until it would pass this (MiniLM reads ~256 word pieces)
MAX_WORDS = 240     # no single unit (paragraph, table, code piece) is longer
MIN_WORDS = 20      # sections shorter than this are merged into a neighbour


def word_count(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------
# Front matter and URLs
# --------------------------------------------------------------------------

FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*\r?$\n?", re.S | re.M)


def split_frontmatter(raw: str, where: str) -> tuple[dict, str]:
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1)) or {}
        if not isinstance(meta, dict):
            raise ValueError("front matter is not a mapping")
    except Exception as exc:  # malformed YAML should not stop the whole run
        log.warning("%s: unreadable front matter, ignored (%s)", where, exc)
        meta = {}
    return meta, raw[m.end():]


def page_route(rel: Path, meta: dict, base: str = ROUTE_BASE) -> str:
    """URL path Docusaurus serves a doc at, e.g. /docs/proxy/caching."""
    parts = rel.with_suffix("").parts
    dirs, stem = list(parts[:-1]), parts[-1]
    slug = meta.get("slug")
    if slug is not None:
        slug = str(slug).strip()
        route = slug if slug.startswith("/") else "/".join(["", *dirs, slug])
    elif stem.lower() in ("index", "readme") or (dirs and stem.lower() == dirs[-1].lower()):
        route = "/".join(["", *dirs])  # category index page
    else:
        route = "/".join(["", *dirs, str(meta.get("id", stem))])
    route = posixpath.normpath("/" + route.strip("/"))
    return base if route == "/" else base + route


def github_slug(text: str) -> str:
    """Heading anchor as github-slugger (used by Docusaurus) makes it."""
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


class Slugger:
    """Gives repeated headings the -1, -2 ... suffixes Docusaurus gives them."""

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}

    def slug(self, text: str, explicit: str | None = None) -> str:
        base = explicit or github_slug(text)
        result = base
        while result in self.seen:
            self.seen[base] += 1
            result = f"{base}-{self.seen[base]}"
        self.seen[result] = 0
        return result


# --------------------------------------------------------------------------
# MDX cleaning
# --------------------------------------------------------------------------

FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
EXPLICIT_ID_RE = re.compile(r"\s*\{#([\w-]+)\}\s*$")

IMPORT_RE = re.compile(r"^import\s[^\n]*?(?:\n[^\n]*?)*?['\"][^'\"\n]+['\"];?[ \t]*$", re.M)
EXPORT_RE = re.compile(r"^export\s+(?:const|let|var|function|default|class)\b[\s\S]*?(?=\n[ \t]*\n|\Z)", re.M)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
JSX_COMMENT_RE = re.compile(r"\{/\*.*?\*/\}", re.S)
ADMONITION_RE = re.compile(r"^[ \t]*:{3,}[ \t]*([A-Za-z]*)[ \t]*(?:\[(.*?)\]|(.*))?$", re.M)
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)\s]+(?:\s+\"[^\"]*\")?\)")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")
TAG_START_RE = re.compile(r"<(/?)([A-Za-z][\w.:-]*)(?=[\s/>])")
STANDALONE_BADGE_RE = re.compile(r"^[ \t]*<SinceVersion\b[^>]*/>[ \t]*$", re.M)
INLINE_BADGE_RE = re.compile(r"<SinceVersion\b[^>]*/>")
JSX_NAME_RE = re.compile(r"[A-Z][A-Za-z0-9]*(?:\.[A-Z][A-Za-z0-9]*)*")

# HTML tags that appear in the docs; anything else in <angle brackets> (such as
# <your-api-key> or <YOUR_KEY>) is a placeholder and is left alone.
BLOCK_HTML = {"div", "p", "br", "hr", "details", "summary", "table", "thead", "tbody",
              "tr", "td", "th", "ul", "ol", "li", "iframe", "video", "source", "img",
              "center", "section", "figure", "figcaption", "h1", "h2", "h3", "h4", "h5",
              "h6", "pre", "blockquote", "picture", "audio", "embed"}
INLINE_HTML = {"a", "span", "b", "i", "em", "strong", "code", "sup", "sub", "u", "kbd",
               "small", "mark", "font", "del", "s"}


def _attr(tag: str, name: str) -> str | None:
    m = re.search(name + r"""\s*=\s*(?:"([^"]*)"|'([^']*)'|\{\s*["'`]([^"'`]*)["'`]\s*\})""", tag)
    return next((g for g in m.groups() if g is not None), None) if m else None


def _tag_end(text: str, pos: int) -> int | None:
    """Index just past the '>' closing a tag, skipping quoted strings and {...}."""
    depth, quote = 0, None
    for i in range(pos, min(len(text), pos + 5000)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'`" and (depth or text[i - 1] == "="):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ">" and depth == 0:
            return i + 1
        elif ch == "\n" and depth == 0 and text.startswith("\n", i + 1):
            return None  # a blank line: this was never a tag
    return None


def _tag_replacement(name: str, closing: bool, tag: str) -> str:
    """Text that stands in for one JSX/HTML tag."""
    if closing:
        return "" if name.lower() in INLINE_HTML else "\n"
    if name == "TabItem":
        label = _attr(tag, "label") or _attr(tag, "value")
        return f"\n\nTab: {label}\n\n" if label else "\n"
    if name == "SinceVersion":  # same wording as the docs' src/remark/since-version.js
        v = _attr(tag, "v")
        return f"(since LiteLLM v{v.strip().lstrip('vV')})" if v else ""
    if name == "EnterpriseFeature":
        if re.search(r"\bfree\b", tag):
            return "\n\nFree Enterprise feature: available with the litellm[proxy] package or any litellm docker image. No Enterprise license is required.\n\n"
        feature = _attr(tag, "feature")
        subject = f"{feature} requires" if feature else "This feature requires"
        return f"\n\nEnterprise feature: {subject} a LiteLLM Enterprise license.\n\n"
    if name.lower() in INLINE_HTML:
        return ""
    return "\n"


def _strip_tags(text: str) -> str:
    out: list[str] = []
    i = 0
    while True:
        m = TAG_START_RE.search(text, i)
        if not m:
            out.append(text[i:])
            return "".join(out)
        closing, name = m.group(1) == "/", m.group(2)
        is_jsx = JSX_NAME_RE.fullmatch(name) and any(c.islower() for c in name)
        is_html = name.lower() in BLOCK_HTML or name.lower() in INLINE_HTML
        end = _tag_end(text, m.end()) if (is_jsx or (is_html and name.islower())) else None
        if end is None:
            out.append(text[i:m.end()])
            i = m.end()
            continue
        out.append(text[i:m.start()])
        out.append(_tag_replacement(name, closing, text[m.start():end]))
        i = end


def _clean_inline(text: str) -> str:
    """Strip tags, images and link targets outside inline code spans."""
    pieces, last = [], 0
    for m in INLINE_CODE_RE.finditer(text):
        pieces.append(_clean_plain(text[last:m.start()]))
        pieces.append(m.group(0))
        last = m.end()
    pieces.append(_clean_plain(text[last:]))
    return "".join(pieces)


def _clean_plain(text: str) -> str:
    text = IMAGE_RE.sub("", text)
    text = LINK_RE.sub(r"\1", text)
    return _strip_tags(text)


def _admonition(m: re.Match) -> str:
    title = (m.group(2) or m.group(3) or "").strip()
    return f"\n**{title}**\n" if title else "\n"


def _standalone_badge(m: re.Match) -> str:
    v = _attr(m.group(0), "v")
    return f"Available in LiteLLM v{v.strip().lstrip('vV')} and later." if v else ""


def clean_prose(text: str) -> str:
    text = STANDALONE_BADGE_RE.sub(_standalone_badge, text)
    text = HTML_COMMENT_RE.sub("", text)
    text = JSX_COMMENT_RE.sub("", text)
    text = IMPORT_RE.sub("", text)
    text = EXPORT_RE.sub("", text)
    text = ADMONITION_RE.sub(_admonition, text)
    text = _clean_inline(text)
    lines = [ln.rstrip() for ln in text.split("\n")]
    # Drop lines left holding only JSX punctuation, e.g. "}" or "/>"
    lines = [ln for ln in lines if not ln.strip() or not re.fullmatch(r"[{}()/>\[\],;]+", ln.strip())]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


# --------------------------------------------------------------------------
# Parsing a page into sections of blocks
# --------------------------------------------------------------------------

@dataclass
class Block:
    kind: str        # "para" | "code"
    text: str        # for code: the fenced block including its fences
    fence: str = ""  # for code: the fence marker, e.g. ``` or ````
    info: str = ""   # for code: the info string, e.g. python


@dataclass
class Section:
    path: list[str]          # headings below the page title
    anchor: str | None
    blocks: list[Block] = field(default_factory=list)


def _dedent(line: str, n: int) -> str:
    strip = len(line) - len(line.lstrip(" \t"))
    return line[min(n, strip):]


def segments(body: str, where: str) -> list[tuple]:
    """Split a page into ("text", str) and ("code", fence, info, code) segments."""
    out: list[tuple] = []
    buf: list[str] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        # A {/* ... */} comment can wrap headings and whole code blocks; it is
        # not rendered, so drop it before fences are looked for.
        if lines[i].lstrip().startswith("{/*") and "*/}" not in lines[i]:
            j = i + 1
            while j < len(lines) and "*/}" not in lines[j]:
                j += 1
            if j < len(lines):
                rest = lines[j].split("*/}", 1)[1]
                lines[j] = rest
                i = j if rest.strip() else j + 1
                continue
            log.warning("%s: {/* comment never closed; kept as text", where)
        m = FENCE_RE.match(lines[i])
        if m and not (m.group(2)[0] == "`" and "`" in m.group(3)):
            if buf:
                out.append(("text", "\n".join(buf)))
                buf = []
            indent, fence, info = m.groups()
            close = re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{%d,}[ \t]*$" % len(fence))
            code: list[str] = []
            i += 1
            while i < len(lines) and not close.match(lines[i]):
                code.append(_dedent(lines[i], len(indent)))
                i += 1
            if i >= len(lines):
                log.warning("%s: code fence opened but never closed; treating rest of page as code", where)
            out.append(("code", fence, info.strip(), "\n".join(code).strip("\n")))
            i += 1
            continue
        buf.append(lines[i])
        i += 1
    if buf:
        out.append(("text", "\n".join(buf)))
    return out


def _plain_heading(raw: str) -> str:
    text = _clean_inline(raw)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(\*\*|__|\*|~~)(.+?)\1", r"\2", text)
    return re.sub(r"\s+", " ", text).strip()


def heading_text(raw: str) -> tuple[str, str]:
    """(display text, anchor source). Badges show in the text, not the anchor."""
    m = EXPLICIT_ID_RE.search(raw)
    if m:
        return _plain_heading(raw[:m.start()]), m.group(1)
    return _plain_heading(raw), github_slug(_plain_heading(INLINE_BADGE_RE.sub("", raw)))


def parse_page(body: str, where: str) -> tuple[str | None, list[Section]]:
    """Return (first H1 text or None, sections in page order)."""
    slugger = Slugger()
    sections = [Section(path=[], anchor=None)]
    stack: list[tuple[int, str]] = []
    h1: str | None = None
    first_block_seen = False

    for seg in segments(body, where):
        if seg[0] == "code":
            _, fence, info, code = seg
            if code.strip():
                text = f"{fence}{info}\n{code}\n{fence}"
                sections[-1].blocks.append(Block("code", text, fence, info))
                first_block_seen = True
            continue
        para: list[str] = []

        def flush() -> None:
            t = "\n".join(para).strip()
            para.clear()
            if t:
                sections[-1].blocks.append(Block("para", t))

        for line in clean_prose(seg[1]).split("\n"):
            hm = HEADING_RE.match(line)
            if hm:
                flush()
                level = len(hm.group(1))
                text, anchor_base = heading_text(hm.group(2))
                anchor = slugger.slug(text, anchor_base)
                if level == 1 and h1 is None and not first_block_seen and not stack:
                    h1 = text  # the page title; not a section of its own
                    continue
                first_block_seen = True
                stack = [(lv, t) for lv, t in stack if lv < level] + [(level, text)]
                sections.append(Section(path=[t for _, t in stack], anchor=anchor))
            elif line.strip():
                para.append(line)
                first_block_seen = True
            else:
                flush()
        flush()
    return h1, sections


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def _split_words(text: str, limit: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]


def _group_lines(lines: list[str], limit: int, header: list[str] | None = None) -> list[str]:
    header = header or []
    budget = max(1, limit - word_count("\n".join(header)))
    groups, cur, cw = [], [], 0
    for ln in lines:
        w = word_count(ln)
        if cur and cw + w > budget:
            groups.append(cur)
            cur, cw = [], 0
        cur.append(ln)
        cw += w
    if cur:
        groups.append(cur)
    return ["\n".join(header + g) for g in groups]


def split_block(block: Block, limit: int = MAX_WORDS) -> list[str]:
    """Split a block into pieces of at most ~limit words, keeping fences whole."""
    if word_count(block.text) <= limit:
        return [block.text]
    if block.kind == "code":
        inner = block.text.split("\n")[1:-1]
        open_line = f"{block.fence}{block.info}"
        return [f"{open_line}\n{body}\n{block.fence}" for body in _group_lines(inner, limit - 2)]
    lines = block.text.split("\n")
    if len(lines) > 2 and lines[0].lstrip().startswith("|") and re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", lines[1]):
        return _group_lines(lines[2:], limit, header=lines[:2])  # table: repeat header
    if len(lines) > 1:
        units = lines
    else:
        units = re.split(r"(?<=[.!?])\s+", block.text)
    out: list[str] = []
    for u in units:
        out.extend(_split_words(u, limit) if word_count(u) > limit else [u])
    return _group_lines(out, limit)


def _is_sticky(text: str) -> bool:
    """A short lead-in that belongs with whatever follows it."""
    return text.startswith("Tab: ") or (word_count(text) <= 25 and text.rstrip().endswith(":")) \
        or re.fullmatch(r"\*\*[^*]+\*\*", text) is not None


def section_units(sec: Section) -> list[str]:
    units: list[str] = []
    pending = ""
    for block in sec.blocks:
        pieces = split_block(block)
        # Judge the block itself; a lead-in already glued on must not make it sticky.
        sticky = block.kind == "para" and len(pieces) == 1 and _is_sticky(pieces[0])
        if pending:
            pieces[0] = pending + "\n\n" + pieces[0]
            pending = ""
        if sticky:
            pending = pieces[0]  # consecutive lead-ins chain onto the next block
        else:
            units.extend(pieces)
    if pending:
        units.append(pending)
    return units


def pack(units: list[str], target: int = TARGET_WORDS) -> list[str]:
    chunks: list[list[str]] = []
    cur: list[str] = []
    cw = 0
    for u in units:
        w = word_count(u)
        if cur and cw + w > target:
            chunks.append(cur)
            cur, cw = [], 0
        cur.append(u)
        cw += w
    if cur:
        # Fold a runt tail into the previous chunk when it still fits.
        if chunks and cw < MIN_WORDS and word_count("\n\n".join(chunks[-1])) + cw <= MAX_WORDS:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return ["\n\n".join(c) for c in chunks]


@dataclass
class Chunk:
    path: list[str]
    anchor: str | None
    text: str


def chunk_page(sections: list[Section]) -> list[Chunk]:
    out: list[Chunk] = []
    carry = ""  # a tiny section waiting to be prepended to the next one
    for sec in sections:
        units = section_units(sec)
        if not units:
            continue  # heading with nothing under it before the next heading
        heading = f"{'#' * min(6, len(sec.path) + 1)} {sec.path[-1]}\n\n" if sec.path else ""
        size = sum(word_count(u) for u in units)
        if size < MIN_WORDS:
            text = heading + "\n\n".join(units)
            if out and word_count(out[-1].text) + word_count(text) <= MAX_WORDS:
                out[-1].text += "\n\n" + text  # same page, just below the previous chunk
            else:
                carry = (carry + "\n\n" + text).strip()
            continue
        for n, text in enumerate(pack(units)):
            if carry and n == 0:
                text, carry = carry + "\n\n" + heading + text, ""
            out.append(Chunk(sec.path, sec.anchor, text))
    if carry:
        if out:
            out[-1].text += "\n\n" + carry
        else:
            out.append(Chunk([], None, carry))
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

MODEL_TOKEN_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def load_model_roles(docs_dir: Path) -> dict[str, str]:
    """docs-models.json: the values the site's build puts in place of {{role}}."""
    path = docs_dir.parent / "docs-models.json"
    if not path.is_file():
        log.warning("%s not found; {{model}} placeholders will stay unfilled", path)
        return {}
    return {k: str(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def fill_model_roles(text: str, roles: dict[str, str]) -> str:
    """Same rule as src/remark/docs-models.js: only known roles are replaced;
    other {{name}} tokens are prompt-template placeholders and stay."""
    return MODEL_TOKEN_RE.sub(lambda m: roles.get(m.group(1), m.group(0)), text)


def is_published(rel: Path) -> bool:
    """Docusaurus skips _partials, _folders and test files."""
    if any(p.startswith("_") for p in rel.parts):
        return False
    return not (".test." in rel.name or "__tests__" in rel.parts)


def load_docs(docs_dir: Path, route_base: str = ROUTE_BASE) -> tuple[list[dict], dict]:
    stats = {"files": 0, "skipped_partial": 0, "skipped_draft": 0, "empty": 0}
    records: list[dict] = []
    roles = load_model_roles(docs_dir)
    files = sorted(p for p in docs_dir.rglob("*") if p.suffix in (".md", ".mdx") and p.is_file())
    for path in files:
        rel = path.relative_to(docs_dir)
        where = rel.as_posix()
        if not is_published(rel):
            stats["skipped_partial"] += 1
            continue
        raw = path.read_bytes().decode("utf-8-sig", errors="replace")
        if "�" in raw:
            log.warning("%s: invalid UTF-8 bytes replaced", where)
        meta, body = split_frontmatter(raw, where)
        if meta.get("draft") is True:
            stats["skipped_draft"] += 1
            continue
        stats["files"] += 1
        body = fill_model_roles(body, roles)

        h1, sections = parse_page(body, where)
        title = h1 or meta.get("title") or meta.get("sidebar_label") or rel.stem
        title = str(title).strip()
        page_url = SITE_URL + page_route(rel, meta, route_base)
        source = (Path(docs_dir.name) / rel).as_posix()

        chunks = chunk_page(sections)
        if not chunks:
            stats["empty"] += 1
            log.info("%s: no text after cleaning, skipped", where)
            continue
        # Start ids with the folder name, so docs/index.md and
        # release_notes/index.md never share an id.
        doc_id = (Path(docs_dir.name) / rel).with_suffix("").as_posix()
        for n, c in enumerate(chunks):
            records.append({
                "id": f"{doc_id}#{n:03d}",
                "url": page_url + (f"#{c.anchor}" if c.anchor else ""),
                "title": title,
                "heading_path": [title, *c.path],
                "text": c.text.strip(),
                "source_path": source,
            })
    return records, stats


def snapshot_commit(docs_dir: Path) -> str | None:
    """The git commit the docs clone is at, or None if it is not a git checkout."""
    try:
        out = subprocess.run(["git", "-C", str(docs_dir), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else None


def meta_path(out: Path) -> Path:
    """data/chunks.jsonl -> data/chunks.meta.json"""
    return out.with_name(out.stem + ".meta.json")


def write_meta(out: Path, docs_dir: Path, route_base: str, n_chunks: int) -> dict:
    commit = snapshot_commit(docs_dir)
    if commit is None:
        log.warning("%s is not a git checkout; the docs snapshot commit is not recorded", docs_dir)
    meta = {
        "docs_commit": commit,
        "docs_dir": docs_dir.as_posix(),
        "route_base": route_base,
        "chunks": n_chunks,
        "target_words": TARGET_WORDS,
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path(out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR,
                    help="folder holding the .md/.mdx docs (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="JSONL file to write (default: %(default)s)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--route-base", default=ROUTE_BASE,
                    help="URL prefix the folder is served under, e.g. /release_notes")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    if not args.docs_dir.is_dir():
        log.error("docs dir not found: %s", args.docs_dir)
        return 1
    records, stats = load_docs(args.docs_dir, args.route_base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = write_meta(args.out, args.docs_dir, args.route_base, len(records))
    print(f"docs snapshot: {meta['docs_commit'] or 'unknown (not a git checkout)'}")
    print(f"pages: {stats['files']}  chunks: {len(records)}  "
          f"skipped partials: {stats['skipped_partial']}  drafts: {stats['skipped_draft']}  "
          f"empty: {stats['empty']}  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

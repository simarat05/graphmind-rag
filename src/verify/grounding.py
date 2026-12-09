"""Checks that keep answers inside the docs.

Three gates, cheapest first:

1. check_question: every exact identifier the question names (snake_case
   parameters, ENV_VARS, --flags, x-headers, `backticked` terms) must occur
   somewhere in the docs. A parameter the docs never mention gets
   "I don't know" before any model call, so it can't be invented.
2. check_retrieval: the retrieved chunks must cover most of the question's
   rare terms (weighted by IDF). Off-topic questions fail here.
3. check_answer (the citation gate, plain code): every citation must be a
   whole number pointing at one of the chunks the answering model was given,
   each cited chunk must have a docs.litellm.ai URL, every [n] marker must be
   cited, and every identifier in the answer must occur in the cited chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from retrieval.bm25 import BM25Index, Hit, tokenize

BACKTICK_RE = re.compile(r"`([^`\n]+)`")
SNAKE_RE = re.compile(r"(?<![\w/.-])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+(?![\w])")
FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9_-]*")
HEADER_RE = re.compile(r"(?<![\w-])x-[a-z0-9]+(?:-[a-z0-9]+)+", re.I)
DOTTED_RE = re.compile(r"(?<![\w.])litellm(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
WORD_RE = re.compile(r"[a-z0-9]+(?:[_.\-/:][a-z0-9]+)*")

# Words that say nothing about whether the docs cover a topic.
GENERIC = frozenset("""
litellm llm llms docs doc documentation support supports supported work works way
set setup configure configuration config option options parameter parameters param
params value values feature features available example get make need want call
calls request requests model models proxy sdk python yes
""".split())

MIN_COVERAGE = 0.6
DOCS_SITE = "https://docs.litellm.ai/"


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def identifiers(text: str) -> list[str]:
    """Exact names a reader would copy into code or config."""
    found: list[str] = []
    for m in BACKTICK_RE.finditer(text):
        found.extend(w for w in WORD_RE.findall(m.group(1).lower()) if len(w) > 2)
    for rx in (SNAKE_RE, FLAG_RE, HEADER_RE, DOTTED_RE):
        found.extend(m.group(0).lower().lstrip("-") for m in rx.finditer(text))
    return list(dict.fromkeys(found))


def check_question(question: str, index: BM25Index) -> Verdict:
    unknown = [i for i in identifiers(question)
               if not index.knows(i) and not all(index.knows(p) for p in tokenize(i))]
    if unknown:
        return Verdict(False, [f"`{u}` does not appear anywhere in the LiteLLM docs" for u in unknown])
    return Verdict(True)


def check_retrieval(question: str, hits: list[Hit], index: BM25Index,
                    min_coverage: float = MIN_COVERAGE) -> Verdict:
    if not hits:
        return Verdict(False, ["no docs chunk matches the question"])
    terms = [t for t in dict.fromkeys(tokenize(question)) if t not in GENERIC]
    if not terms:
        return Verdict(True)
    max_idf = max(index.idf.values())
    retrieved = set().union(*(set(tokenize(h.chunk["text"] + " " + " ".join(h.chunk["heading_path"])))
                              for h in hits))
    weight = {t: index.idf.get(t, max_idf) for t in terms}
    covered = sum(w for t, w in weight.items() if t in retrieved)
    coverage = covered / sum(weight.values())
    if coverage < min_coverage:
        missing = [t for t in terms if t not in retrieved]
        return Verdict(False, [f"retrieved docs cover {coverage:.0%} of the question "
                               f"(missing: {', '.join(missing[:6])})"])
    return Verdict(True)


def check_answer(answer: str, citations: list, sources: list[dict]) -> Verdict:
    """`sources` must be exactly the chunks the model was given, numbered from 1."""
    if not isinstance(citations, list):
        return Verdict(False, [f"citations {citations!r} are not a list of whole numbers"])
    not_int = [c for c in citations if not isinstance(c, int) or isinstance(c, bool)]
    if not_int:
        return Verdict(False, [f"citations {not_int!r} are not whole numbers"])
    citations = sorted(set(citations))
    reasons: list[str] = []
    if not citations:
        reasons.append("answer cites no source")
    bad = [c for c in citations if not 1 <= c <= len(sources)]
    if bad:
        reasons.append(f"citations {bad} point at no provided source")
    no_url = [c for c in citations if 1 <= c <= len(sources)
              and not str(sources[c - 1].get("url", "")).startswith(DOCS_SITE)]
    if no_url:
        reasons.append(f"cited sources {no_url} have no docs page: not a docs.litellm.ai URL")
    markers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    if markers - set(citations):
        reasons.append(f"markers {sorted(markers - set(citations))} are not in the citation list")
    cited_text = " ".join(sources[c - 1]["text"] + " " + " ".join(sources[c - 1]["heading_path"])
                          for c in citations if 1 <= c <= len(sources)).lower()
    unsupported = [i for i in identifiers(answer) if i not in cited_text]
    if unsupported:
        reasons.append(f"names not found in the cited docs: {', '.join(unsupported[:6])}")
    return Verdict(not reasons, reasons)

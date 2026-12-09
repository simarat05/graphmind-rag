"""Check each claim in a drafted answer against the docs chunks it cites.

The answering model never grades itself. A purpose-built NLI model does:
natural language inference takes a passage (the premise) and a sentence (the
hypothesis) and gives three probabilities: the passage supports the sentence
(entailment), contradicts it, or neither (neutral). The default model is
cross-encoder/nli-deberta-v3-small, small enough for a CPU; NLI_MODEL picks
another.

How an answer is checked:

1. split_claims() splits it into claims: sentences that state a fact. Code
   blocks, greetings, lead-ins ending in ":" and sentences saying what the
   docs don't cover are not checked. Each claim keeps its own [n] markers; a
   factual sentence with no marker is checked against every chunk the answer
   cites.
2. Each claim is scored against its cited chunks. The NLI model reads at most
   512 word pieces, so each chunk is read in overlapping windows of
   WINDOW_WORDS words, and also one sentence at a time (the model often
   misses a sentence buried in a longer passage). When a claim cites several
   chunks, they are also read joined together, in windows that cross chunk
   boundaries, so a claim may rest on more than one chunk. A claim's support
   is its best entailment probability over all of these. Contradiction is
   judged on whole windows only: a lone sentence often seems to contradict
   a claim that the full passage supports.
3. The answer passes only if every claim's support is at least FLOOR and the
   mean support is at least THRESHOLD. One unsupported sentence fails the
   whole answer.
4. If one cited chunk on its own supports a claim and another cited chunk
   contradicts it (contradiction at least CONFLICT), the docs disagree. The
   checker does not pick a side: the answer fails, with the conflict as the
   reason. A claim that only the chunks read together support is never a
   conflict: one chunk alone not stating all of it is not a disagreement.

FLOOR and CONFLICT were chosen with eval/claims.jsonl (see eval/RESULTS.md,
step 5). THRESHOLD, the mean over an answer's claims, can only be tuned on
real drafted answers and is still a starting value.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
FLOOR = 0.5        # every claim needs at least this support
THRESHOLD = 0.7    # the mean support over all claims needs at least this
CONFLICT = 0.9     # a cited chunk contradicting a supported claim this strongly is a conflict
WINDOW_WORDS = 150
STRIDE_WORDS = 75

# Takes (premise, hypothesis) pairs; returns, per pair, the probabilities of
# "entailment", "contradiction" and "neutral". Tests pass a fake one.
NLIFn = Callable[[Sequence[tuple[str, str]]], list[dict[str, float]]]

FENCE_RE = re.compile(r"^\s*(```|~~~).*?^\s*\1[^\n]*$", re.S | re.M)
MARKER_RE = re.compile(r"\[(\d+)\]")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[*_])")
BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#{1,6})\s+")
FILLER_RE = re.compile(r"^(sure|certainly|of course|great question|hope this helps|i hope|"
                       r"here(?:'s| is| are)\b.*(?:example|snippet|how)|for example\b)", re.I)
# "The docs don't cover X": a statement about the docs, not about LiteLLM.
COVERAGE_RE = re.compile(r"\b(docs?|documentation|sources?|excerpts?|provided)\b[^.]*"
                         r"\b(do not|don't|does not|doesn't|not|no)\b[^.]*"
                         r"\b(cover|covered|mention|mentioned|say|state|describe|explain|specify|include|answer)", re.I)


@dataclass
class Claim:
    text: str
    citations: list[int] = field(default_factory=list)  # its own [n] markers


@dataclass
class ClaimResult:
    claim: str
    sources: list[int]               # the chunks it was checked against
    support: float                   # best entailment probability
    contradiction: float             # strongest contradiction by any one cited chunk
    supported_by: list[int] = field(default_factory=list)
    contradicted_by: list[int] = field(default_factory=list)


@dataclass
class ClaimReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    claims: list[ClaimResult] = field(default_factory=list)
    conflict: bool = False
    score: float | None = None       # mean support; None when nothing needed checking


def split_claims(answer: str) -> list[Claim]:
    """The sentences of an answer that state a fact, each with its own markers."""
    text = FENCE_RE.sub("\n", answer)
    claims: list[Claim] = []
    for line in text.splitlines():
        line = BULLET_RE.sub("", line).strip()
        if not line:
            continue
        for sentence in SENTENCE_END_RE.split(line):
            cites = [int(n) for n in MARKER_RE.findall(sentence)]
            plain = re.sub(r"\s+", " ", MARKER_RE.sub("", sentence)).strip()
            plain = re.sub(r"\s+([.,;:!?])", r"\1", plain)
            plain = re.sub(r":[.!?]$", ":", plain)  # "first: [1]." is still a lead-in
            if (len(plain.split()) < 3 or plain.endswith(":") or FILLER_RE.match(plain)
                    or COVERAGE_RE.search(plain) or re.fullmatch(r"`[^`]*`[.]?", plain)):
                continue
            claims.append(Claim(plain, cites))
    return claims


def windows(text: str, size: int = WINDOW_WORDS, stride: int = STRIDE_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    starts = list(range(0, len(words) - size + 1, stride))
    if starts[-1] + size < len(words):
        starts.append(len(words) - size)  # the tail is always read
    return [" ".join(words[s:s + size]) for s in starts]


def sentences(text: str) -> list[str]:
    """A chunk's prose sentences, for sentence-level reading. Code is left out."""
    prose = FENCE_RE.sub("\n", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", prose)
    return [p.strip() for p in parts if len(p.split()) >= 3]


def premise_text(chunk: dict) -> str:
    return " > ".join(chunk.get("heading_path") or []) + "\n\n" + chunk["text"]


class ClaimChecker:
    def __init__(self, nli: NLIFn, threshold: float = THRESHOLD, floor: float = FLOOR,
                 conflict: float = CONFLICT) -> None:
        self.nli = nli
        self.threshold, self.floor, self.conflict = threshold, floor, conflict

    def check(self, answer: str, citations: list[int], chunks: list[dict]) -> ClaimReport:
        """`citations` and `chunks` as check_answer() accepted them (numbered from 1)."""
        claims = split_claims(answer)
        if not claims:
            return ClaimReport(True, claims=[])
        valid = [c for c in citations if 1 <= c <= len(chunks)]

        # One batch of (premise window, claim) pairs for the whole answer.
        pairs: list[tuple[str, str]] = []
        # (claim index, chunk number or 0 for joined, whole window or single sentence)
        owners: list[tuple[int, int, bool]] = []
        claim_sources: list[list[int]] = []
        for ci, claim in enumerate(claims):
            sources = [n for n in dict.fromkeys(claim.citations) if n in valid] or valid
            claim_sources.append(sources)
            for n in sources:
                for w in windows(premise_text(chunks[n - 1])):
                    pairs.append((w, claim.text))
                    owners.append((ci, n, True))
                for sent in sentences(chunks[n - 1]["text"]):
                    pairs.append((sent, claim.text))
                    owners.append((ci, n, False))
            if len(sources) > 1:
                joined = "\n\n".join(premise_text(chunks[n - 1]) for n in sources)
                for w in windows(joined):
                    pairs.append((w, claim.text))
                    owners.append((ci, 0, True))
        scores = self.nli(pairs)
        if len(scores) != len(pairs):
            raise RuntimeError(f"the NLI model scored {len(scores)} of {len(pairs)} pairs")

        results: list[ClaimResult] = []
        for ci, claim in enumerate(claims):
            entail: dict[int, float] = {}
            contra: dict[int, float] = {}
            for (owner, n, whole), sc in zip(owners, scores):
                if owner != ci:
                    continue
                entail[n] = max(entail.get(n, 0.0), float(sc["entailment"]))
                if whole:
                    contra[n] = max(contra.get(n, 0.0), float(sc["contradiction"]))
            per_chunk = claim_sources[ci]
            results.append(ClaimResult(
                claim=claim.text,
                sources=claim_sources[ci],
                support=max(entail.values(), default=0.0),
                contradiction=max((contra[n] for n in per_chunk), default=0.0),
                supported_by=[n for n in per_chunk if entail.get(n, 0.0) >= self.floor],
                contradicted_by=[n for n in per_chunk if contra.get(n, 0.0) >= self.conflict],
            ))
        return self._verdict(results)

    def _verdict(self, results: list[ClaimResult]) -> ClaimReport:
        score = sum(r.support for r in results) / len(results)
        conflicts = [r for r in results
                     if r.supported_by and set(r.contradicted_by) - set(r.supported_by)]
        if conflicts:
            reasons = [f"the docs disagree: {_refs(r.supported_by)} support "
                       f"\"{r.claim}\" but {_refs(sorted(set(r.contradicted_by) - set(r.supported_by)))} "
                       f"contradict it" for r in conflicts]
            return ClaimReport(False, reasons, results, conflict=True, score=score)
        reasons = []
        for r in results:
            if r.support < self.floor:
                why = f"not supported by its cited docs {_refs(r.sources)}"
                if r.contradicted_by:
                    why = f"contradicted by {_refs(r.contradicted_by)}"
                reasons.append(f"\"{r.claim}\" is {why} (support {r.support:.2f})")
        if not reasons and score < self.threshold:
            reasons.append(f"claim support averages {score:.2f}, below the {self.threshold:.2f} needed")
        return ClaimReport(not reasons, reasons, results, score=score)


def _refs(numbers: list[int]) -> str:
    return " ".join(f"[{n}]" for n in numbers)


class CrossEncoderNLI:
    """The NLI model, loaded on first use, on the CPU by default."""

    def __init__(self, model_name: str | None = None, device: str = "cpu") -> None:
        self.model_name = model_name or os.environ.get("NLI_MODEL") or NLI_MODEL
        self.device = device
        self._model = None
        self._labels: list[str] = []

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder  # slow import; only when needed
            self._model = CrossEncoder(self.model_name, device=self.device)
            id2label = self._model.model.config.id2label
            self._labels = [id2label[i].lower() for i in range(len(id2label))]
            if {"entailment", "contradiction", "neutral"} - set(self._labels):
                raise RuntimeError(f"{self.model_name} is not an NLI model (labels {self._labels})")
        probs = self._model.predict(list(pairs), apply_softmax=True, batch_size=16,
                                    show_progress_bar=False)
        return [{label: float(p) for label, p in zip(self._labels, row)} for row in probs]

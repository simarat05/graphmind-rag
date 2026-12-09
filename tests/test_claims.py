from __future__ import annotations

import pytest

from docs_samples import FALLBACKS, REDIS, RETRIES
from verify.claims import ClaimChecker, split_claims, windows

SOURCES = [RETRIES, REDIS, FALLBACKS]
# Sentences copied from the sample chunks.
RETRY_FACT = "`num_retries` is the number of extra attempts after the first one"
REDIS_FACT = "Set either `REDIS_URL` or the `REDIS_HOST` in your os environment, to enable caching"


class FakeNLI:
    """Stands in for the NLI model. Each rule: if every needle is in the
    premise and the hypothesis contains `claim`, answer `label`. Anything else
    is neutral. Records the pairs it scored."""

    def __init__(self, *rules):
        self.rules = rules
        self.pairs = []

    def __call__(self, pairs):
        self.pairs.extend(pairs)
        out = []
        for premise, hypothesis in pairs:
            label = "neutral"
            for needles, claim, lab in self.rules:
                if claim in hypothesis and all(n in premise for n in needles):
                    label = lab
                    break
            p = {"entailment": 0.02, "contradiction": 0.02, "neutral": 0.02}
            p[label] = 0.96
            out.append(p)
        return out


def entails(chunk, claim):
    return ((chunk["text"][:40],), claim, "entailment")


def test_split_claims_keeps_facts_and_their_markers():
    answer = ("Sure! Here is how it works:\n"
              f"- {RETRY_FACT} [1].\n"
              "```yaml\nnum_retries: 3\n```\n"
              f"{REDIS_FACT} [2]. The docs don't cover retries for Redis.\n"
              "Example:")
    claims = split_claims(answer)
    assert [c.text for c in claims] == [RETRY_FACT + ".", REDIS_FACT + "."]
    assert [c.citations for c in claims] == [[1], [2]]


def test_windows_cover_the_whole_text():
    text = " ".join(f"w{i}" for i in range(400))
    ws = windows(text, size=150, stride=75)
    assert ws[0].startswith("w0 ") and ws[-1].endswith("w399")
    assert all(len(w.split()) == 150 for w in ws)
    assert windows("short text") == ["short text"]


def test_supported_answer_passes():
    nli = FakeNLI(entails(RETRIES, "extra attempts"), entails(REDIS, "REDIS_HOST"))
    report = ClaimChecker(nli).check(f"{RETRY_FACT} [1]. {REDIS_FACT} [2].", [1, 2], SOURCES)
    assert report.ok and report.score == pytest.approx(0.96)
    assert [r.supported_by for r in report.claims] == [[1], [2]]
    # Each claim is checked only against its own cited chunk.
    assert all(REDIS["text"][:40] not in p for p, h in nli.pairs if "extra attempts" in h)


def test_one_unsupported_sentence_fails_the_whole_answer():
    nli = FakeNLI(entails(RETRIES, "extra attempts"))
    invented = "Retries wait ten seconds between attempts."
    report = ClaimChecker(nli).check(f"{RETRY_FACT} [1]. {invented} [1].", [1], SOURCES)
    assert not report.ok and not report.conflict
    assert invented in report.reasons[0] and "not supported" in report.reasons[0]


def test_contradicted_claim_says_so():
    nli = FakeNLI(((RETRIES["text"][:40],), "unlimited", "contradiction"))
    report = ClaimChecker(nli).check("`num_retries` can be unlimited [1].", [1], SOURCES)
    assert not report.ok and "contradicted by [1]" in report.reasons[0]


def test_disagreeing_docs_are_a_conflict_not_a_choice():
    claim = "Fallbacks retry with different models when the primary model fails"
    nli = FakeNLI(entails(FALLBACKS, "Fallbacks retry"),
                  ((REDIS["text"][:40],), "Fallbacks retry", "contradiction"))
    report = ClaimChecker(nli).check(f"{claim} [2][3].", [2, 3], SOURCES)
    assert not report.ok and report.conflict
    assert "the docs disagree" in report.reasons[0] and "[3] support" in report.reasons[0]
    assert "[2] contradict" in report.reasons[0]


def test_claim_may_rest_on_two_chunks_read_together():
    claim = "Retries and Redis caching can both be configured"
    # Supported only by a premise holding both chunks.
    nli = FakeNLI(((RETRIES["text"][:40], REDIS["text"][:40]), "Retries and Redis", "entailment"))
    report = ClaimChecker(nli).check(f"{claim} [1][2].", [1, 2], SOURCES)
    assert report.ok and report.claims[0].supported_by == []   # neither chunk alone


def test_sentence_without_marker_is_checked_against_all_cited_chunks():
    nli = FakeNLI(entails(REDIS, "REDIS_HOST"))
    report = ClaimChecker(nli).check(f"{RETRY_FACT} [1]. {REDIS_FACT}.", [1, 2], SOURCES)
    assert report.claims[1].sources == [1, 2]
    assert not report.ok and RETRY_FACT in report.reasons[0]   # the first claim has no support here


def test_low_mean_support_fails_even_above_the_floor():
    def nli(pairs):
        return [{"entailment": 0.6, "contradiction": 0.1, "neutral": 0.3} for _ in pairs]
    report = ClaimChecker(nli, threshold=0.7, floor=0.5).check(f"{RETRY_FACT} [1].", [1], SOURCES)
    assert not report.ok and "below the 0.70 needed" in report.reasons[0]


def test_answer_with_nothing_to_check_passes_without_calling_the_model():
    nli = FakeNLI()
    report = ClaimChecker(nli).check("```yaml\nnum_retries: 3\n```", [1], SOURCES)
    assert report.ok and report.score is None and nli.pairs == []


def test_wrong_number_of_scores_raises():
    with pytest.raises(RuntimeError):
        ClaimChecker(lambda pairs: []).check(f"{RETRY_FACT} [1].", [1], SOURCES)

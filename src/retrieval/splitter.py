"""Split a question into the separate questions it asks, with a local model.

"How do I deploy the proxy with Docker and expose Prometheus metrics?" asks
two things. Searched as one question, the chunks about one part can crowd out
the other. Split into sub-questions, each part gets its own search.

A small local model (Ollama, llama3.2:3b by default) does the split and must
return strict JSON: {"sub_questions": ["...", "..."]}. A bad split must never
break the pipeline, so the split counts as broken, and the pipeline goes on
with the original question alone, when:

- the model call fails or times out,
- the reply is not valid JSON in that shape,
- the list is empty,
- it holds more than MAX_SUB_QUESTIONS sub-questions, or
- a sub-question is empty.

Duplicate sub-questions, and any that just repeat the original question, are
removed. A one-part question therefore usually ends with no sub-questions,
which is the same as not splitting.

Splitting can be turned off with SPLIT_QUESTIONS=off, so the evaluation can
measure whether it helps.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):  # run as a script: make `local_model` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_model import OLLAMA_URL, ollama_model, post_json  # noqa: E402

log = logging.getLogger(__name__)

MAX_SUB_QUESTIONS = 4   # a starting value, to tune by measurement
TIMEOUT_S = 60          # a split that takes longer counts as broken

SPLIT_SCHEMA = {
    "type": "object",
    "properties": {"sub_questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["sub_questions"],
    "additionalProperties": False,
}

SYSTEM = """You split a question about LiteLLM into the separate questions it asks.

- If it asks one thing, return a list holding just that one question.
- If it asks several things, return one self-contained question per thing.
- Keep every name, parameter, flag and value exactly as the user wrote it.
- Do not answer the question and do not add anything the user did not ask.

Reply with JSON only: {"sub_questions": ["...", "..."]}"""


@dataclass
class Split:
    question: str
    sub_questions: list[str] = field(default_factory=list)
    fallback_reason: str | None = None  # set when the split was broken

    @property
    def broken(self) -> bool:
        return self.fallback_reason is not None


def splitting_enabled() -> bool:
    """SPLIT_QUESTIONS=off (or 0, false, no) turns splitting off. On by default."""
    return os.environ.get("SPLIT_QUESTIONS", "on").strip().lower() not in ("off", "0", "false", "no")


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_./-]+", text.lower()))


def parse_split(question: str, raw: str, max_sub: int = MAX_SUB_QUESTIONS) -> Split:
    """Check the model's reply against the rules above and clean it."""
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return Split(question, fallback_reason="the splitter did not return valid JSON")
    subs = data.get("sub_questions") if isinstance(data, dict) else None
    if not isinstance(subs, list) or not all(isinstance(s, str) for s in subs):
        return Split(question, fallback_reason="the splitter's JSON is not a list of questions")
    if not subs:
        return Split(question, fallback_reason="the splitter returned no sub-questions")
    if len(subs) > max_sub:
        return Split(question, fallback_reason=f"the splitter returned {len(subs)} sub-questions "
                                               f"(the limit is {max_sub})")
    if any(not s.strip() for s in subs):
        return Split(question, fallback_reason="the splitter returned an empty sub-question")

    seen = {_normalise(question)}  # a sub-question that repeats the original adds nothing
    kept: list[str] = []
    for s in subs:
        key = _normalise(s)
        if key not in seen:
            seen.add(key)
            kept.append(s.strip())
    return Split(question, kept)


Post = Callable[[str, dict], dict]


def _post_with_timeout(url: str, body: dict) -> dict:
    return post_json(url, body, timeout=TIMEOUT_S)


def split_question(question: str, model: str | None = None, post: Post = _post_with_timeout,
                   max_sub: int = MAX_SUB_QUESTIONS) -> Split:
    """Ask the local model for sub-questions. Never raises: a failure means no split."""
    try:
        data = post(f"{OLLAMA_URL}/api/chat", {
            "model": model or ollama_model(),
            "stream": False,
            "format": SPLIT_SCHEMA,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": question}],
        })
        raw = data["message"]["content"]
    except Exception as exc:  # timeout, connection refused, odd reply: all mean "no split"
        log.warning("question split failed: %s", exc)
        return Split(question, fallback_reason=f"the splitter call failed ({type(exc).__name__})")
    return parse_split(question, raw, max_sub)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Split a question with the local model")
    ap.add_argument("question")
    args = ap.parse_args()
    s = split_question(args.question)
    if s.broken:
        print(f"broken split, using the original question only: {s.fallback_reason}")
    for q in s.sub_questions or ["(no sub-questions; the original question is searched alone)"]:
        print(f"- {q}")


if __name__ == "__main__":
    main()

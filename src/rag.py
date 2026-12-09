"""Answer LiteLLM questions from the docs, with citations, or say "I don't know".

    python src/rag.py "How do I set num_retries on the router?"
    python src/rag.py            # interactive

Flow: check_question -> hybrid search (BM25 + embeddings, merged) ->
check_retrieval -> model (JSON answer with numbered citations) -> check_answer. Any failed gate returns
"I don't know" with the reason, never a guess.

The model is a local one through Ollama at http://localhost:11434 by default
(OLLAMA_MODEL picks the model, default llama3.2:3b), so a plain run is free
and nothing leaves the machine. Set LLM_BACKEND=claude to use Claude instead.
Both get the same instructions and must return the same JSON, and both
answers go through the same checks.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval.bm25 import BM25Index, Hit  # noqa: E402
from verify.grounding import check_answer, check_question, check_retrieval  # noqa: E402

MODEL = "claude-opus-5-5"
OLLAMA_URL = "http://localhost:11434"  # local only; never a remote endpoint
OLLAMA_DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_BACKEND = "ollama"  # local and free; LLM_BACKEND=claude opts in to the paid API
TOP_K = 8

# A generate function takes (question, chunks) and returns the JSON answer dict.
Generate = Callable[[str, list[dict]], dict]
# A search function takes (question, k) and returns ranked hits.
Search = Callable[[str, int], list[Hit]]
IDK = "I don't know. The LiteLLM docs don't cover this."

SYSTEM = """You answer questions about LiteLLM using only the documentation excerpts in the user message.

- Use only what the sources state. Do not add facts from your own knowledge of LiteLLM or anything else, even when you are sure of them.
- If the sources do not answer the question, set status to "unknown". If they answer only part of it, answer that part and say plainly what the docs don't cover.
- A parameter, flag, environment variable, endpoint or setting that the sources don't mention is one you know nothing about. Say the docs don't mention it rather than describing how it might work.
- After each sentence that uses a source, put its marker, like [2], and list every number you used in citations.
- Copy names, values and code exactly as the sources write them.
- Lead with the direct answer. Add a short code or config example only when a source has one."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "unknown"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}


@dataclass
class Answer:
    status: str                      # "answered" | "unknown"
    text: str
    sources: list[dict] = field(default_factory=list)   # cited chunks, in citation order
    reasons: list[str] = field(default_factory=list)    # why it is "unknown"

    def render(self) -> str:
        if self.status != "answered":
            why = "".join(f"\n  - {r}" for r in self.reasons)
            return self.text + (f"\nWhy:{why}" if why else "")
        refs = "\n".join(f"[{n}] {s['title']}: {s['url']}" for n, s in self.sources)
        return f"{self.text}\n\nSources:\n{refs}"


def idk(reasons: list[str]) -> Answer:
    return Answer("unknown", IDK, reasons=reasons)


def format_sources(chunks: list[dict]) -> str:
    parts = []
    for n, c in enumerate(chunks, 1):
        section = " > ".join(c["heading_path"])
        parts.append(f'<source id="{n}" url="{c["url"]}">\nSection: {section}\n\n{c["text"]}\n</source>')
    return "\n\n".join(parts)


def call_claude(client, question: str, chunks: list[dict]) -> dict:
    """One Messages API call; returns the parsed JSON answer."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if Claude Opus 5.5 declines, the API reroutes the same request
        system=SYSTEM,
        output_config={
            "effort": "medium",
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
        messages=[{
            "role": "user",
            "content": f"{format_sources(chunks)}\n\nQuestion: {question}",
        }],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        return {"status": "unknown", "answer": "", "citations": [],
                "_reason": f"model stopped: {response.stop_reason}"}
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def _post_json(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_ollama(question: str, chunks: list[dict], model: str = OLLAMA_DEFAULT_MODEL,
                post: Callable[[str, dict], dict] = _post_json) -> dict:
    """One local Ollama chat call with the same prompt and JSON schema as Claude."""
    data = post(f"{OLLAMA_URL}/api/chat", {
        "model": model,
        "stream": False,
        "format": ANSWER_SCHEMA,            # Ollama constrains the output to this schema
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{format_sources(chunks)}\n\nQuestion: {question}"},
        ],
    })
    try:
        return json.loads(data["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return {"status": "unknown", "answer": "", "citations": [],
                "_reason": "the local model did not return valid JSON"}


def make_generate(backend: str | None = None) -> Generate:
    """The answer function for LLM_BACKEND: "ollama" (default) or "claude"."""
    backend = (backend or os.environ.get("LLM_BACKEND") or DEFAULT_BACKEND).lower()
    if backend == "ollama":
        return partial(call_ollama, model=os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL)
    if backend == "claude":
        import anthropic
        return partial(call_claude, anthropic.Anthropic())
    raise ValueError(f"unknown LLM_BACKEND {backend!r}; use 'claude' or 'ollama'")


def ask(question: str, index: BM25Index, client=None, k: int = TOP_K,
        generate: Generate | None = None, search: Search | None = None) -> Answer:
    """Answer from the docs or say "I don't know".

    `index` is the BM25 index the gates use for their vocabulary. `search`
    finds the chunks; it defaults to BM25 alone, and main() passes the
    hybrid search.
    """
    verdict = check_question(question, index)
    if not verdict.ok:
        return idk(verdict.reasons)

    hits = (search or index.search)(question, k)
    verdict = check_retrieval(question, hits, index)
    if not verdict.ok:
        return idk(verdict.reasons)

    chunks = [h.chunk for h in hits]
    if generate is None:
        generate = partial(call_claude, client) if client is not None else make_generate()
    reply = generate(question, chunks)

    if reply.get("status") != "answered":
        return idk([reply.get("_reason") or "the retrieved docs don't answer this"])
    citations = sorted(set(reply.get("citations", [])))
    verdict = check_answer(reply["answer"], citations, chunks)
    if not verdict.ok:
        return idk(["the draft answer failed verification: " + "; ".join(verdict.reasons)])
    return Answer("answered", reply["answer"].strip(),
                  sources=[(n, chunks[n - 1]) for n in citations])


def make_search(index: BM25Index) -> Search:
    """Hybrid search over the same chunks as `index` (embeds them on first use)."""
    from retrieval.embeddings import EmbeddingIndex
    from retrieval.hybrid import HybridSearch
    return HybridSearch(index, EmbeddingIndex.from_files()).search


def main() -> int:
    index = BM25Index.from_files()
    search = make_search(index)
    backend = (os.environ.get("LLM_BACKEND") or DEFAULT_BACKEND).lower()
    generate = make_generate(backend)
    questions = sys.argv[1:] or iter(lambda: input("\nQuestion (blank to quit): ").strip(), "")
    if backend == "ollama":
        for q in questions:
            try:
                print(ask(q, index, generate=generate, search=search).render())
            except urllib.error.HTTPError as e:
                model = os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL
                hint = f" Run `ollama pull {model}`." if e.code == 404 else ""
                print(f"Ollama returned HTTP {e.code}.{hint}")
                return 1
            except urllib.error.URLError:
                print(f"Ollama is not reachable at {OLLAMA_URL}. Start it with `ollama serve`.")
                return 1
        return 0

    import anthropic
    for q in questions:
        try:
            print(ask(q, index, generate=generate, search=search).render())
        except anthropic.AuthenticationError:
            print("Claude rejected the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
            return 1
        except TypeError as e:  # raised by the SDK when no credentials exist at all
            if "authentication" not in str(e):
                raise
            print("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.")
            return 1
        except anthropic.RateLimitError:
            print("Rate limited even after retries. Try again in a minute.")
        except anthropic.APIStatusError as e:
            print(f"Claude API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError:
            print("Could not reach the Claude API. Check your network.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

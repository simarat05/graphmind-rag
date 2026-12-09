"""The HTTP API: one endpoint that answers a question from the docs.

    python src/api.py          # serves http://127.0.0.1:8000 (docs at /docs)

POST /ask with {"question": "..."} (and optionally "split": true/false to
override SPLIT_QUESTIONS for this request) returns the answer or
"I don't know", the citations, the refusal reasons, every chunk the
answering model was given, the sub-questions, the checked claims and the
graph. GET /health says whether the search indexes are loaded.

It runs the same pipeline as src/rag.py (see there), with the same models:
the local Ollama model by default, Claude with LLM_BACKEND=claude. The
server listens on 127.0.0.1 only, so it is not reachable from other machines.
"""

from __future__ import annotations

import logging
import sys
import urllib.error
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import rag  # noqa: E402
from local_model import OLLAMA_URL, ollama_model  # noqa: E402
from retrieval.bm25 import BM25Index  # noqa: E402
from retrieval.graph import RankedLists  # noqa: E402
from retrieval.splitter import split_question, splitting_enabled  # noqa: E402
from verify.claims import ClaimChecker  # noqa: E402

log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 8000


# --------------------------------------------------------------------------
# Request and response shapes
# --------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    split: bool | None = Field(default=None, description="override SPLIT_QUESTIONS for this request")


class Citation(BaseModel):
    n: int            # the [n] marker used in the answer
    title: str
    url: str


class ChunkOut(BaseModel):
    n: int            # its number in the model's sources
    id: str
    title: str
    url: str
    heading_path: list[str]
    text: str
    cited: bool


class AskResponse(BaseModel):
    status: str                       # "answered" | "unknown"
    answer: str
    citations: list[Citation]
    reasons: list[str]                # why it is "unknown"; empty when answered
    chunks: list[ChunkOut]            # every chunk the answering model was given
    sub_questions: list[str]
    split_note: str | None            # why a split was not used, if it was broken
    claims: list[dict]                # each checked claim and its support
    graph: dict | None                # question -> sub-questions -> chunks


def to_response(a: rag.Answer) -> AskResponse:
    cited = {n for n, _ in a.sources}
    return AskResponse(
        status=a.status,
        answer=a.text,
        citations=[Citation(n=n, title=c.get("title", ""), url=c["url"]) for n, c in a.sources],
        reasons=a.reasons,
        chunks=[ChunkOut(n=n, id=c["id"], title=c.get("title", ""), url=c["url"],
                         heading_path=c.get("heading_path") or [], text=c["text"], cited=n in cited)
                for n, c in enumerate(a.chunks, 1)],
        sub_questions=a.sub_questions,
        split_note=a.split_note,
        claims=a.claims,
        graph=a.graph,
    )


# --------------------------------------------------------------------------
# The pipeline the endpoint runs
# --------------------------------------------------------------------------

@dataclass
class Pipeline:
    index: BM25Index
    retriever: RankedLists
    generate: rag.Generate
    split_fn: rag.Splitter = split_question
    split_default: bool = True
    checker: ClaimChecker | None = None   # None: rag's NLI claim checker

    @classmethod
    def load(cls) -> "Pipeline":
        """Load the search indexes; the models load on first use."""
        index = BM25Index.from_files()
        return cls(index, rag.make_retriever(index), rag.make_generate(),
                   split_default=splitting_enabled())

    def ask(self, question: str, split: bool | None = None) -> rag.Answer:
        use_split = self.split_default if split is None else split
        return rag.ask(question, self.index, generate=self.generate, retriever=self.retriever,
                       splitter=self.split_fn if use_split else None, checker=self.checker)


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    """The app. Tests pass their own pipeline; otherwise it loads at startup."""
    state: dict[str, Pipeline] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["pipeline"] = pipeline or Pipeline.load()
        yield

    app = FastAPI(title="GraphMind RAG", lifespan=lifespan,
                  description="Answers LiteLLM questions from the official docs, with citations.")

    @app.get("/health")
    def health() -> dict:
        return {"ok": "pipeline" in state}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "the question is empty")
        try:
            answer = state["pipeline"].ask(question, req.split)
        except urllib.error.HTTPError as e:   # Ollama answered with an error
            hint = f" Run `ollama pull {ollama_model()}`." if e.code == 404 else ""
            raise HTTPException(503, f"Ollama returned HTTP {e.code}.{hint}") from e
        except urllib.error.URLError as e:    # Ollama is not running
            raise HTTPException(503, f"Ollama is not reachable at {OLLAMA_URL}. "
                                     "Start it with `ollama serve`.") from e
        return to_response(answer)

    return app


def main() -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    uvicorn.run(create_app(), host=HOST, port=PORT)


if __name__ == "__main__":
    main()

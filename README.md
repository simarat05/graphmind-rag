# graphmind-rag

A RAG chatbot that answers questions about LiteLLM using only the official docs
at https://docs.litellm.ai. Every answer cites docs URLs, and the bot says
"I don't know" when the docs don't cover a question.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
git clone --depth 1 https://github.com/BerriAI/litellm-docs.git data/litellm-docs
```

## Ingest

```powershell
# Docs pages -> data/chunks.jsonl (URLs under /docs)
python src/ingest/load_docs.py

# Release notes -> data/chunks_release_notes.jsonl (URLs under /release_notes)
python src/ingest/load_docs.py --docs-dir data/litellm-docs/release_notes --route-base /release_notes --out data/chunks_release_notes.jsonl
```

Each JSONL line holds `id`, `url`, `title`, `heading_path`, `text` and
`source_path`. URLs follow the site's Docusaurus routing and end with the
anchor of the section the chunk came from.

The first search after ingesting builds the search index and saves it to
`data/bm25_index.pkl`; later runs load it instead. It is rebuilt
automatically when the chunk files or `src/retrieval/bm25.py` change, and it
is safe to delete.

## Ask questions

Answers come from Claude (`claude-opus-5-5`) and need Claude API credentials:
run `ant auth login`, or set `ANTHROPIC_API_KEY`.

```powershell
python src/rag.py "How do I set num_retries on the router?"
python src/rag.py                       # interactive
python src/retrieval/bm25.py "redis caching"   # search only, no API call
```

### Free local answers with Ollama

With [Ollama](https://ollama.com) running on this machine, answers can come
from a local model instead of Claude. Nothing leaves the machine: requests go
only to `http://localhost:11434`.

```powershell
ollama pull llama3.2:3b                 # once
$env:LLM_BACKEND = "ollama"
$env:OLLAMA_MODEL = "llama3.2:3b"       # optional; this is the default
python src/rag.py "How do I set num_retries on the router?"
```

The local model gets the same instructions and sources and must return the
same JSON, and its answers go through the same checks. Small models break the
citation rules more often, so expect more "I don't know" answers from them.

How a question is handled (`src/rag.py`):

1. `verify.check_question`: exact names in the question (snake_case
   parameters, ENV_VARS, `--flags`, `x-` headers, backticked terms) must occur
   in the docs. A made-up parameter gets "I don't know" with no model call.
2. `retrieval.bm25`: keyword search over docs and release-note chunks.
3. `verify.check_retrieval`: the top chunks must cover the question's rare
   terms, or the answer is "I don't know".
4. Claude answers from the numbered chunks only, as JSON with `status`,
   `answer` and `citations`.
5. `verify.check_answer`: citations must point at provided chunks, and every
   name in the answer must occur in the cited chunks. Otherwise "I don't know".

Answers end with a list of the docs URLs they cite.

## Evaluate

```powershell
python src/evaluate.py                              # retrieval and gates only, free
python src/evaluate.py --file eval/heldout.jsonl    # same, on the held-out set
python src/evaluate.py --llm                        # full answers, uses LLM_BACKEND
```

`eval/questions.jsonl` holds answerable questions (with the source files that
answer them) and unanswerable ones (made-up parameters and off-topic
questions). `eval/heldout.jsonl` is a second set in plainer wording that is
never used for tuning, so it shows whether a ranking change generalises.

## Tests

```powershell
python -m pytest -q tests
```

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

## Ask questions

Answers come from Claude (`claude-opus-5-5`) and need Claude API credentials:
run `ant auth login`, or set `ANTHROPIC_API_KEY`.

```powershell
python src/rag.py "How do I set num_retries on the router?"
python src/rag.py                       # interactive
python src/retrieval/bm25.py "redis caching"   # search only, no API call
```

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
python src/evaluate.py          # retrieval and gates only, free
python src/evaluate.py --llm    # full answers, uses the Claude API
```

`eval/questions.jsonl` holds answerable questions (with the source files that
answer them) and unanswerable ones (made-up parameters and off-topic
questions).

## Tests

```powershell
python -m pytest -q tests
```

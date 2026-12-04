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

## Tests

```powershell
python -m pytest -q tests
```

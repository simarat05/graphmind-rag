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
anchor of the section the chunk came from. Chunks hold about 160 words, sized
for the MiniLM embedding model planned next, which reads about 256 word pieces.

Each ingest rewrites its chunk file whole and writes `<name>.meta.json` next
to it (for example `data/chunks.meta.json`) with the git commit of the docs
clone. The docs stay frozen at that commit until you choose to re-ingest.

The first search after ingesting builds the search index and saves it to
`data/bm25_index.pkl`; later runs load it instead. It is rebuilt
automatically when the chunk files or `src/retrieval/bm25.py` change, and it
is safe to delete.

### Embedding search

`src/retrieval/embeddings.py` searches by meaning rather than by exact words.
It turns each chunk into an embedding with the free local model
all-MiniLM-L6-v2 and stores them with ChromaDB in `data/chroma`. The first
run downloads the model (about 90 MB) and embeds every chunk, which takes a
few minutes on a CPU; later runs reuse the stored embeddings. When the chunk
files change, the whole store is deleted and rebuilt, so no old chunk is left
behind.

```powershell
python src/retrieval/embeddings.py "redis caching"            # search by meaning
python src/retrieval/embeddings.py --rebuild "redis caching"  # re-embed everything first
```

### Hybrid search

`src/retrieval/hybrid.py` asks both searches for their top 20 chunks and
merges them with reciprocal rank fusion: each chunk earns points for its rank
in each list it appears in, so chunks both searches found rise to the top.
BM25 is better when a question names an exact parameter, embeddings when it
is worded plainly, and the merge keeps the strengths of both (measured in
`eval/RESULTS.md`). Answers use the hybrid search.

```powershell
python src/retrieval/hybrid.py "redis caching"
```

### Question splitting and the graph

A question that asks two things ("How do I deploy the proxy with Docker and
expose Prometheus metrics?") is split by the local model into sub-questions
(`src/retrieval/splitter.py`). The original question and each sub-question
are searched; the answering model still gets at most 8 chunks in total, and
each sub-question is guaranteed its best chunk (`src/retrieval/graph.py`). If
the split is broken (the call fails or times out, the JSON is wrong, the list
is empty or longer than 4, or a sub-question is empty), the original
question is searched alone, so a bad split never breaks an answer.

Every answer carries a graph of the question, its sub-questions and the
chunks each one found, with the chunks the model saw marked, for the UI.

```powershell
python src/retrieval/splitter.py "How do I deploy the proxy with Docker and expose Prometheus metrics?"
$env:SPLIT_QUESTIONS = "off"            # turn splitting off
```

## Ask questions

Answers come from a local model through [Ollama](https://ollama.com) by
default. It is free, and nothing leaves the machine: requests go only to
`http://localhost:11434`.

```powershell
ollama pull llama3.2:3b                 # once
python src/rag.py "How do I set num_retries on the router?"
python src/rag.py                       # interactive
python src/retrieval/bm25.py "redis caching"   # search only, no model call
$env:OLLAMA_MODEL = "llama3.2:3b"       # optional; this is the default
```

### Claude instead of the local model

Set `LLM_BACKEND` to `claude` to answer with Claude (`claude-opus-5-5`). This
is a paid API and needs Claude API credentials: run `ant auth login`, or set
`ANTHROPIC_API_KEY`.

```powershell
$env:LLM_BACKEND = "claude"
python src/rag.py "How do I set num_retries on the router?"
```

Both backends get the same instructions and sources, must return the same
JSON, and go through the same checks. Small local models break the citation
rules more often, so expect more "I don't know" answers from them.

How a question is handled (`src/rag.py`):

1. `verify.check_question`: exact names in the question (snake_case
   parameters, ENV_VARS, `--flags`, `x-` headers, backticked terms) must occur
   in the docs. A made-up parameter gets "I don't know" with no model call.
2. `retrieval.splitter`: the local model splits the question into
   sub-questions (fallback: the original question alone).
3. `retrieval.hybrid` and `retrieval.graph`: BM25 keyword search and
   embedding search for the question and each sub-question, merged into at
   most 8 chunks.
4. `verify.check_retrieval`: the top chunks must cover the question's rare
   terms, or the answer is "I don't know".
5. The model answers from the numbered chunks only, as JSON with `status`,
   `answer` and `citations`.
6. `verify.check_answer` (the citation gate): citations must be whole numbers
   pointing at the chunks the model was given, each with a docs.litellm.ai
   URL, and every name in the answer must occur in the cited chunks.
   Otherwise "I don't know".
7. `verify.claims`: the answer is split into claims, and an NLI model
   (cross-encoder/nli-deberta-v3-small, on the CPU) checks each claim
   against the chunks it cites. One unsupported claim fails the whole
   answer. If the cited docs disagree, the answer is "I don't know" with the
   conflict as the reason. If the checker itself fails, the drafted answer
   is withheld and the reply says so.

Answers end with a list of the docs URLs they cite.

## HTTP API

`src/api.py` serves the same pipeline over HTTP with FastAPI, on
`http://127.0.0.1:8000` only (not reachable from other machines).

```powershell
python src/api.py                      # then open http://127.0.0.1:8000/docs
```

`POST /ask` takes `{"question": "..."}` and, optionally, `"split": true` or
`false` to override `SPLIT_QUESTIONS` for that request. It returns:

| Field | What it holds |
|---|---|
| `status` | `answered` or `unknown` |
| `answer` | the answer, or "I don't know" |
| `citations` | `n`, `title` and `url` of each cited chunk |
| `reasons` | why the answer is "I don't know"; empty when answered |
| `chunks` | every chunk the answering model was given, with `cited` marked |
| `sub_questions`, `split_note` | the split, and why it was not used if it was broken |
| `claims` | each checked claim, its support and the chunks it was checked against |
| `graph` | nodes and edges: question -> sub-questions -> chunks |

`GET /health` returns `{"ok": true}` once the search indexes are loaded. If
Ollama is not running, `/ask` answers HTTP 503 with a message saying so.

## Web page

`src/app.py` is a Streamlit page on top of the API. Start the API first,
then the page, in two terminals:

```powershell
python src/api.py
streamlit run src/app.py               # opens http://localhost:8501
```

It shows the answer with clickable `[n]` citations, or "I don't know" with
the reasons; the sub-questions the question was searched as; the checked
claims and their support; the graph of question, sub-questions and chunks
(chunks the answering model saw are filled); and every retrieved chunk,
with the cited ones marked. Set `GRAPHMIND_API` if the API runs somewhere
other than `http://127.0.0.1:8000`.

## Evaluate

```powershell
python src/evaluate.py                              # retrieval and gates only, free
python src/evaluate.py --file eval/heldout.jsonl    # same, on the held-out set
python src/evaluate.py --retriever embed             # score embedding search instead of BM25
python src/evaluate.py --retriever hybrid            # score the merged search
python src/evaluate.py --retriever hybrid --split model   # with the local model's splits
python src/evaluate.py --retriever hybrid --split ideal   # with hand-written splits
python src/evaluate.py --claims eval/claims.jsonl   # score the NLI claim checker
python src/evaluate.py --retriever hybrid --relevance   # would a relevance check catch more?
python src/evaluate.py --llm                        # full answers, uses LLM_BACKEND (default: local Ollama)
```

`eval/questions.jsonl` holds answerable questions (with the source files that
answer them) and unanswerable ones (made-up parameters and off-topic
questions). Both sets also hold false-premise questions (the question
assumes something the docs say is wrong) and multi-part questions, which
`evaluate.py` scores in their own sections. `eval/heldout.jsonl` is a second
set in plainer wording that is never used for tuning, so it shows whether a
ranking change generalises. Measured results for each build step are in
`eval/RESULTS.md`.

## Tests

```powershell
python -m pytest -q tests
```

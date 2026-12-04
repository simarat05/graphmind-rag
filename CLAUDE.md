# CLAUDE.md: working rules for graphmind-rag

## Project
GraphMind RAG is a question-answering chatbot for LiteLLM. It answers only from
the official docs at https://docs.litellm.ai, cites the docs URLs it used, and
says "I don't know" when the docs don't cover a question. It is also a portfolio
project, so code, tests and the README should be clean and easy to explain.

## Repo layout
- `src/ingest/load_docs.py`: turns docs markdown into `data/chunks.jsonl`.
- `src/retrieval/bm25.py`: keyword search over the chunks.
- `src/verify/grounding.py`: gates that refuse unsupported questions and answers.
- `src/rag.py`: the answer flow. Gates, retrieval, model call, final check.
- `src/evaluate.py` and `eval/questions.jsonl`: retrieval and answer evaluation.
- `tests/`: pytest tests. Tests must not call a paid or remote model.
- `data/`: generated and downloaded data. Gitignored. Never commit it.

## Core rules for the answers
- Answers come only from retrieved docs chunks, never from model knowledge.
- Every answer cites the docs URLs it used.
- If the docs don't cover the question, answer "I don't know".
- Never add facts about LiteLLM from your own knowledge to code, tests or docs.
- Names, parameters and values must be copied exactly from the docs.

## API and cost rules
- Never call the Claude API or any paid service without my explicit permission in
  the current message.
- Never run `python src/rag.py` or `python src/evaluate.py --llm` on your own. Run
  them only when I ask for that exact command.
- Never read, print, create or store an API key. Don't add keys to any file.
- Default to offline work: ingestion, BM25 search, `evaluate.py` without `--llm`,
  and the tests.
- If a task seems to need a paid call, stop and ask me first.

## Local models
- When I ask for the Ollama backend, use `LLM_BACKEND=ollama` with a local model
  through http://localhost:11434. Don't call any remote endpoint from it.

## Coding style
- Python 3, with `from __future__ import annotations` in new modules.
- Keep each module focused. Put shared helpers in the module that owns them.
- Use type hints on public functions. Use dataclasses for structured results.
- Prefer the standard library unless a package is already in `requirements.txt`.
- No print statements in library code. Use `logging`, or return values to the caller.
- Keep changes small. Don't refactor code unrelated to the task.
- Windows is the main target: use `pathlib`, and write commands that work in PowerShell.

## Testing
- Run `python -m pytest -q tests` before every commit. Don't commit failing tests.
- Every bug fix gets a test that would have failed before the fix.
- Tests must mock any model call. They must not need network access or an API key.

## Git and commits
- Commit after each completed task, not at the end of a session.
- One logical change per commit. Keep fixes, features and docs separate.
- Stage specific files with `git add <paths>`. Never use `git add .` or `git add -A`.
- Message format: `<area>: <summary>` in lowercase. Areas: `ingest`, `retrieval`,
  `verify`, `rag`, `eval`, `tests`, `docs`, `chore`. Keep the summary under 72 characters.
- Never commit anything under `data/`, any `.env` file, or any API key.
- Don't push, open pull requests, or change branches unless I ask.

## Git attribution
- Don't add `Co-Authored-By` or other attribution lines to commit messages.

## Working style
- Before changing code, read the files involved and check the current behaviour.
- For a bug, reproduce it first, then fix it, then test it.
- When a task is done, give a short summary: what changed, which tests ran, and anything
  I need to check myself.
- If the request is unclear, or a choice would change the project's design, ask
  before building.

## Explaining the work to me
I'm learning this project as we build it, so I need to understand every step.
- After each task, explain in plain language what you did and why. Start with a
  one-paragraph summary, then go through the changes.
- For each file you changed, say what the file does and what the change does in
  one or two sentences.
- Explain any technical term the first time you use it, for example "BM25",
  "embedding", "hit@k", "gate" or "commit hash".
- Say what each test checks, and what a failing test would mean.
- When you show a command, explain what it does before you run it, and what its
  output means after it runs.
- Point out anything I should check myself, and anything you were unsure about.
- If you made a decision that could have gone another way, say what the other
  options were and why you chose this one.
- Keep explanations short and concrete. Use examples from this project's data
  rather than general theory.

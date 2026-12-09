# Laptop checklist: the measurements that need the real model

Everything in the PRD's build order is built and tested, but the answering
model (`llama3.2:3b` through Ollama) has never run end to end. This list is
the work left, in order. Run every command in PowerShell from the
`graphmind-rag` folder with the virtual environment active
(`.\.venv\Scripts\Activate.ps1`). Every command is free and stays on your
laptop: nothing here calls Claude or any paid service.

Results go in `data\results\` (gitignored). Each step says what to look at
and what it decides. Tick the boxes as you go.

## 1. Bring the laptop up to date

- [ ] Get the new code:

  ```powershell
  git status                     # should list no changed files; if it does, stop and ask
  git checkout main
  git pull origin main
  ```

- [ ] Install the new packages (ChromaDB, sentence-transformers, FastAPI,
  uvicorn, httpx, Streamlit):

  ```powershell
  pip install -r requirements.txt
  ```

- [ ] Re-ingest the docs. The chunk size and chunk ids changed, so the old
  chunks are out of date:

  ```powershell
  python src/ingest/load_docs.py
  python src/ingest/load_docs.py --docs-dir data/litellm-docs/release_notes --route-base /release_notes --out data/chunks_release_notes.jsonl
  ```

  Note the `docs snapshot:` line it prints. The numbers in `eval/RESULTS.md`
  were measured on `2f8af5d`; a different commit can shift them a little.

- [ ] Run the tests. All of them must pass:

  ```powershell
  python -m pytest -q tests
  ```

## 2. Record the hardware (PRD open item 1)

- [ ] Total RAM and graphics memory:

  ```powershell
  (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
  nvidia-smi
  ```

  Write down the RAM in GB and the GPU memory `nvidia-smi` shows.

## 3. Build the search indexes once

- [ ] Embed every chunk (downloads MiniLM, about 90 MB, the first time) and
  time it:

  ```powershell
  Measure-Command { python src/retrieval/embeddings.py "redis caching" }
  ```

  The `TotalSeconds` line is the one-off embedding time on your laptop. It
  took about 4 minutes on the 4-core build machine. Later runs reuse the
  stored embeddings and should take seconds.

- [ ] Check retrieval matches the recorded numbers (no model call):

  ```powershell
  python src/evaluate.py --retriever hybrid
  python src/evaluate.py --retriever hybrid --file eval/heldout.jsonl
  ```

  Expected (`eval/RESULTS.md`, step 3): tuning hit@1 11/18, hit@8 15/18,
  multi-part every part 3/4; held-out hit@1 6/14, hit@8 12/14, multi-part
  every part 1/3. Small differences mean a different docs snapshot; large
  ones mean something is wrong, so stop and ask.

## 4. Start Ollama and the model

- [ ] Pull the model once and check Ollama answers:

  ```powershell
  ollama pull llama3.2:3b
  ollama list                    # llama3.2:3b should be listed
  ```

  If `ollama list` fails, start Ollama (`ollama serve` in another window,
  or open the Ollama app).

- [ ] Try the splitter on one question:

  ```powershell
  python src/retrieval/splitter.py "How do I deploy the proxy with Docker and expose Prometheus metrics?"
  ```

  It should print two sub-questions. "broken split" means the model did
  not return the JSON it must; note the reason.

## 5. Decide whether splitting stays on (tuning set only)

- [ ] Run splitting off and on with the real model, and save both:

  ```powershell
  python src/evaluate.py --retriever hybrid --split off --save data/results/split_off.jsonl
  python src/evaluate.py --retriever hybrid --split model --save data/results/split_model.jsonl
  ```

- [ ] Compare the two summaries:
  - `Split: x/35 questions split, y broken splits`: many broken splits mean
    the model cannot follow the JSON format reliably.
  - Multi-part `every part in top-8` should go up with splitting.
  - Answerable `hit@1` and `hit@8` should not go down.

  **Decision:** keep splitting on by default only if every-part goes up and
  hit@1 and hit@8 do not drop. Otherwise it should default to off (tell me
  and I will change the default; until then `$env:SPLIT_QUESTIONS = "off"`
  turns it off). Do not use the held-out set for this choice.

## 6. Run real answers and tune the claim checker (tuning set only)

- [ ] Draft and check a real answer for every tuning question. This is the
  slow one: one model answer plus one claim check per question.

  ```powershell
  Measure-Command { python src/evaluate.py --retriever hybrid --split model --llm --save data/results/llm_tuning.jsonl | Out-Default }
  ```

  (Use `--split off` instead if step 5 decided splitting should be off.)
  Each question's line now shows `-> answered` or `-> unknown`, its claims'
  lowest and mean support, and `why:` lines for refusals.

- [ ] Read the summary:
  - `answered 'I don't know' end to end` for unanswerable questions should
    stay 10/10.
  - `Answerable answered` and `citing an expected page`: how many real
    questions get a cited answer.
  - False-premise `answered (read these yourself)`: open each of those
    answers in `data/results/llm_tuning.jsonl`. An answer that corrects the
    premise is fine; one that agrees with it is a failure.

- [ ] Look at each answerable question that came back `unknown`:
  - `why: ... claim support averages 0.xx, below the 0.70 needed`: the
    THRESHOLD may be too strict. Note the averages.
  - `why: "..." is not supported by its cited docs`: open the cited chunk
    (the `url`) and check whether the docs really say it. If they do, the
    NLI model missed it; if not, the checker was right.
  - `why: the draft answer failed verification`: the citation gate refused
    it (bad citation or a name not in the docs); the model broke the rules.
  - `why: the docs disagree`: open both chunks and check whether they
    really disagree.

  **Decision:** THRESHOLD (now 0.70 in `src/verify/claims.py`) should sit
  below the mean support of answers that were right and above those that
  were wrong. Send me `data/results/llm_tuning.jsonl` (or the printed
  output) and I will tune it and record the numbers in `eval/RESULTS.md`.

## 7. Score the held-out set once, with the final settings

- [ ] Only after steps 5 and 6 are settled:

  ```powershell
  python src/evaluate.py --retriever hybrid --split model --llm --file eval/heldout.jsonl --save data/results/llm_heldout.jsonl
  ```

  These are the numbers to quote. The held-out set is never used to tune
  anything; if they are much worse than the tuning set, the settings were
  over-fitted.

## 8. Use it like a user

- [ ] Time one question end to end:

  ```powershell
  Measure-Command { python src/rag.py "How do I set num_retries on the router?" | Out-Default }
  ```

- [ ] Start the API and the page, in two windows:

  ```powershell
  python src/api.py
  ```

  ```powershell
  streamlit run src/app.py
  ```

- [ ] At http://localhost:8501, ask one of each and check the result:

  | Question | Expected |
  |---|---|
  | How do I set num_retries on the router? | an answer with clickable citations |
  | What does the `retry_jitter_factor` parameter do? | "I don't know": not in the docs |
  | What is the boiling point of water at sea level? | "I don't know": the docs don't cover it |
  | Why does LiteLLM silently drop unsupported params by default? | corrects the premise, or "I don't know" |
  | How do I deploy the proxy with Docker and expose Prometheus metrics? | sub-questions in the graph, both parts answered or the missing part named |

  Check the graph shows the question, sub-questions and chunks, and that
  the chunks viewer marks the cited ones.

## 9. Your decisions

- [ ] The PRD items marked "to confirm", built as written:
  - a split counts as broken (and the original question is used) when the
    call fails or times out, the JSON is wrong, the list is empty or longer
    than 4, or a sub-question is empty;
  - the answering model gets at most 8 chunks in total, with each
    sub-question guaranteed its best chunk;
  - citations may point only at the chunks the model was given.
- [ ] The NLI model: `cross-encoder/nli-deberta-v3-small` (PRD open item 2).
- [ ] Settled by measurement, for your information: the relevance expert
  was not added, so claim support is the only weighted score
  (`eval/RESULTS.md`, step 8).

## What to send me

- The RAM and GPU memory from step 2.
- The summaries printed in steps 3, 5, 6 and 7, and the
  `data/results/*.jsonl` files from steps 5 to 7.
- The times from steps 3, 6 and 8.
- Your answers to step 9, and anything in step 8 that looked wrong.

With those, I will set the split default and THRESHOLD, record the measured
numbers and speeds in `eval/RESULTS.md`, and the PRD's open items are closed.

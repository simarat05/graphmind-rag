# Evaluation results

Every number here was measured with `python src/evaluate.py` (offline, no
model call) on the docs snapshot named in each section. Each section is one
build step from the PRD, so the effect of each change can be compared with
the frozen baseline. hit@k: the share of answerable questions with an
expected page among the top k chunks.

## Step 0: baseline (BM25, ~300-word chunks)

Docs snapshot `2f8af5d362c636f18e6cba7e429883d212131592`, 11279 docs chunks
and 2732 release-note chunks, k = 8.

| Set | Measure | Result |
|---|---|---|
| tuning (`questions.jsonl`) | hit@1 | 12/18 (67%) |
| | hit@8 | 15/18 (83%) |
| | answerable wrongly refused by gates | 0/18 |
| | unanswerable refused by gates | 10/10 |
| | false premise: correcting page in top 8 | 3/3 |
| | false premise: refused by gates | 0/3 |
| | multi-part: every part in top 8 | 0/4 |
| | multi-part: any part in top 8 | 4/4 |
| held-out (`heldout.jsonl`) | hit@1 | 5/14 (36%) |
| | hit@8 | 10/14 (71%) |
| | answerable wrongly refused by gates | 0/14 |
| | unanswerable refused by gates | 4/4 |
| | false premise: correcting page in top 8 | 2/2 |
| | false premise: refused by gates | 0/2 |
| | multi-part: every part in top 8 | 0/3 |
| | multi-part: any part in top 8 | 2/3 |

The page-boost numbers in `src/retrieval/bm25.py` (15/18 hit@1) were
measured on an older docs snapshot; this table is the reference from now on.

## Step 1: ~160-word chunks (BM25 only)

`TARGET_WORDS` 300 -> 160 and `MAX_WORDS` 450 -> 240 in
`src/ingest/load_docs.py`. Same docs snapshot. 13428 docs chunks and 3388
release-note chunks (16816 in all; median 83 words, 90th percentile 166,
15 chunks over 240 words).

Every number in the step 0 table came out the same on both sets: tuning
hit@1 12/18, hit@8 15/18; held-out hit@1 5/14, hit@8 10/14; all gates and
the false-premise and multi-part rows unchanged. BM25 is not hurt by the
smaller chunks, so they stay. The gain they are for (MiniLM no longer
cutting off chunk tails) shows up only once embeddings are added in step 2.

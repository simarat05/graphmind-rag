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

## Step 2: embeddings alone (MiniLM + ChromaDB)

`python src/evaluate.py --retriever embed`. Same docs snapshot and 160-word
chunks as step 1; all 16816 chunks embedded with all-MiniLM-L6-v2 on the CPU
(about 4 minutes to embed everything on the build machine, then about 10 s
per eval run while the stored embeddings are reused). BM25 re-run on the
same chunks for comparison.

| Set | Measure | BM25 | Embeddings |
|---|---|---|---|
| tuning | hit@1 | 12/18 | 7/18 |
| | hit@8 | 15/18 | 14/18 |
| | unanswerable refused by gates | 10/10 | 10/10 |
| | answerable wrongly refused | 0/18 | 0/18 |
| | false premise: correcting page in top 8 | 3/3 | 3/3 |
| | multi-part: every part in top 8 | 0/4 | 1/4 |
| | multi-part: any part in top 8 | 4/4 | 3/4 |
| held-out | hit@1 | 5/14 | 6/14 |
| | hit@8 | 10/14 | 12/14 |
| | unanswerable refused by gates | 4/4 | 4/4 |
| | answerable wrongly refused | 0/14 | 0/14 |
| | false premise: correcting page in top 8 | 2/2 | 2/2 |
| | multi-part: every part in top 8 | 0/3 | 1/3 |
| | multi-part: any part in top 8 | 2/3 | 2/3 |

Neither search wins everywhere. BM25 is much better at ranking the right page
first on the tuning set, whose questions name exact parameters
(`rpm_limit`, `response_format`). Embeddings do better on the held-out set,
which is worded more plainly, and find more of the pages the questions ask
about there (12/14 against 10/14). They also miss different questions, which
is the case for merging the two in step 3.

MiniLM reads only the first 256 word pieces of a chunk. Measured with its
tokenizer, the median chunk is 188 word pieces and 5646 of the 16816 chunks
(34%) are longer than 256, because code and parameter names split into many
pieces. Those chunks are embedded from their first part only.

## Step 3: hybrid search (BM25 + embeddings, reciprocal rank fusion)

`python src/evaluate.py --retriever hybrid`. Same chunks and embeddings as
step 2. Each search returns its top `DEPTH` chunks, and RRF (k = 60) merges
them; the top 8 are scored.

Choosing `DEPTH` on the tuning set only:

| DEPTH | hit@1 | hit@8 | multi-part: every part in top 8 | multi-part: any part in top 8 |
|---|---|---|---|---|
| 10 | 11/18 | 15/18 | 3/4 | 4/4 |
| 20 | 11/18 | 15/18 | 3/4 | 4/4 |
| 50 | 11/18 | 15/18 | 0/4 | 4/4 |
| 100 | 11/18 | 15/18 | 0/4 | 3/4 |

10 and 20 tie; 20 was kept because it gives each search more room for the
same result. Deeper lists let chunks that both searches rank low collect
points from both and push out a part's best chunk. The held-out set was then
scored once, at 20, and not used to choose.

| Set | Measure | BM25 | Embeddings | Hybrid |
|---|---|---|---|---|
| tuning | hit@1 | **12/18** | 7/18 | 11/18 |
| | hit@8 | **15/18** | 14/18 | **15/18** |
| | multi-part: every part in top 8 | 0/4 | 1/4 | **3/4** |
| | multi-part: any part in top 8 | **4/4** | 3/4 | **4/4** |
| | false premise: correcting page in top 8 | 3/3 | 3/3 | 3/3 |
| | unanswerable refused by gates | 10/10 | 10/10 | 10/10 |
| | answerable wrongly refused | 0/18 | 0/18 | 0/18 |
| held-out | hit@1 | 5/14 | **6/14** | **6/14** |
| | hit@8 | 10/14 | **12/14** | **12/14** |
| | multi-part: every part in top 8 | 0/3 | **1/3** | **1/3** |
| | multi-part: any part in top 8 | **2/3** | **2/3** | **2/3** |
| | false premise: correcting page in top 8 | 2/2 | 2/2 | 2/2 |
| | unanswerable refused by gates | 4/4 | 4/4 | 4/4 |
| | answerable wrongly refused | 0/14 | 0/14 | 0/14 |

The hybrid matches the better single search on hit@8 on both sets, and finds
every part of a multi-part question far more often. It ranks the right page
first once less than BM25 on the tuning set ("What does drop_params do?" and
"How do I set aws_region_name for Bedrock models?" drop from rank 1 to 2,
while "How do I configure fallbacks on the proxy when a model fails?" rises
from 2 to 1). The answer flow (`src/rag.py`) now uses the hybrid search.

## Step 4: question splitting (hybrid search, 8-chunk budget)

`python src/evaluate.py --retriever hybrid --split off|ideal|model`. The
original question and each sub-question get their own search; all lists are
merged by RRF; each sub-question is guaranteed its own top chunk and the rest
of the 8 slots go to the best overall chunks. With no sub-questions this is
exactly step 3 (the `off` numbers below match it).

The local model could not be run on the build machine (Ollama is not
installed there), so two kinds of split were measured:

- `ideal`: the hand-written splits in the eval files (`subqs`, multi-part
  questions only). This shows what splitting gives when the split is right.
- `model` with no Ollama running: every split call failed and the pipeline
  fell back to the original question, giving exactly the `off` numbers on
  every question (35/35 and 23/23 broken splits). The safety net works.

| Set | Measure | Split off | Ideal split |
|---|---|---|---|
| tuning | hit@1 | 11/18 | 11/18 |
| | hit@8 | 15/18 | 15/18 |
| | multi-part: every part in top 8 | 3/4 | 3/4 |
| | multi-part: any part in top 8 | 4/4 | 4/4 |
| | false premise: correcting page in top 8 | 3/3 | 3/3 |
| | unanswerable refused by gates | 10/10 | 10/10 |
| held-out | hit@1 | 6/14 | 6/14 |
| | hit@8 | 12/14 | 12/14 |
| | multi-part: every part in top 8 | 1/3 | 0/3 |
| | multi-part: any part in top 8 | 2/3 | 2/3 |
| | false premise: correcting page in top 8 | 2/2 | 2/2 |
| | unanswerable refused by gates | 4/4 | 4/4 |

Even a correct split did not help retrieval on these sets: no change on the
tuning set, and one multi-part question lost a part on the held-out set. In
"How do I call Azure OpenAI deployments and create embeddings?", the
sub-question "How do I create embeddings?" ranks a chunk of
`providers/infinity.md` first, so that is the chunk it is guaranteed, while
the Azure chunks, found by both the original question and the first
sub-question, collect points twice and fill the other slots. The expected
`embedding/supported_embedding.md` chunk that the unsplit search had at rank
7 drops out. The sets hold only 7 multi-part questions, so this is weak
evidence either way.

Still to measure, on a machine with Ollama: the real model's splits.

    python src/evaluate.py --retriever hybrid --split model
    python src/evaluate.py --retriever hybrid --split model --file eval/heldout.jsonl

## Step 5: citation gate and NLI claim checker

The citation gate (`check_answer`) now also refuses citations that are not
whole numbers (they used to crash `ask()`) and cited chunks without a
docs.litellm.ai URL. Citations can only point at the chunks the answering
model was given.

The claim checker (`src/verify/claims.py`, cross-encoder/nli-deberta-v3-small
on the CPU) was scored with `python src/evaluate.py --claims
eval/claims.jsonl`: 24 claims, each paired with real chunks and labelled by
hand. 12 are supported by their chunks (11 reworded from one chunk, 1 that
needs two chunks read together), 6 are unsupported (the chunks don't say
them) and 6 are contradicted (the chunks say the opposite). The false claims
exist only as test data.

First version (each chunk read as whole windows; conflict when any cited
chunk contradicts at 0.8 or more): at every floor from 0.1 to 0.8 it
accepted 9/12 supported claims and 0/12 of the others. Two of the misses are
sentences stated almost word for word in their chunk; the model misses them
inside the longer passage. The two-chunk claim was supported when both were
read together (0.96) while one chunk alone "contradicted" it at 0.80, which
would have been reported as the docs disagreeing.

Changes, from those results: chunks are also read one sentence at a time
for support (not for contradiction, because a lone sentence often seems to
contradict a claim the full passage supports); a conflict now needs one
chunk on its own to support the claim; CONFLICT raised from 0.8 to 0.9.

| Label | Accepted at floor 0.2 to 0.8 | Checker verdict (FLOOR 0.5) |
|---|---|---|
| supported | 11/12 | 11 passed, 1 refused |
| unsupported | 0/6 | 6 refused |
| contradicted | 0/6 | 6 refused |

Highest support among the unsupported and contradicted claims: 0.18. Lowest
support among the accepted supported claims: 0.86. FLOOR = 0.5 sits in that
gap. No false conflicts. The remaining miss ("The x-litellm-num-retries
request header has the highest priority for num_retries") rests on the order
of a numbered list, which this model does not read well. 4 of the 6
contradicted claims reach a contradiction of 0.9 or more on a whole chunk.

Not yet measured: THRESHOLD (the mean over an answer's claims, 0.7), which
needs real drafted answers (`python src/evaluate.py --llm` on a machine with
Ollama), and conflict detection on real disagreeing docs, which the claim
set does not contain. The claim set is small and was built from 7 chunks.

Speed on the build machine (4 CPU cores, no GPU): loading the NLI model about
4 s; checking a 5-claim answer against 5 chunks about 14 s.

## Step 8: relevance expert (measured, not added)

The PRD adds a relevance expert only if it is shown to catch something the
other checks miss. It is a cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
that reads the question and a chunk together and scores how on-topic the
chunk is; it does not judge truth. Measured with
`python src/evaluate.py --retriever hybrid --relevance`: each question's best
score over the 8 chunks the answering model would get (no splitting).

| Set | Group | Questions | Lowest score | Highest score |
|---|---|---|---|---|
| tuning | answerable (incl. multi-part) | 22 | 2.84 | 8.90 |
| | false premise | 3 | 6.27 | 7.43 |
| | unanswerable | 10 | -11.06 | 5.90 |
| held-out | answerable (incl. multi-part) | 17 | 3.47 | 8.49 |
| | false premise | 2 | 6.54 | 8.04 |
| | unanswerable | 4 | 1.62 | 5.29 |

Questions the gates let through that a relevance cutoff would refuse:

| Cutoff | Tuning: new catches | Tuning: wrong refusals | Held-out: new catches | Held-out: wrong refusals |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 |
| 3 | 0 | 1 | 0 | 0 |
| 4 | 0 | 1 | 0 | 1 |
| 5 | 0 | 2 | 0 | 2 |
| 6 | 0 | 6 | 0 | 7 |

(Wrong refusals count every question with an expected page, false-premise
ones included.)

No cutoff catches anything new: every unanswerable question is already
refused by the question and coverage gates. Off-topic questions do score low
(-11.06 to -0.37), but the coverage gate already refuses them. Made-up
parameters score as high as real questions (up to 5.90), because they look
on-topic, so a cutoff high enough to catch them would also refuse answerable
questions. False-premise questions are on-topic too (6.27 to 8.04); they are
the claim checker's job. **Decision: the relevance expert is not added**, so
claim support stays the only weighted score. Re-run this measurement when the
question sets grow, or once real drafted answers (`--llm`) show failures the
gates and the claim checker miss.

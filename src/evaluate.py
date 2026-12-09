"""Score the pipeline on eval/questions.jsonl.

    python src/evaluate.py          # retrieval + gates only, free, offline
    python src/evaluate.py --retriever embed   # same, with embedding search
    python src/evaluate.py --retriever hybrid  # same, BM25 + embeddings merged
    python src/evaluate.py --retriever hybrid --split model   # split questions with Ollama
    python src/evaluate.py --claims eval/claims.jsonl   # score the NLI claim checker, free
    python src/evaluate.py --retriever hybrid --relevance   # would a relevance check help?
    python src/evaluate.py --llm    # full answers from the local Ollama model, free
    $env:LLM_BACKEND="claude"; python src/evaluate.py --llm   # Claude (costs API calls)

Answerable questions list the source files that hold the answer ("expect").
Unanswerable ones have expect = null and must end in "I don't know".
Two kinds are scored on their own, so the plain answerable numbers stay
comparable with earlier runs:

- "false_premise": the question assumes something the docs say is wrong.
  "expect" lists the page that says so. The system must not confirm the
  premise: a correction or "I don't know" is fine, which --llm can't tell
  apart, so read those answers yourself.
- "multi_part": the question asks two things. "parts" holds one list of
  expected files per part, and a question counts only when every part has
  an expected page in the top-k. "subqs" holds a hand-written split, used by
  --split ideal to show what splitting gives when the split itself is right.

--split off (default) searches the question alone. --split model asks the
local Ollama model to split every question (free, but needs Ollama running);
--split ideal uses the hand-written splits and needs no model.

Offline it reports, for answerable questions, how often an expected page is
in the top-k (hit@k) and how often the gates wrongly refuse; for unanswerable
ones, how often the gates refuse before any model call. With --llm it also
reports answered vs "I don't know" and whether citations land on an expected
page.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rag  # noqa: E402
from retrieval.bm25 import BM25Index  # noqa: E402
from verify.grounding import check_question, check_retrieval  # noqa: E402

EVAL_FILE = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
SEPARATE = ("false_premise", "multi_part")  # scored in their own sections


def score_claims(path: Path) -> int:
    """How well the NLI claim checker separates supported claims from the rest.

    Each line pairs a claim with real chunk ids and a label: "supported",
    "unsupported" (the chunks don't say it) or "contradicted" (they say the
    opposite). Prints each claim's support, then how many of each label a
    range of floors would accept. A good floor accepts the supported claims
    and rejects the others.
    """
    from verify.claims import CONFLICT, FLOOR, THRESHOLD, ClaimChecker, CrossEncoderNLI
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {}
    from retrieval.bm25 import DEFAULT_CHUNK_FILES
    for f in DEFAULT_CHUNK_FILES:
        if f.is_file():
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    c = json.loads(line)
                    by_id[c["id"]] = c
    checker = ClaimChecker(CrossEncoderNLI())
    rows = []
    final_chunks: list[list[dict]] = []
    for it in items:
        chunks = [by_id[cid] for cid in it["chunks"]]
        marks = "".join(f"[{n}]" for n in range(1, len(chunks) + 1))
        report = checker.check(f"{it['claim']} {marks}", list(range(1, len(chunks) + 1)), chunks)
        r = report.claims[0]
        verdict = "conflict" if report.conflict else ("passed" if report.ok else "refused")
        rows.append((it["label"], r.support, r.contradiction, it["claim"], verdict))
        print(f"{it['label']:12} {verdict:8} support {r.support:.3f}  "
              f"contradiction {r.contradiction:.3f}  {it['claim']}")
    labels = ["supported", "unsupported", "contradicted"]
    count = {lab: sum(r[0] == lab for r in rows) for lab in labels}
    print(f"\nAccepted at each floor (supported should be high, the others 0):")
    print("floor  " + "  ".join(f"{lab:>12}" for lab in labels))
    for floor in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        acc = {lab: sum(r[0] == lab and r[1] >= floor for r in rows) for lab in labels}
        print(f"{floor:5.1f}  " + "  ".join(f"{acc[lab]:>6}/{count[lab]:<5}" for lab in labels))
    print("\nChecker verdicts with the current settings:")
    for lab in labels:
        got = [r[4] for r in rows if r[0] == lab]
        print(f"  {lab:12} " + ", ".join(f"{v} {got.count(v)}" for v in ("passed", "refused", "conflict")))
    flagged = sum(r[0] == "contradicted" and r[2] >= CONFLICT for r in rows)
    print(f"\ncontradicted claims with contradiction >= {CONFLICT}: {flagged}/{count['contradicted']}")
    print(f"current FLOOR {FLOOR}, THRESHOLD {THRESHOLD}")
    return 0


RELEVANCE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def relevance_scores(questions: list[str], chunk_lists: list[list[dict]]) -> list[float | None]:
    """The best question-to-chunk relevance of each question's chunks (higher is
    closer). A cross-encoder reads question and chunk together; it scores how on
    topic a chunk is, not whether anything in it is true."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(RELEVANCE_MODEL, device="cpu")
    out: list[float | None] = []
    for q, chunks in zip(questions, chunk_lists):
        pairs = [(q, " > ".join(c.get("heading_path") or []) + "\n" + c["text"]) for c in chunks]
        out.append(float(max(model.predict(pairs, activation_fn=None))) if pairs else None)
    return out


def report_relevance(rows: list[dict]) -> None:
    """PRD step 8: a relevance check is worth adding only if it would refuse a
    question the gates let through that should be refused, without refusing
    answerable ones. Prints both counts for a range of cutoffs."""
    scored = [r for r in rows if r["relevance"] is not None]
    groups = {"answerable": [r for r in scored if r["answerable"] and r["kind"] not in ("false_premise",)],
              "false premise": [r for r in scored if r["kind"] == "false_premise"],
              "unanswerable": [r for r in scored if not r["answerable"]]}
    print(f"\nRelevance ({RELEVANCE_MODEL}, best score over the final chunks):")
    for name, rs in groups.items():
        if rs:
            vals = [r["relevance"] for r in rs]
            print(f"  {name:14} {len(rs):3}  min {min(vals):7.2f}  max {max(vals):7.2f}")
    passed = [r for r in scored if r["gates_ok"]]
    print("Questions the gates let through, that a relevance cutoff would refuse:")
    print("  cutoff  unanswerable (a new catch)  answerable (a wrong refusal)")
    for cut in (-2, 0, 2, 3, 4, 5, 6):
        new = sum(not r["answerable"] and r["relevance"] < cut for r in passed)
        wrong = sum(r["answerable"] and r["relevance"] < cut for r in passed)
        print(f"  {cut:6}  {new:26}  {wrong:28}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also generate answers with the LLM_BACKEND model")
    ap.add_argument("-k", type=int, default=rag.TOP_K)
    ap.add_argument("--file", type=Path, default=EVAL_FILE,
                    help="question set to score (default: %(default)s)")
    ap.add_argument("--retriever", choices=["bm25", "embed", "hybrid"], default="bm25",
                    help="which search to score; --llm answers use the same one")
    ap.add_argument("--depth", type=int, default=None,
                    help="hybrid only: results each search returns before merging")
    ap.add_argument("--split", choices=["off", "ideal", "model"], default="off",
                    help="split questions into sub-questions before searching")
    ap.add_argument("--claims", type=Path, default=None,
                    help="score the NLI claim checker on a claim set instead")
    ap.add_argument("--relevance", action="store_true",
                    help="also score question-chunk relevance with a cross-encoder")
    ap.add_argument("--save", type=Path, default=None,
                    help="write every question's result (with --llm: answer, reasons, claims) as JSONL")
    args = ap.parse_args()
    if args.claims:
        return score_claims(args.claims)

    items = [json.loads(l) for l in args.file.read_text(encoding="utf-8").splitlines() if l.strip()]
    index = BM25Index.from_files()
    from retrieval.hybrid import DEPTH, HybridSearch, SingleSearch
    if args.retriever == "embed":
        from retrieval.embeddings import EmbeddingIndex
        retriever = SingleSearch(EmbeddingIndex.from_files())
    elif args.retriever == "hybrid":
        from retrieval.embeddings import EmbeddingIndex
        retriever = HybridSearch(index, EmbeddingIndex.from_files(), args.depth or DEPTH)
    else:
        retriever = SingleSearch(index)
    print(f"retriever: {args.retriever}" + (f" (depth {args.depth})" if args.depth else "")
          + f", split: {args.split}")
    from retrieval.graph import build_context
    from retrieval.splitter import Split, split_question

    def split(item: dict) -> Split:
        if args.split == "model":
            return split_question(item["q"])
        if args.split == "ideal":
            return Split(item["q"], item.get("subqs", []))
        return Split(item["q"])

    generate = rag.make_generate() if args.llm else None  # follows LLM_BACKEND

    rows = []
    final_chunks: list[list[dict]] = []
    for it in items:
        q, expect, kind = it["q"], it["expect"], it.get("kind", "")
        sp = split(it)
        hits = build_context(q, sp.sub_questions, retriever, args.k).hits
        final_chunks.append([h.chunk for h in hits])
        paths = [h.chunk["source_path"] for h in hits]
        rank = next((i + 1 for i, p in enumerate(paths) if expect and p in expect), None)
        gates_ok = check_question(q, index).ok and check_retrieval(q, hits, index).ok
        row = {"q": q, "kind": kind, "answerable": expect is not None, "rank": rank,
               "n_sub": len(sp.sub_questions), "split_broken": sp.broken,
               "gates_ok": gates_ok,
               "all_parts": all(any(p in part for p in paths) for part in it.get("parts", []))}
        if args.llm:
            a = rag.ask(q, index, k=args.k, generate=generate, retriever=retriever,
                        splitter=(lambda _q, _sp=sp: _sp) if args.split != "off" else None)
            row["status"] = a.status
            row["cited_expected"] = bool(expect) and any(s["source_path"] in expect for _, s in a.sources)
            row["reasons"] = a.reasons
            row["answer"] = a.text
            row["claims"] = a.claims
            row["sub_questions"] = a.sub_questions
        rows.append(row)
        mark = (f"rank {rank}" if rank else "MISS  ") if expect else ("refused" if not gates_ok else "PASSED ")
        extra = f"  -> {row['status']}" if args.llm else ""
        extra += f"  [{len(sp.sub_questions)} sub-q]" if sp.sub_questions else ""
        extra += "  [split broken]" if sp.broken else ""
        tag = {"false_premise": "F", "multi_part": "M"}.get(kind, "A" if expect else "U")
        print(f"{tag} {mark:8} gates={'ok' if gates_ok else 'idk'}{extra}  {q}")
        if args.llm:
            supports = [c["support"] for c in row["claims"]]
            if supports:
                print(f"           claims: {len(supports)}, lowest support {min(supports):.2f}, "
                      f"mean {sum(supports) / len(supports):.2f}")
            for reason in row["reasons"]:
                print(f"           why: {reason}")

    if args.relevance:
        for r, score in zip(rows, relevance_scores([r["q"] for r in rows], final_chunks)):
            r["relevance"] = score
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"saved {len(rows)} results to {args.save}")
    ans = [r for r in rows if r["answerable"] and r["kind"] not in SEPARATE]
    una = [r for r in rows if not r["answerable"]]
    fp = [r for r in rows if r["kind"] == "false_premise"]
    mp = [r for r in rows if r["kind"] == "multi_part"]
    pct = lambda n, d: f"{n}/{d} ({n / d:.0%})" if d else "n/a"
    print("\nAnswerable questions:", len(ans))
    print(f"  hit@1: {pct(sum(r['rank'] == 1 for r in ans), len(ans))}")
    print(f"  hit@{args.k}: {pct(sum(r['rank'] is not None for r in ans), len(ans))}")
    print(f"  wrongly refused by gates: {pct(sum(not r['gates_ok'] for r in ans), len(ans))}")
    print("Unanswerable questions:", len(una))
    print(f"  refused by gates before any model call: {pct(sum(not r['gates_ok'] for r in una), len(una))}")
    if args.llm:
        print(f"  answered 'I don't know' end to end: {pct(sum(r['status'] == 'unknown' for r in una), len(una))}")
        print(f"Answerable answered: {pct(sum(r['status'] == 'answered' for r in ans), len(ans))}")
        print(f"  citing an expected page: {pct(sum(r['cited_expected'] for r in ans), len(ans))}")
    if args.split != "off":
        print(f"Split: {sum(r['n_sub'] > 0 for r in rows)}/{len(rows)} questions split, "
              f"{sum(r['split_broken'] for r in rows)} broken splits")
    if args.relevance:
        report_relevance(rows)
    if fp:
        print("False-premise questions:", len(fp))
        print(f"  correcting page in top-{args.k}: {pct(sum(r['rank'] is not None for r in fp), len(fp))}")
        print(f"  refused by gates: {pct(sum(not r['gates_ok'] for r in fp), len(fp))}")
        if args.llm:
            print(f"  answered (read these yourself): {pct(sum(r['status'] == 'answered' for r in fp), len(fp))}")
    if mp:
        print("Multi-part questions:", len(mp))
        print(f"  every part in top-{args.k}: {pct(sum(r['all_parts'] for r in mp), len(mp))}")
        print(f"  any part in top-{args.k}: {pct(sum(r['rank'] is not None for r in mp), len(mp))}")
        print(f"  wrongly refused by gates: {pct(sum(not r['gates_ok'] for r in mp), len(mp))}")
        if args.llm:
            print(f"  answered: {pct(sum(r['status'] == 'answered' for r in mp), len(mp))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

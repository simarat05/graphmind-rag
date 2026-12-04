"""Score the pipeline on eval/questions.jsonl.

    python src/evaluate.py          # retrieval + gates only, free, offline
    python src/evaluate.py --llm    # full answers from Claude (costs API calls)
    $env:LLM_BACKEND="ollama"; python src/evaluate.py --llm   # local model, free

Answerable questions list the source files that hold the answer ("expect").
Unanswerable ones have expect = null and must end in "I don't know".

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also generate answers with Claude")
    ap.add_argument("-k", type=int, default=rag.TOP_K)
    ap.add_argument("--file", type=Path, default=EVAL_FILE,
                    help="question set to score (default: %(default)s)")
    args = ap.parse_args()

    items = [json.loads(l) for l in args.file.read_text(encoding="utf-8").splitlines() if l.strip()]
    index = BM25Index.from_files()
    generate = rag.make_generate() if args.llm else None  # follows LLM_BACKEND

    rows = []
    for it in items:
        q, expect = it["q"], it["expect"]
        hits = index.search(q, args.k)
        paths = [h.chunk["source_path"] for h in hits]
        rank = next((i + 1 for i, p in enumerate(paths) if expect and p in expect), None)
        gates_ok = check_question(q, index).ok and check_retrieval(q, hits, index).ok
        row = {"q": q, "answerable": expect is not None, "rank": rank, "gates_ok": gates_ok}
        if args.llm:
            a = rag.ask(q, index, k=args.k, generate=generate)
            row["status"] = a.status
            row["cited_expected"] = bool(expect) and any(s["source_path"] in expect for _, s in a.sources)
            row["reasons"] = a.reasons
        rows.append(row)
        mark = (f"rank {rank}" if rank else "MISS  ") if expect else ("refused" if not gates_ok else "PASSED ")
        extra = f"  -> {row['status']}" if args.llm else ""
        print(f"{'A' if expect else 'U'} {mark:8} gates={'ok' if gates_ok else 'idk'}{extra}  {q}")

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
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
    return 0


if __name__ == "__main__":
    sys.exit(main())

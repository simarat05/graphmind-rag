"""Pick the chunks for the answering model, and the graph that shows how.

The original question and each sub-question (see splitter.py) get their own
search. Two rankings come out of that:

- each query's own ranking: its searches merged by reciprocal rank fusion
  (RRF, see hybrid.py), and
- one overall ranking: every search of every query merged by the same RRF.

The answering model gets at most `k` chunks in total (8 to start with), not
`k` per sub-question. Each sub-question is first guaranteed the top chunk of
its own ranking, so no part of the question is starved; the remaining slots
go to the best chunks of the overall ranking. The chosen chunks are returned
in overall-ranking order. With no sub-questions this is exactly the plain
search for the original question.

The graph is for the UI and for explaining how an answer was built. It is
simple: the question, its sub-questions, and the chunks each of them
retrieved (its top `k`). A chunk that several queries retrieved is one node
with several links. Chunks that reached the answering model are marked
`selected`. There are no links between sub-questions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

from retrieval.bm25 import Hit
from retrieval.hybrid import rrf

CONTEXT_CHUNKS = 8  # chunks passed to the answering model; a starting value, to tune


class RankedLists(Protocol):
    def ranked_lists(self, query: str) -> list[list[Hit]]: ...


@dataclass
class Node:
    id: str
    kind: str                 # "question" | "sub_question" | "chunk"
    label: str
    url: str | None = None
    selected: bool = False    # chunks only: passed to the answering model


@dataclass
class Edge:
    source: str               # a question or sub-question node
    target: str               # a chunk node, or a sub-question node
    rank: int | None = None   # the chunk's rank in that query's own ranking


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"nodes": [asdict(n) for n in self.nodes], "edges": [asdict(e) for e in self.edges]}


@dataclass
class Context:
    hits: list[Hit]            # the chunks for the answering model, best first
    sub_questions: list[str]
    graph: Graph


def chunk_node_id(chunk: dict) -> str:
    return "chunk:" + chunk["id"]


def build_context(question: str, sub_questions: list[str], retriever: RankedLists,
                  k: int = CONTEXT_CHUNKS) -> Context:
    queries = [question, *sub_questions]
    lists_per_query = [retriever.ranked_lists(q) for q in queries]
    own = [rrf(lists) for lists in lists_per_query]
    overall = rrf([hits for lists in lists_per_query for hits in lists])

    chosen: list[str] = []
    for ranking in own[1:]:                      # sub-questions only
        if ranking and len(chosen) < k and ranking[0].chunk["id"] not in chosen:
            chosen.append(ranking[0].chunk["id"])
    for hit in overall:
        if len(chosen) >= k:
            break
        if hit.chunk["id"] not in chosen:
            chosen.append(hit.chunk["id"])
    chosen_set = set(chosen)
    hits = [h for h in overall if h.chunk["id"] in chosen_set]

    return Context(hits, list(sub_questions), _graph(queries, own, chosen_set, k))


def _graph(queries: list[str], own: list[list[Hit]], chosen: set[str], k: int) -> Graph:
    g = Graph()
    query_ids = ["question"] + [f"sub_question:{n}" for n in range(1, len(queries))]
    g.nodes.append(Node("question", "question", queries[0]))
    for qid, q in zip(query_ids[1:], queries[1:]):
        g.nodes.append(Node(qid, "sub_question", q))
        g.edges.append(Edge("question", qid))

    chunk_nodes: dict[str, Node] = {}
    linked: set[str] = set()

    def link(qid: str, hit: Hit, rank: int) -> None:
        cid = hit.chunk["id"]
        if cid not in chunk_nodes:
            c = hit.chunk
            label = " > ".join(c.get("heading_path") or [c.get("title", cid)])
            chunk_nodes[cid] = Node(chunk_node_id(c), "chunk", label, c.get("url"), cid in chosen)
        g.edges.append(Edge(qid, chunk_nodes[cid].id, rank))
        linked.add(cid)

    for qid, ranking in zip(query_ids, own):
        for rank, hit in enumerate(ranking[:k], 1):
            link(qid, hit, rank)
    # A chosen chunk below every query's top k still gets one link, from the
    # query that ranked it highest, so the graph shows every chunk the model saw.
    for cid in chosen - linked:
        best = min(((rank, qid, hit) for qid, ranking in zip(query_ids, own)
                    for rank, hit in enumerate(ranking, 1) if hit.chunk["id"] == cid),
                   key=lambda t: t[0])
        link(best[1], best[2], best[0])
    g.nodes.extend(chunk_nodes.values())
    return g

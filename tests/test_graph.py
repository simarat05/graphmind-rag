from __future__ import annotations

import json

from retrieval.bm25 import Hit
from retrieval.graph import build_context, chunk_node_id
from retrieval.hybrid import rrf

# Neutral chunks: only the shape of the rankings matters here.
C = {n: {"id": n, "url": f"https://example.test/{n}", "heading_path": ["Page", n], "text": "x"}
     for n in ("a1", "a2", "a3", "a4", "b1", "b2")}


class FakeRetriever:
    """Returns a fixed ranking per query, as one list (like a single search)."""

    def __init__(self, rankings: dict[str, list[str]]):
        self.rankings = rankings
        self.asked = []

    def ranked_lists(self, query):
        self.asked.append(query)
        return [[Hit(0.0, C[n]) for n in self.rankings.get(query, [])]]


def ids(hits):
    return [h.chunk["id"] for h in hits]


def test_no_sub_questions_is_the_plain_search():
    r = FakeRetriever({"q": ["a1", "a2", "a3", "a4"]})
    ctx = build_context("q", [], r, k=3)
    assert ids(ctx.hits) == ids(rrf(r.ranked_lists("q"))[:3]) == ["a1", "a2", "a3"]
    assert r.asked[0] == "q"


def test_every_sub_question_gets_its_best_chunk_within_the_budget():
    # The a-chunks are found by the question and sub-question 1, so they win
    # the overall ranking. Without the guarantee, b1 (sub-question 2's only
    # find) would not make the top 3.
    r = FakeRetriever({"q": ["a1", "a2", "a3", "a4"], "s1": ["a1", "a2", "a3", "a4"], "s2": ["b1"]})
    assert ids(rrf(r.ranked_lists("q") + r.ranked_lists("s1") + r.ranked_lists("s2"))[:3]) == ["a1", "a2", "a3"]
    ctx = build_context("q", ["s1", "s2"], r, k=3)
    assert set(ids(ctx.hits)) == {"a1", "b1", "a2"}
    assert len(ctx.hits) == 3 and r.asked[-3:] == ["q", "s1", "s2"]


def test_budget_is_total_not_per_sub_question():
    r = FakeRetriever({"q": ["a1", "a2"], "s1": ["a3", "a4"], "s2": ["b1", "b2"]})
    assert len(build_context("q", ["s1", "s2"], r, k=4).hits) == 4


def test_graph_links_shared_chunks_and_marks_selected_ones():
    r = FakeRetriever({"q": ["a1"], "s1": ["a1", "a2"], "s2": ["a1", "b1"]})
    ctx = build_context("q", ["s1", "s2"], r, k=2)
    g = ctx.graph
    kinds = [n.kind for n in g.nodes]
    assert kinds.count("question") == 1 and kinds.count("sub_question") == 2
    shared = chunk_node_id(C["a1"])
    assert sorted(e.source for e in g.edges if e.target == shared) == ["question", "sub_question:1", "sub_question:2"]
    assert {("question", "sub_question:1"), ("question", "sub_question:2")} <= {(e.source, e.target) for e in g.edges}
    selected = {n.id for n in g.nodes if n.kind == "chunk" and n.selected}
    assert selected == {chunk_node_id(h.chunk) for h in ctx.hits}
    json.dumps(g.to_dict())  # plain data, ready for the API

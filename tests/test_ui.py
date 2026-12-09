from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

import ui
from docs_samples import RETRIES

APP = str(Path(__file__).resolve().parents[1] / "src" / "app.py")
ANSWER = "`num_retries` is the number of extra attempts after the first one [1]."
CITATIONS = [{"n": 1, "title": RETRIES["title"], "url": RETRIES["url"]}]
GRAPH = {
    "nodes": [
        {"id": "question", "kind": "question", "label": 'What does "num_retries" do?', "url": None, "selected": False},
        {"id": "sub_question:1", "kind": "sub_question", "label": "What is num_retries?", "url": None, "selected": False},
        {"id": "chunk:a", "kind": "chunk", "label": "Page > Section > Retries", "url": RETRIES["url"], "selected": True},
        {"id": "chunk:b", "kind": "chunk", "label": "Other > Part", "url": "https://docs.litellm.ai/docs/x", "selected": False},
    ],
    "edges": [
        {"source": "question", "target": "sub_question:1", "rank": None},
        {"source": "sub_question:1", "target": "chunk:a", "rank": 1},
        {"source": "question", "target": "chunk:b", "rank": 2},
    ],
}
ANSWERED = {
    "status": "answered", "answer": ANSWER, "citations": CITATIONS, "reasons": [],
    "chunks": [{"n": 1, "id": RETRIES["id"], "title": RETRIES["title"], "url": RETRIES["url"],
                "heading_path": RETRIES["heading_path"], "text": RETRIES["text"], "cited": True}],
    "sub_questions": ["What is num_retries?"], "split_note": None,
    "claims": [{"claim": ANSWER, "sources": [1], "support": 0.97, "supported_by": [1], "contradicted_by": []}],
    "graph": GRAPH,
}


def test_markers_become_links_to_the_cited_page():
    linked = ui.link_markers(ANSWER + " See also [9].", CITATIONS)
    assert f"[[1]]({RETRIES['url']})" in linked
    assert linked.endswith("See also [9].")   # not a citation: left as it is


def test_graph_to_dot_marks_selected_chunks_and_ranks():
    dot = ui.graph_to_dot(GRAPH)
    assert dot.startswith("digraph G {") and dot.rstrip().endswith("}")
    assert '\\"num_retries\\"' in dot                       # quotes escaped
    selected = next(l for l in dot.splitlines() if l.strip().startswith('"chunk:a"'))
    other = next(l for l in dot.splitlines() if l.strip().startswith('"chunk:b"'))
    assert "filled" in selected and "filled" not in other
    assert f'URL="{RETRIES["url"]}"' in selected
    assert '"sub_question:1" -> "chunk:a" [label="1"];' in dot
    assert '"question" -> "sub_question:1" [];' in dot


def test_ask_api_posts_the_question():
    sent = []
    reply = ui.ask_api("How do I set num_retries?", split=False,
                       post=lambda url, body: (sent.append((url, body)), ANSWERED)[1])
    assert reply == ANSWERED
    assert sent == [("http://127.0.0.1:8000/ask", {"question": "How do I set num_retries?", "split": False})]


def test_api_errors_become_readable_messages():
    def down(url, body):
        raise urllib.error.URLError("connection refused")

    with pytest.raises(ui.ApiError, match="Start it with `python src/api.py`"):
        ui.ask_api("q", post=down)

    def unavailable(url, body):
        payload = io.BytesIO(json.dumps({"detail": "Ollama is not reachable"}).encode())
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, payload)

    with pytest.raises(ui.ApiError, match="HTTP 503: Ollama is not reachable"):
        ui.ask_api("q", post=unavailable)


def run_page(monkeypatch, fake_ask):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(ui, "ask_api", fake_ask)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("How do I set num_retries?")
    at.button[0].click()
    return at.run()


def test_page_shows_answer_sources_graph_and_chunks(monkeypatch):
    at = run_page(monkeypatch, lambda q, split=None: ANSWERED)
    assert not at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert f"[[1]]({RETRIES['url']})" in text and RETRIES["title"] in text
    assert "What is num_retries?" in text
    assert len(at.get("graphviz_chart")) == 1
    assert any("(cited)" in e.label for e in at.expander)


def test_page_shows_refusal_reasons(monkeypatch):
    refused = dict(ANSWERED, status="unknown", answer="I don't know. The LiteLLM docs don't cover this.",
                   citations=[], reasons=["`retry_jitter_factor` does not appear anywhere in the LiteLLM docs"],
                   chunks=[], sub_questions=[], claims=[], graph=None)
    at = run_page(monkeypatch, lambda q, split=None: refused)
    assert not at.exception
    assert at.warning[0].value.startswith("I don't know")
    assert any("retry_jitter_factor" in m.value for m in at.markdown)


def test_page_shows_api_errors(monkeypatch):
    def down(q, split=None):
        raise ui.ApiError("Could not reach the API at http://127.0.0.1:8000.")

    at = run_page(monkeypatch, down)
    assert not at.exception and "Could not reach the API" in at.error[0].value

"""Helpers for the Streamlit page (src/app.py), kept apart so they can be tested.

- ask_api() sends a question to the FastAPI server (src/api.py).
- link_markers() turns the [n] markers in an answer into links to the docs.
- graph_to_dot() turns the answer's graph into Graphviz DOT text, which
  Streamlit draws in the browser.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable

API_URL = "http://127.0.0.1:8000"   # where src/api.py listens; GRAPHMIND_API overrides
TIMEOUT_S = 600                       # local models on a laptop can be slow


class ApiError(Exception):
    """A message the page can show as it is."""


def api_url() -> str:
    return os.environ.get("GRAPHMIND_API") or API_URL


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ask_api(question: str, split: bool | None = None,
            post: Callable[[str, dict], dict] = _post) -> dict:
    """POST /ask. Raises ApiError with a readable message when it fails."""
    body: dict = {"question": question}
    if split is not None:
        body["split"] = split
    url = api_url().rstrip("/") + "/ask"
    try:
        return post(url, body)
    except urllib.error.HTTPError as e:   # the server answered with an error
        try:
            detail = json.loads(e.read().decode("utf-8")).get("detail")
        except Exception:
            detail = None
        if isinstance(detail, list):          # FastAPI's validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise ApiError(f"The API returned HTTP {e.code}: {detail or e.reason}") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise ApiError(f"Could not reach the API at {api_url()}. "
                       "Start it with `python src/api.py`.") from e


def link_markers(answer: str, citations: list[dict]) -> str:
    """Make each [n] in the answer a Markdown link to the cited docs URL."""
    urls = {c["n"]: c["url"] for c in citations}
    return re.sub(r"\[(\d+)\]",
                  lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})" if int(m.group(1)) in urls
                  else m.group(0),
                  answer)


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _q(text: str) -> str:
    """A DOT string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def graph_to_dot(graph: dict) -> str:
    """Question -> sub-questions -> chunks, left to right. Chunks the answering
    model saw are filled; edge labels are the chunk's rank for that query."""
    lines = ["digraph G {", "  rankdir=LR;", '  node [fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=8, color="#888888"];']
    for n in graph.get("nodes", []):
        if n["kind"] == "question":
            attrs = 'shape=box, style="rounded,bold"'
            label = _short(n["label"], 60)
        elif n["kind"] == "sub_question":
            attrs = 'shape=box, style="rounded"'
            label = _short(n["label"], 50)
        else:
            parts = n["label"].split(" > ")
            label = _short(" > ".join(parts[-2:]), 45)
            attrs = ('shape=note, style=filled, fillcolor="#cfe8ff"' if n.get("selected")
                     else 'shape=note, color="#999999", fontcolor="#666666"')
            if n.get("url"):
                attrs += f", URL={_q(n['url'])}, tooltip={_q(n['label'])}"
        lines.append(f"  {_q(n['id'])} [label={_q(label)}, {attrs}];")
    for e in graph.get("edges", []):
        label = f", label={_q(str(e['rank']))}" if e.get("rank") else ""
        lines.append(f"  {_q(e['source'])} -> {_q(e['target'])} [{label.lstrip(', ')}];")
    lines.append("}")
    return "\n".join(lines)

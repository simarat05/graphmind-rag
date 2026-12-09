"""The connection to a local model served by Ollama.

Only http://localhost:11434 is ever called, so nothing leaves the machine.
rag.py uses it to draft answers and retrieval/splitter.py to split
questions; both send a JSON schema so Ollama constrains the reply to it.
"""

from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_URL = "http://localhost:11434"  # local only; never a remote endpoint
OLLAMA_DEFAULT_MODEL = "llama3.2:3b"


def ollama_model() -> str:
    """The model named by OLLAMA_MODEL, or the default."""
    return os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL


def post_json(url: str, body: dict, timeout: float = 600) -> dict:
    """POST a JSON body and return the JSON reply."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

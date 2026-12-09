import sys
from pathlib import Path

import pytest

# Make `retrieval`, `verify` and `rag` importable from tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def no_real_nli_model(monkeypatch):
    """Tests never load the NLI model. Unless a test passes its own checker,
    rag.ask() gets one that finds every claim supported."""
    import rag
    from verify.claims import ClaimChecker

    def supports_everything(pairs):
        return [{"entailment": 1.0, "contradiction": 0.0, "neutral": 0.0} for _ in pairs]

    monkeypatch.setattr(rag, "default_checker", lambda: ClaimChecker(supports_everything))

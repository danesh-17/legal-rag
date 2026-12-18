import dataclasses
import re
from collections import defaultdict
from pathlib import Path

import pytest

from legal_rag import llm
from legal_rag.config import get_settings
from legal_rag.container import Container
from legal_rag.embeddings import HashEmbedder
from legal_rag.ingest.pipeline import ingest_file
from legal_rag.models import User
from legal_rag.store import Store

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
USERS_FILE = str(ROOT / "data" / "users.example.json")

ADMIN = User(id="admin", is_admin=True)
ALICE = User(id="alice", matters=["M-2024-001"])
BOB = User(id="bob", matters=["M-2024-001"])  # walled from the settlement memo
CAROL = User(id="carol", matters=["M-2024-002"])


class FakeLLM:
    """Replaces llm.structured. `responses` maps an output schema to a queue of canned answers or
    callables(messages) -> answer. The last item repeats once the queue is exhausted."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = defaultdict(int)

    def structured(self, schema):
        outer = self

        class Runner:
            def invoke(self, messages):
                queue = outer.responses[schema]
                item = queue[min(outer.calls[schema], len(queue) - 1)]
                outer.calls[schema] += 1
                return item(messages) if callable(item) else item

        return Runner()


def label_for(messages, quote: str) -> str:
    """Find which [S#] block in the prompt contains `quote` (retrieval order is not fixed)."""
    text = messages[-1][1]
    for m in re.finditer(r"\[(S\d+)\][^\n]*\n(.*?)(?=\n\n---\n\n\[S\d+\]|\Z)", text, re.S):
        if quote.lower() in " ".join(m.group(2).split()).lower():
            return m.group(1)
    raise AssertionError(f"quote not found in any source: {quote!r}")


@pytest.fixture
def container():
    settings = dataclasses.replace(
        get_settings(), db_path=":memory:", embed_backend="hash", users_file=USERS_FILE,
        rerank=False, max_revisions=2, top_k=6, candidate_k=30,
    )
    c = Container(settings=settings, store=Store(":memory:"), embedder=HashEmbedder())
    c.store.check_embedder(c.embedder.name, c.embedder.dim)
    import json

    for item in json.loads((SAMPLE / "manifest.json").read_text()):
        path = SAMPLE / item.pop("path")
        ingest_file(c, path, **item)
    return c


@pytest.fixture
def install_llm(monkeypatch):
    def _install(responses):
        fake = FakeLLM(responses)
        monkeypatch.setattr(llm, "structured", fake.structured)
        return fake

    return _install


def doc_id_by_title(c, user, fragment: str) -> str:
    for d in c.store.list_documents(user):
        if fragment.lower() in d.title.lower():
            return d.doc_id
    raise AssertionError(f"no accessible document matching {fragment!r}")

"""Offline retrieval evaluation (no LLM calls, no API key needed).

Measures, over the synthetic sample corpus:
  - Recall@K: is the passage that answers the question in the top K results?
  - MRR: how high does it rank?
  - Leaks: does any question ever surface a document the user must not see? (must be 0)

Usage:  python evals/run_retrieval_eval.py            (uses EMBED_BACKEND from .env)
        EMBED_BACKEND=hash python evals/run_retrieval_eval.py
Writes evals/retrieval_results.md
"""

import dataclasses
import json
from pathlib import Path

from legal_rag.config import get_settings
from legal_rag.container import Container
from legal_rag.embeddings import get_embedder
from legal_rag.ingest.pipeline import ingest_file
from legal_rag.retrieval import search
from legal_rag.security import get_user_by_id
from legal_rag.store import Store

ROOT = Path(__file__).resolve().parents[1]
K = 5


def main() -> None:
    settings = dataclasses.replace(get_settings(), db_path=":memory:",
                                   users_file=str(ROOT / "data" / "users.example.json"))
    embedder = get_embedder(settings)
    c = Container(settings=settings, store=Store(":memory:"), embedder=embedder)
    c.store.check_embedder(embedder.name, embedder.dim)
    sample = ROOT / "data" / "sample"
    for item in json.loads((sample / "manifest.json").read_text()):
        ingest_file(c, sample / item.pop("path"), **item)

    rows, hits_at_k, rr_sum, answerable, leaks = [], 0, 0.0, 0, 0
    for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines():
        q = json.loads(line)
        user = get_user_by_id(q["user"], settings.users_file)
        results = search(c, user, q["question"], k=K)
        if "forbidden_title" in q:
            leaked = any(q["forbidden_title"].lower() in h.doc_title.lower() for h in results)
            leaks += leaked
            rows.append((q["user"], q["question"], "leak check", "LEAK" if leaked else "ok"))
            continue
        answerable += 1
        rank = next((i for i, h in enumerate(results, 1)
                     if q["expect_title"].lower() in h.doc_title.lower()
                     and q["expect_phrase"].lower() in " ".join(h.chunk.text.split()).lower()), None)
        hits_at_k += rank is not None
        rr_sum += 1 / rank if rank else 0
        rows.append((q["user"], q["question"], f"rank {rank}" if rank else "MISS", "ok" if rank else "miss"))

    lines = [f"Embedder: `{embedder.name}`  |  corpus: synthetic sample (5 documents)", "",
             f"- Recall@{K}: **{hits_at_k}/{answerable}** ({hits_at_k / answerable:.0%})",
             f"- MRR: **{rr_sum / answerable:.2f}**",
             f"- Permission leaks: **{leaks}** (must be 0)", "",
             "| User | Question | Result |", "|---|---|---|"]
    lines += [f"| {u} | {qn} | {res} |" for u, qn, res, _ in rows]
    out = "\n".join(lines) + "\n"
    (ROOT / "evals" / "retrieval_results.md").write_text(out)
    print(out)
    if leaks:
        raise SystemExit("Permission leak detected")


if __name__ == "__main__":
    main()

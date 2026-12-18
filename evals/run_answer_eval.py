"""End-to-end answer evaluation. Makes live Anthropic API calls (needs ANTHROPIC_API_KEY).

For each question in evals/questions.jsonl it runs the full pipeline (retrieve, draft, verify) and
reports: verified-claim rate, rejected-claim rate, abstentions, whether any cited source came from a
document the user must not see (must be 0), and latency.

Usage:  python evals/run_answer_eval.py
Writes evals/answer_results.md
"""

import dataclasses
import json
import time
from pathlib import Path

from legal_rag.answer import ask
from legal_rag.config import get_settings
from legal_rag.container import Container
from legal_rag.embeddings import get_embedder
from legal_rag.ingest.pipeline import ingest_file
from legal_rag.security import get_user_by_id
from legal_rag.store import Store

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    settings = dataclasses.replace(get_settings(), db_path=":memory:",
                                   users_file=str(ROOT / "data" / "users.example.json"))
    embedder = get_embedder(settings)
    c = Container(settings=settings, store=Store(":memory:"), embedder=embedder)
    c.store.check_embedder(embedder.name, embedder.dim)
    sample = ROOT / "data" / "sample"
    for item in json.loads((sample / "manifest.json").read_text()):
        ingest_file(c, sample / item.pop("path"), **item)

    rows, verified, rejected, leaks = [], 0, 0, 0
    for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines():
        q = json.loads(line)
        user = get_user_by_id(q["user"], settings.users_file)
        start = time.time()
        r = ask(c, user, q["question"])
        secs = time.time() - start
        verified += len(r.claims)
        rejected += len(r.rejected)
        cited_titles = {cit.doc_title for cl in r.claims for cit in cl.citations}
        leaked = "forbidden_title" in q and any(q["forbidden_title"].lower() in t.lower() for t in cited_titles)
        leaks += leaked
        rows.append((q["user"], q["question"], r.status, len(r.claims), len(r.rejected), r.attempts, secs))
        print(rows[-1])

    total = verified + rejected
    lines = [
        f"Embedder: `{embedder.name}`  |  model: `{settings.model}`", "",
        f"- Claims verified: **{verified}**, rejected by verification: **{rejected}**"
        + (f" ({rejected / total:.0%} of drafted claims)" if total else ""),
        f"- Permission leaks into answers: **{leaks}** (must be 0)", "",
        "| User | Question | Status | Verified | Rejected | Attempts | Seconds |", "|---|---|---|---|---|---|---|",
    ]
    lines += [f"| {u} | {qn} | {st} | {v} | {rj} | {at} | {s:.1f} |" for u, qn, st, v, rj, at, s in rows]
    out = "\n".join(lines) + "\n"
    (ROOT / "evals" / "answer_results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()

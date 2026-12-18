# Legal RAG

A permission-aware, citation-verified research assistant for law firms. Lawyers ask questions in plain
language; the system searches only the documents **that user is allowed to see**, answers with pinpoint
citations, and **checks every quote against its source before showing it**.

> Research aid only. A lawyer must review all output. See [`docs/SECURITY.md`](docs/SECURITY.md) before
> using real client material.

## What it does

| Use case | How |
|---|---|
| **Case law and statute research** | Cited Q&A over public opinions and statutes (`doc_type=case_law`) |
| **Contract review** | Extracts 12 clause types with verbatim quotes, and compares a contract to a firm playbook (`legal-rag review`) |
| **Internal knowledge search** | Search memos, precedents and playbooks, filtered by matter and permissions |
| **Due diligence** | Runs a standard issue list across a matter's data room and produces a cited summary (`legal-rag diligence`) |

## How it works

```mermaid
flowchart TD
    D[PDF / DOCX / TXT] --> P[Parse] --> C[Legal-aware chunking<br/>by Article / section]
    C --> E[Embeddings + BM25 index<br/>with matter, client, ethical-wall metadata]
    Q[Question + user] --> A[Permission filter<br/>BEFORE retrieval]
    A --> H[Hybrid search<br/>BM25 + vectors, RRF fusion]
    E --> H
    H --> L[Claude drafts answer<br/>every claim carries a verbatim quote]
    L --> V1{Exact-quote check<br/>quote found in source?}
    V1 -- no --> R[Revise, up to 2 times]
    V1 -- yes --> V2{Entailment check<br/>does the quote support the claim?}
    V2 -- no --> R
    R --> L
    V2 -- yes --> O[Verified answer + sources]
    O --> G[Audit log]
```

Design choices that matter for legal work:

- **Filter before retrieval.** Permitted document IDs are computed first and every query is restricted to
  them, so forbidden text is never retrieved or sent to the model. Ethical walls beat every other rule,
  admins included.
- **No fabricated authority.** Each citation needs a quote found verbatim, on whole-word boundaries, in the
  cited passage. Whole-word matching matters: it stops "either party may assign" matching inside
  "*Neither* party may assign". An LLM check then confirms the quote supports the claim as stated.
  Failing claims are shown as *rejected*, never as verified.
- **Structure-aware chunks.** Chunks follow Articles and numbered sections and carry the section label and
  page, so a retrieved passage is a whole provision.
- **Hybrid search.** Keyword search catches defined terms, section numbers and case names exactly;
  embeddings catch paraphrase. Fused with Reciprocal Rank Fusion.
- **Abstention.** If nothing relevant is accessible, the model is not called and the answer is
  "insufficient evidence".
- **Audit log** of every question, retrieved chunk IDs and outcome, per user.

## Quick start

```bash
git clone https://github.com/<you>/legal-rag.git && cd legal-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",local-embeddings" for local embeddings (see below)
cp .env.example .env               # add ANTHROPIC_API_KEY (and VOYAGE_API_KEY if you use Voyage)
cp data/users.example.json users.json   # DEMO users and keys: replace before any real use
pytest -q                          # 42 tests, no API key needed
```

Load the synthetic sample documents and try it:

```bash
legal-rag --user admin ingest --manifest data/sample/manifest.json
legal-rag --user alice ask "Can the supplier assign the agreement if it is acquired?"
legal-rag --user alice docs
legal-rag --user admin audit
```

Compare users to see permissions in action. `bob` is walled off from the settlement memo and `carol` is
not staffed on matter M-2024-001:

```bash
legal-rag --user alice ask "What is the client's settlement authority?"   # finds the walled memo
legal-rag --user bob   ask "What is the client's settlement authority?"   # cannot see it
```

Contract review and diligence:

```bash
legal-rag --user alice docs                                  # copy a contract's doc_id
legal-rag --user alice review <doc_id> --playbook data/playbook.example.json
legal-rag --user alice diligence M-2024-001
```

Ingest your own files (restricted by default; `public` must be explicit):

```bash
legal-rag --user admin ingest ./contracts --doc-type contract --matter M-2025-014 --client C-300
legal-rag --user admin ingest ./opinions  --doc-type case_law --visibility public
legal-rag --user admin ingest memo.docx   --doc-type memo --matter M-2025-014 --wall bob
legal-rag --user admin delete --matter M-2025-014            # when a matter closes
```

### Web UI and API

```bash
legal-rag serve              # http://127.0.0.1:8000  (UI at /, docs at /docs)
curl -X POST localhost:8000/ask -H 'X-API-Key: demo-alice-key' -H 'content-type: application/json' \
  -d '{"question": "Which state'"'"'s law governs the agreement?"}'
```

Routes: `POST /ask`, `GET /documents`, `POST /contracts/{doc_id}/review`, `POST /diligence`, `GET /audit` (admin).

### Embeddings

| `EMBED_BACKEND` | Notes |
|---|---|
| `voyage` | Voyage AI `voyage-law-2`, tuned for legal text. Needs `VOYAGE_API_KEY`. Best quality. |
| `fastembed` | Local ONNX model, nothing leaves the machine. `pip install -e ".[local-embeddings]"` |
| `hash` | Offline fallback for tests. **Weak**: use a real embedder for anything else. |
| `auto` (default) | Voyage if the key is set, else fastembed if installed, else hash with a warning. |

A database is tied to one embedder. Switching requires re-ingesting into a fresh `DB_PATH`.

## Evaluation

```bash
EMBED_BACKEND=hash python evals/run_retrieval_eval.py   # offline, free, fails on any permission leak
python evals/run_answer_eval.py                         # live API calls; verified/rejected claim rates
```

Retrieval results on the 5-document synthetic sample with the weak `hash` fallback embedder
(re-run with your real embedder and add your numbers):

| Metric | Result |
|---|---|
| Recall@5 | 7/8 (88%) |
| MRR | 0.62 |
| Permission leaks | 0 |

The sample set is tiny and synthetic. Before relying on the system, build a test set of questions
written by your own lawyers over your own document types, and track recall, citation validity and
abstention on it.

## Project layout

```
src/legal_rag/
  security.py     access rules: matters, public docs, ethical walls; hashed API keys
  store.py        SQLite: documents, chunks, FTS5 BM25, vectors, audit log (swap for pgvector at scale)
  ingest/         parsers (PDF/DOCX/TXT), legal-aware chunker, ingest pipeline
  embeddings.py   Voyage, fastembed, and hash backends
  retrieval.py    permission filter + hybrid search + RRF + optional LLM rerank (RERANK=true)
  answer.py       cited drafting, exact-quote check, entailment check, revision loop
  modules/        contracts.py (clause extraction, playbook), diligence.py
  api.py cli.py static/index.html
data/sample/      SYNTHETIC documents (fictional parties and cases)
tests/ evals/ docs/SECURITY.md
```

## Known limitations

- **Scanned PDFs** are rejected with a clear message: run OCR (`ocrmypdf`) first.
- **Scale:** vector scan with numpy suits a few hundred thousand chunks; use Postgres/pgvector beyond that.
- **Auth** is API-key based for the demo. Production needs SSO and permission sync from the firm's
  document management system. See `docs/SECURITY.md`.
- **Contract review** sends the whole contract in one prompt (limit: `MAX_CONTEXT_CHARS`).
- The quote check proves a quote *exists* in the source; the LLM entailment check judges whether it
  *supports* the claim. The second step is a model judgement, which is why the interface shows the full
  passage beside every claim for human verification.
- Sample documents are fictional. Do not cite them or treat them as law.

## License

MIT (add your `LICENSE` file).

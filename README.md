<p align="center">
  <img src="docs/banner.svg" alt="Legal RAG: permission-aware, citation-verified research for law firms" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white&style=for-the-badge">
  <img alt="Claude" src="https://img.shields.io/badge/Claude-D97757?logo=anthropic&logoColor=white&style=for-the-badge">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-FTS5%20%2B%20vectors-003B57?logo=sqlite&logoColor=white&style=for-the-badge">
  <img alt="Tests" src="https://img.shields.io/badge/tests-42%20passing-2EA44F?style=for-the-badge">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-F2B84B?style=for-the-badge">
</p>

<p align="center">
  <b>Lawyers ask in plain language. The system searches only what that user may see, answers with
  pinpoint citations, and checks every quote against its source before showing it.</b>
</p>

> [!WARNING]
> **Research aid only.** A lawyer must review all output. Read [`docs/SECURITY.md`](docs/SECURITY.md)
> before using real client material.

---

## ⚖️ What it does

| | Use case | How |
|---|---|---|
| 📚 | **Case law and statute research** | Cited Q&A over public opinions and statutes (`doc_type=case_law`) |
| 📝 | **Contract review** | Extracts 12 clause types with verbatim quotes and compares a contract to a firm playbook |
| 🗂️ | **Internal knowledge search** | Search memos, precedents and playbooks, filtered by matter and permissions |
| 🔍 | **Due diligence** | Runs a standard issue list across a matter's data room into a cited summary |

## 🧭 How it works

```mermaid
flowchart TD
    D["📄 PDF / DOCX / TXT"] --> P["Parse"] --> C["✂️ Legal-aware chunking<br/>by Article and section"]
    C --> E[("🗃️ BM25 index + vectors<br/>matter, client and wall metadata")]
    Q["❓ Question + user"] --> A["🔒 Permission filter<br/>BEFORE retrieval"]
    A --> H["🔎 Hybrid search<br/>BM25 + vectors, RRF fusion"]
    E --> H
    H --> L["🤖 Claude drafts answer<br/>every claim carries a verbatim quote"]
    L --> V1{"Exact-quote check<br/>found in source?"}
    V1 -- no --> R["🔁 Revise, up to 2 times"]
    V1 -- yes --> V2{"Entailment check<br/>does it support the claim?"}
    V2 -- no --> R
    R --> L
    V2 -- yes --> O["✅ Verified answer + sources"]
    O --> G["🧾 Audit log"]

    classDef input fill:#14507a,stroke:#0b2a45,color:#ffffff
    classDef security fill:#7b2d8e,stroke:#4a1a57,color:#ffffff
    classDef ai fill:#d97757,stroke:#8f4a30,color:#ffffff
    classDef check fill:#f2b84b,stroke:#a8741a,color:#1c1c1a
    classDef good fill:#2ea44f,stroke:#17692f,color:#ffffff
    classDef retry fill:#c0392b,stroke:#7d2118,color:#ffffff
    classDef store fill:#0f9d8a,stroke:#0a6a5d,color:#ffffff
    class D,P,C,Q input
    class A security
    class L,H ai
    class V1,V2 check
    class O,G good
    class R retry
    class E store
```

### 🛡️ Design choices that matter for legal work

| | Choice | Why |
|---|---|---|
| 🔒 | **Filter before retrieval** | Permitted document IDs are computed first and every query is restricted to them, so forbidden text is never retrieved or sent to the model. Ethical walls beat every other rule, admins included. |
| 🚫 | **No fabricated authority** | Each citation needs a quote found verbatim, on whole-word boundaries, in the cited passage. That stops "either party may assign" matching inside "*Neither* party may assign". An LLM check then confirms the quote supports the claim. Failures show as *rejected*, never verified. |
| 🧩 | **Structure-aware chunks** | Chunks follow Articles and numbered sections and carry the section label and page, so a retrieved passage is a whole provision. |
| 🔀 | **Hybrid search** | Keywords catch defined terms, section numbers and case names exactly. Embeddings catch paraphrase. Fused with Reciprocal Rank Fusion. |
| 🙋 | **Abstention** | If nothing relevant is accessible, the model is not called and the answer is "insufficient evidence". |
| 🧾 | **Audit log** | Every question, retrieved chunk ID and outcome is logged per user. |

---

## 🚀 Quick start

```bash
git clone https://github.com/<you>/legal-rag.git && cd legal-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",local-embeddings" for local embeddings (see below)
cp .env.example .env               # add ANTHROPIC_API_KEY (and VOYAGE_API_KEY if you use Voyage)
cp data/users.example.json users.json   # DEMO users and keys: replace before any real use
pytest -q                          # 42 tests, no API key needed
```

### 🎬 Try it on the sample documents

```bash
legal-rag --user admin ingest --manifest data/sample/manifest.json
legal-rag --user alice ask "Can the supplier assign the agreement if it is acquired?"
legal-rag --user alice docs
legal-rag --user admin audit
```

**See permissions in action.** `bob` is walled off from the settlement memo and `carol` is not staffed on matter M-2024-001:

```bash
legal-rag --user alice ask "What is the client's settlement authority?"   # finds the walled memo
legal-rag --user bob   ask "What is the client's settlement authority?"   # cannot see it
```

<details>
<summary><b>📝 Contract review and due diligence</b></summary>

```bash
legal-rag --user alice docs                                  # copy a contract's doc_id
legal-rag --user alice review <doc_id> --playbook data/playbook.example.json
legal-rag --user alice diligence M-2024-001
```
</details>

<details>
<summary><b>📥 Ingest your own files</b></summary>

Restricted by default. `public` must be explicit.

```bash
legal-rag --user admin ingest ./contracts --doc-type contract --matter M-2025-014 --client C-300
legal-rag --user admin ingest ./opinions  --doc-type case_law --visibility public
legal-rag --user admin ingest memo.docx   --doc-type memo --matter M-2025-014 --wall bob
legal-rag --user admin delete --matter M-2025-014            # when a matter closes
```
</details>

<details>
<summary><b>🌐 Web UI and API</b></summary>

```bash
legal-rag serve              # http://127.0.0.1:8000  (UI at /, docs at /docs)
curl -X POST localhost:8000/ask -H 'X-API-Key: demo-alice-key' -H 'content-type: application/json' \
  -d '{"question": "Which state'"'"'s law governs the agreement?"}'
```

Routes: `POST /ask` · `GET /documents` · `POST /contracts/{doc_id}/review` · `POST /diligence` · `GET /audit` (admin)
</details>

### 🧠 Embeddings

| `EMBED_BACKEND` | Notes |
|---|---|
| 🟢 `voyage` | Voyage AI `voyage-law-2`, tuned for legal text. Needs `VOYAGE_API_KEY`. Best quality. |
| 🔵 `fastembed` | Local ONNX model, nothing leaves the machine. `pip install -e ".[local-embeddings]"` |
| 🟠 `hash` | Offline fallback for tests. **Weak**: use a real embedder for anything else. |
| ⚪ `auto` (default) | Voyage if the key is set, else fastembed if installed, else hash with a warning. |

> [!NOTE]
> A database is tied to one embedder. Switching requires re-ingesting into a fresh `DB_PATH`.

---

## 📊 Evaluation

```bash
EMBED_BACKEND=hash python evals/run_retrieval_eval.py   # offline, free, fails on any permission leak
python evals/run_answer_eval.py                         # live API calls; verified/rejected claim rates
```

Retrieval on the 5-document synthetic sample with the weak `hash` fallback embedder
(re-run with your real embedder and add your numbers):

| Metric | Result |
|---|---|
| 🎯 Recall@5 | **7/8** (88%) |
| 📈 MRR | **0.62** |
| 🔐 Permission leaks | **0** |

> [!TIP]
> The sample set is tiny and synthetic. Before relying on the system, build a test set of questions
> written by your own lawyers over your own document types, and track recall, citation validity and abstention.

## 🗺️ Project layout

```
src/legal_rag/
  security.py     access rules: matters, public docs, ethical walls; hashed API keys
  store.py        SQLite: documents, chunks, FTS5 BM25, vectors, audit log (swap for pgvector at scale)
  ingest/         parsers (PDF/DOCX/TXT), legal-aware chunker, ingest pipeline
  embeddings.py   Voyage, fastembed, and hash backends
  retrieval.py    permission filter + hybrid search + RRF + optional LLM rerank (RERANK=true)
  answer.py       cited drafting, exact-quote check, entailment check, revision loop
  modules/        contracts.py (clause extraction, playbook), diligence.py
  api.py  cli.py  static/index.html
data/sample/      SYNTHETIC documents (fictional parties and cases)
tests/  evals/  docs/SECURITY.md
```

## ⚠️ Known limitations

- 🖨️ **Scanned PDFs** are rejected with a clear message: run OCR (`ocrmypdf`) first.
- 📈 **Scale:** vector scan with numpy suits a few hundred thousand chunks; use Postgres/pgvector beyond that.
- 🔑 **Auth** is API-key based for the demo. Production needs SSO and permission sync from the firm's document management system.
- 📄 **Contract review** sends the whole contract in one prompt (limit: `MAX_CONTEXT_CHARS`).
- 🧪 The quote check proves a quote *exists*; the LLM entailment check judges whether it *supports* the claim. The second step is a model judgement, so the interface shows the full passage beside every claim.
- 🎭 Sample documents are fictional. Do not cite them or treat them as law.

## 📜 License

MIT (add your `LICENSE` file).

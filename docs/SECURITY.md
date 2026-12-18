# Security and deployment guide

This system is built to be reviewed by a law firm's IT, security and risk teams. This document says
what it does, what it deliberately does not do, and what the firm must add before production use.

## What the code enforces

| Control | How |
|---|---|
| **Matter-based access** | Each document carries a `matter_id`. Users see restricted documents only for matters they are staffed on. |
| **Ethical walls** | `walled_users` on a document blocks named users, including admins. Checked first, before every other rule. |
| **Filter before retrieval** | The set of permitted document IDs is computed first and every keyword and vector query is restricted to it. Forbidden text is never retrieved, scored, or sent to the model. |
| **No existence leaks** | Forbidden and missing documents both return "not found". |
| **No fabricated citations** | Every citation must carry a quote found verbatim (whole-word) in the cited passage, then an LLM entailment check confirms the quote supports the claim. Failures are shown as rejected, never as verified. |
| **Abstention** | With no accessible or relevant material the model is not called and the answer is "insufficient evidence". |
| **Audit log** | Every question, the chunk IDs retrieved, and the outcome are logged per user. There is no update or delete path in the code. |
| **Hashed API keys** | `users.json` stores SHA-256 hashes, compared in constant time. |
| **Deletion** | `legal-rag delete --matter M-123` removes documents, chunks, text index and vectors when a matter closes. |

## What it does NOT do (you must add these)

1. **Single sign-on.** API keys are a demo mechanism. Put the service behind the firm's SSO (OIDC/SAML)
   and derive each user's matters from the document management system (iManage, NetDocuments) so
   staffing changes propagate automatically.
2. **Document-system permission sync.** Ingestion takes matter and wall metadata from a manifest or
   flags. A production deployment must read these from the source system and re-sync on change,
   or permissions will drift.
3. **TLS and network controls.** Serve only over HTTPS behind a reverse proxy. Compose binds to localhost.
4. **Encryption at rest.** SQLite is not encrypted. Use an encrypted volume, or move to Postgres with
   disk and column encryption.
5. **Tamper-evident audit.** The audit table is append-only by convention. Ship it to the firm's SIEM or
   write-once storage for real tamper resistance.
6. **OCR.** Scanned PDFs are rejected with a clear message. Run `ocrmypdf` first.
7. **Scale.** Vector search scans with numpy: fine for a few hundred thousand chunks. Beyond that,
   replace `store.py` with a Postgres/pgvector implementation (same method signatures).

## Data handling with the model provider

Question text and retrieved passages are sent to the Anthropic API to generate and verify answers, and
to Voyage AI if `EMBED_BACKEND=voyage`. Before using real client material:

- Obtain the firm's commercial terms with **zero data retention** for both providers, and confirm they
  satisfy client engagement letters and outside-counsel guidelines.
- Get written approval from the firm's information security and general counsel teams.
- Some clients prohibit any third-party AI processing. For those matters, use `EMBED_BACKEND=fastembed`
  (embeddings stay local) and run generation on an approved private deployment of the model.

## Professional responsibility

Output is a research aid. A lawyer must read the cited passages and take responsibility for the work
product. The interface shows the exact quoted text and full passage beside every claim so verification
is fast, and shows rejected claims rather than hiding them.

## Reporting a vulnerability

Open a private security advisory on the repository rather than a public issue.

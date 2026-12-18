"""Cited answering with two independent checks on every claim.

1. Exact-quote check (deterministic): each citation must carry a quote that appears verbatim in
   the cited passage. This catches fabricated authority, the failure that gets lawyers sanctioned.
2. Entailment check (LLM): the quoted text must actually support the claim as stated.

Claims that fail are fed back to the model for revision (up to MAX_REVISIONS times). Whatever still
fails is returned as `rejected` and never presented as verified.
"""

import re

from legal_rag import llm
from legal_rag.container import Container
from legal_rag.models import (
    AnswerDraft,
    AnswerResult,
    CitedSource,
    DraftClaim,
    Hit,
    RejectedClaim,
    User,
    ValidationResult,
    VerifiedClaim,
)
from legal_rag.retrieval import search

MIN_QUOTE_CHARS = 15

DRAFT_SYSTEM = """You are a legal research assistant for a law firm. Answer the question using ONLY
the numbered sources provided. Rules:
- Every claim is ONE specific statement, and must carry at least one citation.
- Each citation gives a source label (like S1) and a quote copied EXACTLY, character for character,
  from that source (15-300 characters). Never paraphrase inside a quote.
- Do not use outside legal knowledge. Do not state what a case held unless the source says so.
- If the sources do not answer the question, set insufficient_evidence=true, leave claims empty,
  and describe what is missing in `gaps`.
- Do not give legal advice or a conclusion beyond what the sources state."""

CHECK_SYSTEM = """You are a strict legal fact-checker. For each numbered claim you get the claim and
the quoted source text it relies on. Mark supported=true ONLY if the quoted text directly states or
clearly entails the claim. Mark false if the claim adds parties, numbers, dates, scope, conditions or
conclusions the quotes do not contain. Give a one-sentence reason. One verdict per claim index."""


def _norm(text: str) -> str:
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u201c", '"').replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-"))
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    """True if `quote` appears verbatim in `text` (ignoring case and whitespace), on whole-word
    boundaries. Whole-word matching stops a quote starting mid-word, e.g. "either party may assign"
    matching inside "Neither party may assign", which would silently drop a negation."""
    q = _norm(quote).strip(" .\"'")
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(q) + r"(?![a-z0-9])", _norm(text)) is not None


def format_sources(hits: list[Hit]) -> tuple[str, dict[str, Hit]]:
    labelled = {f"S{i}": h for i, h in enumerate(hits, 1)}
    blocks = []
    for label, h in labelled.items():
        where = f"{h.doc_title}" + (f", p.{h.chunk.page}" if h.chunk.page else "")
        if h.chunk.section:
            where += f", {h.chunk.section}"
        blocks.append(f"[{label}] ({where})\n{h.chunk.text}")
    return "\n\n---\n\n".join(blocks), labelled


def check_claims(draft_claims: list[DraftClaim], sources: dict[str, Hit]) -> dict[int, str]:
    """Return {claim_index: reason} for claims that fail either check."""
    problems: dict[int, str] = {}
    to_llm: list[tuple[int, DraftClaim]] = []
    for i, claim in enumerate(draft_claims):
        if not claim.citations:
            problems[i] = "no citation"
            continue
        bad = []
        for cit in claim.citations:
            hit = sources.get(cit.source)
            if hit is None:
                bad.append(f"unknown source {cit.source}")
            elif not quote_in_text(cit.quote, hit.chunk.text):
                bad.append(f"quote not found verbatim in {cit.source}")
        if bad:
            problems[i] = "; ".join(bad)
        else:
            to_llm.append((i, claim))

    if to_llm:
        blocks = [
            f"Claim {i}: {claim.text}\nQuoted text:\n" + "\n".join(f'- "{c.quote}"' for c in claim.citations)
            for i, claim in to_llm
        ]
        result = llm.structured(ValidationResult).invoke(
            [("system", CHECK_SYSTEM), ("human", "\n\n---\n\n".join(blocks))]
        )
        checked = {i for i, _ in to_llm}
        verdicts = {v.claim_index: v for v in result.verdicts}
        for i in checked:
            v = verdicts.get(i)
            if v is None:
                problems[i] = "no verdict returned by checker"
            elif not v.supported:
                problems[i] = f"not supported by the quoted text: {v.reason}"
    return problems


def _to_verified(claim: DraftClaim, sources: dict[str, Hit]) -> VerifiedClaim:
    cites = []
    for cit in claim.citations:
        h = sources[cit.source]
        cites.append(CitedSource(
            label=cit.source, chunk_id=h.chunk.chunk_id, doc_id=h.chunk.doc_id, doc_title=h.doc_title,
            page=h.chunk.page, section=h.chunk.section, quote=cit.quote, passage=h.chunk.text,
        ))
    return VerifiedClaim(text=claim.text, citations=cites)


def ask(
    c: Container,
    user: User,
    question: str,
    *,
    doc_type: str | None = None,
    matter_id: str | None = None,
    action: str = "ask",
) -> AnswerResult:
    hits = search(c, user, question, doc_type=doc_type, matter_id=matter_id)
    chunk_ids = [h.chunk.chunk_id for h in hits]

    if not hits:
        result = AnswerResult(
            question=question, status="insufficient_evidence", retrieved_chunk_ids=[],
            gaps="No documents available to you matched this question.",
        )
        c.store.log_audit(user.id, action, {"question": question, "chunks": [],
                                             "doc_type": doc_type, "matter_id": matter_id}, result.status)
        return result

    source_text, sources = format_sources(hits)
    base_prompt = f"Question: {question}\n\nSources:\n{source_text}"
    feedback = ""
    draft = AnswerDraft(claims=[], insufficient_evidence=True)
    problems: dict[int, str] = {}
    attempts = 0

    for attempt in range(c.settings.max_revisions + 1):
        attempts = attempt + 1
        prompt = base_prompt
        if feedback:
            prompt += f"\n\nYour previous draft had problems. Fix them or drop those claims:\n{feedback}"
        draft = llm.structured(AnswerDraft).invoke([("system", DRAFT_SYSTEM), ("human", prompt)])
        if draft.insufficient_evidence or not draft.claims:
            problems = {}
            break
        problems = check_claims(draft.claims, sources)
        if not problems:
            break
        feedback = "\n".join(f'- "{draft.claims[i].text}": {why}' for i, why in problems.items())

    verified = [_to_verified(cl, sources) for i, cl in enumerate(draft.claims) if i not in problems]
    rejected = [RejectedClaim(text=draft.claims[i].text, reason=why) for i, why in problems.items()]
    if not verified:
        status = "insufficient_evidence"
    elif rejected:
        status = "partial"
    else:
        status = "verified"

    result = AnswerResult(
        question=question, status=status, claims=verified, rejected=rejected, gaps=draft.gaps,
        attempts=attempts, retrieved_chunk_ids=chunk_ids,
    )
    c.store.log_audit(
        user.id, action,
        {"question": question, "chunks": chunk_ids, "doc_type": doc_type, "matter_id": matter_id,
         "verified": len(verified), "rejected": len(rejected), "attempts": attempts},
        status,
    )
    return result

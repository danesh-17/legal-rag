"""Contract review: clause extraction and playbook comparison, with verbatim-quote verification."""

from typing import Literal

from pydantic import BaseModel, Field

from legal_rag import llm
from legal_rag.answer import quote_in_text
from legal_rag.container import Container
from legal_rag.models import User

CLAUSE_TYPES = [
    "governing_law", "term_and_termination", "indemnification", "limitation_of_liability",
    "assignment_and_change_of_control", "confidentiality", "non_compete_non_solicit",
    "payment_terms", "dispute_resolution", "insurance", "ip_ownership", "data_protection",
]


class ExtractedClause(BaseModel):
    clause_type: str
    source: str = Field(description="Source label such as S3")
    quote: str = Field(description="Verbatim text of the clause (15-400 characters)")
    summary: str


class ClauseExtraction(BaseModel):
    clauses: list[ExtractedClause]


class PlaybookRule(BaseModel):
    clause_type: str
    requirement: str
    severity: Literal["high", "medium", "low"] = "medium"


class RuleAssessment(BaseModel):
    clause_type: str
    status: Literal["compliant", "deviation", "missing"]
    explanation: str
    source: str | None = None
    quote: str | None = None


class PlaybookAssessment(BaseModel):
    assessments: list[RuleAssessment]


class VerifiedClause(BaseModel):
    clause_type: str
    summary: str
    quote: str
    page: int | None = None
    section: str = ""
    chunk_id: str


class Finding(BaseModel):
    clause_type: str
    severity: str
    requirement: str
    status: Literal["compliant", "deviation", "missing", "needs_review"]
    explanation: str
    quote: str | None = None
    page: int | None = None
    section: str = ""


class ContractReview(BaseModel):
    doc_id: str
    title: str
    clauses: list[VerifiedClause]
    missing_clause_types: list[str]
    unverified_extractions: int = 0
    findings: list[Finding] = Field(default_factory=list)


EXTRACT_SYSTEM = """You extract clauses from a contract. Use ONLY the numbered sources. For each clause
type that is present, return its source label and a quote copied EXACTLY, character for character, from
that source (the operative sentence(s), 15-400 characters), plus a one-sentence neutral summary. Skip
clause types that are not present. Never invent or paraphrase inside a quote."""

PLAYBOOK_SYSTEM = """You compare a contract to a law firm's playbook. Use ONLY the numbered sources.
For each playbook rule decide: compliant, deviation, or missing (the contract has no such clause).
For compliant or deviation, give the source label and a quote copied EXACTLY from that source.
Explain in one or two sentences. Do not give advice beyond the comparison."""


def _load(c: Container, user: User, doc_id: str):
    meta = c.store.get_document(user, doc_id)  # raises NotFound if absent or not permitted
    chunks = c.store.doc_chunks(doc_id)
    labelled = {f"S{i}": ch for i, ch in enumerate(chunks, 1)}
    body = "\n\n---\n\n".join(
        f"[{lab}] ({ch.section or 'untitled section'}"
        + (f", p.{ch.page}" if ch.page else "") + f")\n{ch.text}"
        for lab, ch in labelled.items()
    )
    if len(body) > c.settings.max_context_chars:
        raise ValueError(
            f"'{meta.title}' is too long to review in one pass ({len(body):,} characters). "
            "Split it or raise MAX_CONTEXT_CHARS."
        )
    return meta, labelled, body


def review_contract(
    c: Container, user: User, doc_id: str, playbook: list[PlaybookRule] | None = None
) -> ContractReview:
    meta, labelled, body = _load(c, user, doc_id)

    extraction = llm.structured(ClauseExtraction).invoke([
        ("system", EXTRACT_SYSTEM),
        ("human", f"Clause types: {', '.join(CLAUSE_TYPES)}\n\nContract:\n{body}"),
    ])
    clauses: list[VerifiedClause] = []
    unverified = 0
    for item in extraction.clauses:
        chunk = labelled.get(item.source)
        if chunk is not None and quote_in_text(item.quote, chunk.text):
            clauses.append(VerifiedClause(
                clause_type=item.clause_type, summary=item.summary, quote=item.quote,
                page=chunk.page, section=chunk.section, chunk_id=chunk.chunk_id))
        else:
            unverified += 1
    found = {cl.clause_type for cl in clauses}
    review = ContractReview(
        doc_id=doc_id, title=meta.title, clauses=clauses,
        missing_clause_types=[t for t in CLAUSE_TYPES if t not in found], unverified_extractions=unverified,
    )

    if playbook:
        rules = "\n".join(f"- {r.clause_type} [{r.severity}]: {r.requirement}" for r in playbook)
        assessed = llm.structured(PlaybookAssessment).invoke([
            ("system", PLAYBOOK_SYSTEM), ("human", f"Playbook rules:\n{rules}\n\nContract:\n{body}"),
        ])
        by_type = {a.clause_type: a for a in assessed.assessments}
        for rule in playbook:
            a = by_type.get(rule.clause_type)
            if a is None:
                review.findings.append(Finding(
                    clause_type=rule.clause_type, severity=rule.severity, requirement=rule.requirement,
                    status="needs_review", explanation="The assessment returned no result for this rule."))
                continue
            chunk = labelled.get(a.source or "")
            ok = chunk is not None and a.quote is not None and quote_in_text(a.quote, chunk.text)
            if a.status == "missing":
                status, quote, chunk = "missing", None, None
            elif ok:
                status, quote = a.status, a.quote
            else:  # claimed compliant/deviation without a verifiable quote: never trust it
                status, quote, chunk = "needs_review", None, None
            review.findings.append(Finding(
                clause_type=rule.clause_type, severity=rule.severity, requirement=rule.requirement,
                status=status, explanation=a.explanation, quote=quote,
                page=chunk.page if chunk else None, section=chunk.section if chunk else ""))
    return review


def review_to_markdown(review: ContractReview) -> str:
    lines = [f"# Contract review: {review.title}", "", "## Clauses found", ""]
    for cl in review.clauses:
        loc = cl.section + (f", p.{cl.page}" if cl.page else "")
        lines += [f"- **{cl.clause_type}** ({loc}): {cl.summary}", f'  > "{cl.quote}"']
    if review.missing_clause_types:
        lines += ["", "## Not found", "", ", ".join(review.missing_clause_types)]
    if review.findings:
        lines += ["", "## Playbook comparison", ""]
        for f in review.findings:
            lines.append(f"- **{f.clause_type}** [{f.severity}] -> **{f.status}**: {f.explanation}")
            if f.quote:
                lines.append(f'  > "{f.quote}"')
    return "\n".join(lines)

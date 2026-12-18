"""Pydantic models shared across the system."""

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["contract", "case_law", "statute", "memo", "other"]


class User(BaseModel):
    id: str
    name: str = ""
    matters: list[str] = Field(default_factory=list)  # matter IDs this user is staffed on
    is_admin: bool = False


class DocMeta(BaseModel):
    doc_id: str
    title: str
    source_path: str = ""
    doc_type: DocType = "other"
    matter_id: str | None = None
    client_id: str | None = None
    # Safe default: restricted. "public" must be set explicitly (e.g. published case law).
    visibility: Literal["public", "restricted"] = "restricted"
    walled_users: list[str] = Field(default_factory=list)  # ethical wall: these users never see it
    ingested_at: str = ""


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    ord: int
    page: int | None = None
    section: str = ""
    text: str


class Hit(BaseModel):
    chunk: ChunkRecord
    doc_title: str
    doc_type: str
    score: float


# ---------- LLM output schemas (also used as structured-output schemas) ----------
class DraftCitation(BaseModel):
    source: str = Field(description="Source label such as S1")
    quote: str = Field(description="Verbatim text copied exactly from that source (15-300 characters)")


class DraftClaim(BaseModel):
    text: str = Field(description="One specific statement supported by the quoted source text")
    citations: list[DraftCitation]


class AnswerDraft(BaseModel):
    claims: list[DraftClaim]
    insufficient_evidence: bool = Field(
        default=False, description="True if the sources do not answer the question"
    )
    gaps: str = Field(default="", description="What is missing from the sources, if anything")


class ClaimVerdict(BaseModel):
    claim_index: int
    supported: bool
    reason: str


class ValidationResult(BaseModel):
    verdicts: list[ClaimVerdict]


class Rerank(BaseModel):
    ordered_labels: list[str] = Field(description="Source labels, most relevant first")


# ---------- Results returned to callers ----------
class CitedSource(BaseModel):
    label: str
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int | None = None
    section: str = ""
    quote: str
    passage: str  # full chunk text so the lawyer can read the surrounding context


class VerifiedClaim(BaseModel):
    text: str
    citations: list[CitedSource]


class RejectedClaim(BaseModel):
    text: str
    reason: str


class AnswerResult(BaseModel):
    question: str
    status: Literal["verified", "partial", "insufficient_evidence"]
    claims: list[VerifiedClaim] = Field(default_factory=list)
    rejected: list[RejectedClaim] = Field(default_factory=list)
    gaps: str = ""
    attempts: int = 0
    retrieved_chunk_ids: list[str] = Field(default_factory=list)

    @property
    def answer_text(self) -> str:
        lines = []
        for n, claim in enumerate(self.claims, 1):
            cites = " ".join(f"[{c.doc_title}, p.{c.page}]" if c.page else f"[{c.doc_title}]"
                             for c in claim.citations)
            lines.append(f"{n}. {claim.text} {cites}".rstrip())
        return "\n".join(lines)

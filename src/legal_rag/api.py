"""FastAPI service. Every route except /health requires an X-API-Key header."""

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from legal_rag.answer import ask
from legal_rag.container import Container, build_container
from legal_rag.models import AnswerResult, User
from legal_rag.modules.contracts import ContractReview, PlaybookRule, review_contract
from legal_rag.modules.diligence import DiligenceReport, run_diligence
from legal_rag.security import authenticate
from legal_rag.store import NotFound

app = FastAPI(title="Legal RAG", version="0.1.0")
_container: Container | None = None
STATIC = Path(__file__).parent / "static"


def get_container() -> Container:
    global _container
    if _container is None:
        _container = build_container()
    return _container


def current_user(
    x_api_key: str | None = Header(default=None), c: Container = Depends(get_container)
) -> User:
    user = authenticate(x_api_key, c.settings.users_file)
    if user is None:
        raise HTTPException(401, "Missing or invalid API key")
    return user


class AskRequest(BaseModel):
    question: str = Field(min_length=8, max_length=2000)
    doc_type: str | None = None
    matter_id: str | None = None


class ReviewRequest(BaseModel):
    playbook: list[PlaybookRule] | None = None


class DiligenceRequest(BaseModel):
    matter_id: str
    topics: list[str] | None = None


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/documents")
def documents(user: User = Depends(current_user), c: Container = Depends(get_container)) -> list[dict]:
    return [d.model_dump(exclude={"source_path", "walled_users"}) for d in c.store.list_documents(user)]


@app.post("/ask")
def ask_route(
    req: AskRequest, user: User = Depends(current_user), c: Container = Depends(get_container)
) -> dict:
    result: AnswerResult = ask(c, user, req.question, doc_type=req.doc_type, matter_id=req.matter_id)
    return {**result.model_dump(), "answer_text": result.answer_text}


@app.post("/contracts/{doc_id}/review")
def review_route(
    doc_id: str, req: ReviewRequest, user: User = Depends(current_user),
    c: Container = Depends(get_container),
) -> ContractReview:
    try:
        review = review_contract(c, user, doc_id, req.playbook)
    except NotFound:
        raise HTTPException(404, "Document not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    c.store.log_audit(user.id, "contract_review", {"doc_id": doc_id}, "ok")
    return review


@app.post("/diligence")
def diligence_route(
    req: DiligenceRequest, user: User = Depends(current_user), c: Container = Depends(get_container)
) -> DiligenceReport:
    return run_diligence(c, user, req.matter_id, req.topics)


@app.get("/audit")
def audit(limit: int = 100, user: User = Depends(current_user), c: Container = Depends(get_container)) -> list[dict]:
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    return c.store.read_audit(limit)

"""Runtime settings from environment variables (and a local .env file)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: str
    model: str
    embed_backend: str
    local_embed_model: str
    voyage_model: str
    users_file: str
    top_k: int
    candidate_k: int
    rerank: bool
    max_revisions: int
    chunk_chars: int
    chunk_overlap: int
    max_context_chars: int
    structured_method: str


def get_settings() -> Settings:
    return Settings(
        db_path=os.getenv("DB_PATH", "data/legal_rag.sqlite"),
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        embed_backend=os.getenv("EMBED_BACKEND", "auto").lower(),
        local_embed_model=os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-law-2"),
        users_file=os.getenv("USERS_FILE", "users.json"),
        top_k=int(os.getenv("TOP_K", "6")),
        candidate_k=int(os.getenv("CANDIDATE_K", "30")),
        rerank=_bool("RERANK", False),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
        chunk_chars=int(os.getenv("CHUNK_CHARS", "1800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "150000")),
        structured_method=os.getenv("STRUCTURED_METHOD", "json_schema"),
    )

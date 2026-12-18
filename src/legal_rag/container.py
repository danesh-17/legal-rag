"""Bundles the long-lived objects (settings, store, embedder) so they are built once."""

from dataclasses import dataclass

from legal_rag.config import Settings, get_settings
from legal_rag.embeddings import Embedder, get_embedder
from legal_rag.store import Store


@dataclass
class Container:
    settings: Settings
    store: Store
    embedder: Embedder


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or get_settings()
    store = Store(settings.db_path)
    embedder = get_embedder(settings)
    store.check_embedder(embedder.name, embedder.dim)
    return Container(settings=settings, store=store, embedder=embedder)

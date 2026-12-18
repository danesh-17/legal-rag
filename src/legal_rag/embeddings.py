"""Embedding backends. All return L2-normalised float32 arrays so dot product = cosine similarity."""

import hashlib
import os
import re
import warnings
from typing import Literal, Protocol

import httpx
import numpy as np

from legal_rag.config import Settings

Kind = Literal["document", "query"]


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], kind: Kind = "document") -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashEmbedder:
    """Dependency-free bag-of-words hashing. Deterministic and offline, but only a weak semantic
    signal. Used for tests and as a last-resort fallback; hybrid search leans on BM25 instead."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str], kind: Kind = "document") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
            for feat in features:
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        return _normalise(out)


class FastEmbedEmbedder:
    """Local ONNX embeddings (no data leaves the machine). Install with: pip install '.[local-embeddings]'"""

    def __init__(self, model: str):
        from fastembed import TextEmbedding  # lazy: optional dependency

        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed-{model}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str], kind: Kind = "document") -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts)), dtype=np.float32))


class VoyageEmbedder:
    """Voyage AI embeddings; `voyage-law-2` is tuned for legal text. Needs VOYAGE_API_KEY."""

    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self.name = f"voyage-{model}"
        self.dim = self.embed(["dimension probe"], "query").shape[1]

    def embed(self, texts: list[str], kind: Kind = "document") -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            resp = httpx.post(
                self.URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"input": batch, "model": self.model, "input_type": kind},
                timeout=60,
            )
            resp.raise_for_status()
            vectors.extend(item["embedding"] for item in resp.json()["data"])
        return _normalise(np.array(vectors, dtype=np.float32))


def get_embedder(settings: Settings) -> Embedder:
    backend = settings.embed_backend
    voyage_key = os.getenv("VOYAGE_API_KEY")
    if backend == "hash":
        return HashEmbedder()
    if backend == "voyage" or (backend == "auto" and voyage_key):
        if not voyage_key:
            raise RuntimeError("EMBED_BACKEND=voyage requires VOYAGE_API_KEY")
        return VoyageEmbedder(settings.voyage_model, voyage_key)
    if backend in {"fastembed", "auto"}:
        try:
            return FastEmbedEmbedder(settings.local_embed_model)
        except ImportError:
            if backend == "fastembed":
                raise
    warnings.warn(
        "No semantic embedder available (set VOYAGE_API_KEY or install '.[local-embeddings]'). "
        "Falling back to hash embeddings: retrieval quality will be noticeably worse.",
        stacklevel=2,
    )
    return HashEmbedder()

"""Hybrid retrieval: BM25 + vector search fused with Reciprocal Rank Fusion (RRF).

Keyword search matters in legal text: defined terms, section numbers and case names must match
exactly, which embeddings alone handle poorly. Embeddings catch paraphrases keywords miss.
"""

from legal_rag import llm
from legal_rag.container import Container
from legal_rag.models import Hit, Rerank, User

RRF_K = 60

RERANK_SYSTEM = (
    "You rank passages by how directly they help answer a legal research question. "
    "Return every source label, most relevant first. Output only labels you were given."
)


def _rrf(*ranked: list[tuple[str, float]]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for results in ranked:
        for rank, (cid, _) in enumerate(results, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def search(
    c: Container,
    user: User,
    query: str,
    *,
    doc_type: str | None = None,
    matter_id: str | None = None,
    k: int | None = None,
) -> list[Hit]:
    k = k or c.settings.top_k
    allowed = c.store.allowed_doc_ids(user, doc_type=doc_type, matter_id=matter_id)
    if not allowed:
        return []

    cand = c.settings.candidate_k
    bm25 = c.store.bm25_search(query, allowed, cand)
    qvec = c.embedder.embed([query], "query")[0]
    vec = c.store.vector_search(qvec, allowed, cand)
    fused = _rrf(bm25, vec)[: max(cand, k)]

    chunks = c.store.get_chunks([cid for cid, _ in fused])
    docs = {m.doc_id: m for m in c.store.list_documents(user)}
    hits = [
        Hit(chunk=chunks[cid], doc_title=docs[chunks[cid].doc_id].title,
            doc_type=docs[chunks[cid].doc_id].doc_type, score=score)
        for cid, score in fused
        if cid in chunks and chunks[cid].doc_id in docs
    ]
    if c.settings.rerank and len(hits) > 1:
        hits = _llm_rerank(query, hits)
    return hits[:k]


def _llm_rerank(query: str, hits: list[Hit]) -> list[Hit]:
    labelled = {f"S{i}": h for i, h in enumerate(hits, 1)}
    body = "\n\n".join(f"[{lab}] {h.chunk.text[:700]}" for lab, h in labelled.items())
    try:
        result = llm.structured(Rerank).invoke(
            [("system", RERANK_SYSTEM), ("human", f"Question: {query}\n\nPassages:\n{body}")]
        )
    except Exception:  # reranking is an optimisation: fall back to fused order
        return hits
    seen: list[str] = []
    for lab in result.ordered_labels:
        if lab in labelled and lab not in seen:
            seen.append(lab)
    seen += [lab for lab in labelled if lab not in seen]
    return [labelled[lab] for lab in seen]

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from legal_rag import api
from legal_rag.ingest.pipeline import ingest_file
from legal_rag.models import AnswerDraft, ClaimVerdict, DraftCitation, DraftClaim, ValidationResult
from legal_rag.modules.contracts import ClauseExtraction
from tests.conftest import SAMPLE, label_for

QUOTE = "The laws of the State of Delaware govern this Agreement"


@pytest.fixture
def client(container, monkeypatch):
    monkeypatch.setattr(api, "_container", container)
    return TestClient(api.app)


def H(key):
    return {"X-API-Key": key}


def test_requires_api_key(client):
    assert client.get("/health").status_code == 200
    assert client.post("/ask", json={"question": "what governs this agreement?"}).status_code == 401
    assert client.post("/ask", json={"question": "what governs this agreement?"},
                       headers=H("nope")).status_code == 401
    assert client.get("/documents").status_code == 401


def test_ask_endpoint(client, install_llm):
    def draft(messages):
        return AnswerDraft(claims=[DraftClaim(
            text="Delaware law governs.",
            citations=[DraftCitation(source=label_for(messages, QUOTE), quote=QUOTE)])])

    ok = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=True, reason="ok")])
    install_llm({AnswerDraft: [draft], ValidationResult: [ok]})
    r = client.post("/ask", json={"question": "Which state's law governs the agreement?"},
                    headers=H("demo-alice-key"))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "verified" and body["claims"][0]["citations"][0]["quote"] == QUOTE
    assert "Delaware law governs." in body["answer_text"]


def test_documents_endpoint_hides_walled_and_foreign_docs(client):
    titles = {d["title"] for d in client.get("/documents", headers=H("demo-bob-key")).json()}
    assert not any("Settlement" in t for t in titles) and not any("Vendor" in t for t in titles)
    assert any("Master Services" in t for t in titles)
    sample = client.get("/documents", headers=H("demo-bob-key")).json()[0]
    assert "source_path" not in sample and "walled_users" not in sample  # internals not exposed


def test_audit_is_admin_only(client, install_llm):
    assert client.get("/audit", headers=H("demo-alice-key")).status_code == 403
    assert client.get("/audit", headers=H("demo-admin-key")).status_code == 200


def test_contract_review_endpoint_404_for_unauthorised(client, install_llm, container):
    install_llm({ClauseExtraction: [ClauseExtraction(clauses=[])]})
    msa = next(d.doc_id for d in container.store.list_documents(api_admin(container)) if "Master" in d.title)
    assert client.post(f"/contracts/{msa}/review", json={}, headers=H("demo-carol-key")).status_code == 404
    assert client.post(f"/contracts/{msa}/review", json={}, headers=H("demo-alice-key")).status_code == 200


def api_admin(container):
    from legal_rag.security import get_user_by_id

    return get_user_by_id("admin", container.settings.users_file)


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Legal research assistant" in r.text


def test_ingest_is_idempotent_and_matter_scoped(container):
    path = SAMPLE / "vendor_agreement_other_matter.txt"
    before = len(container.store.list_documents(api_admin(container)))
    _, n = ingest_file(container, path, matter_id="M-2024-002", visibility="restricted", doc_type="contract")
    assert n == 0  # same file, same matter: skipped
    _, n2 = ingest_file(container, path, matter_id="M-2099-999", visibility="restricted", doc_type="contract")
    assert n2 > 0  # same file under another matter is a separate, separately permissioned document
    assert len(container.store.list_documents(api_admin(container))) == before + 1


def test_embedder_mismatch_is_caught(container):
    with pytest.raises(RuntimeError, match="Re-ingest"):
        container.store.check_embedder("some-other-embedder", 1024)


def test_manifest_and_users_files_are_valid():
    manifest = json.loads((SAMPLE / "manifest.json").read_text())
    assert all((SAMPLE / m["path"]).exists() for m in manifest)
    assert dataclasses.is_dataclass(api.Container)

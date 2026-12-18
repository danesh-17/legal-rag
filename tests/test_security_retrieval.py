import json

from legal_rag.models import DocMeta, User
from legal_rag.retrieval import search
from legal_rag.security import authenticate, can_access, hash_key
from tests.conftest import ADMIN, ALICE, BOB, CAROL, USERS_FILE, doc_id_by_title


def _doc(**kw):
    return DocMeta(doc_id="d", title="t", **kw)


def test_access_rules():
    assert can_access(User(id="u", matters=["M1"]), _doc(matter_id="M1"))
    assert not can_access(User(id="u", matters=["M2"]), _doc(matter_id="M1"))
    assert not can_access(User(id="u"), _doc())  # restricted, no matter: nobody but admin
    assert can_access(User(id="u"), _doc(visibility="public"))
    assert can_access(User(id="a", is_admin=True), _doc(matter_id="M1"))


def test_ethical_wall_beats_everything():
    admin = User(id="a", is_admin=True)
    assert not can_access(admin, _doc(matter_id="M1", walled_users=["a"]))
    assert not can_access(admin, _doc(visibility="public", walled_users=["a"]))


def test_authentication_uses_hashed_keys():
    assert authenticate("demo-alice-key", USERS_FILE).id == "alice"
    assert authenticate("demo-admin-key", USERS_FILE).is_admin is True
    assert authenticate("wrong", USERS_FILE) is None
    assert authenticate(None, USERS_FILE) is None
    raw = json.loads(open(USERS_FILE).read())
    assert "demo-alice-key" not in json.dumps(raw)  # raw keys never stored
    assert hash_key("demo-alice-key") in json.dumps(raw)


def test_search_finds_relevant_clause(container):
    hits = search(container, ALICE, "Can the supplier assign the agreement on a change of control?")
    assert hits
    assert "change of control of Supplier" in hits[0].chunk.text


def test_walled_user_never_sees_walled_document(container):
    for q in ["settlement authority two million dollars", "settlement negotiation approach mediation"]:
        titles = {h.doc_title for h in search(container, BOB, q, k=20)}
        assert not any("Settlement Strategy" in t for t in titles)
    # ...while Alice (not walled) can find it
    titles = {h.doc_title for h in search(container, ALICE, "settlement authority", k=20)}
    assert any("Settlement Strategy" in t for t in titles)


def test_user_never_sees_other_matters(container):
    titles = {h.doc_title for h in search(container, ALICE, "exclusivity packaging New York", k=20)}
    assert not any("Vendor Supply" in t for t in titles)
    titles = {h.doc_title for h in search(container, CAROL, "exclusivity packaging New York", k=20)}
    assert any("Vendor Supply" in t for t in titles)


def test_public_case_law_visible_to_everyone(container):
    for user in (ALICE, BOB, CAROL):
        titles = {h.doc_title for h in search(container, user, "gross negligence liability cap", k=20)}
        assert any("Ridgeline" in t for t in titles)


def test_filters_by_type_and_matter(container):
    hits = search(container, ADMIN, "termination notice", doc_type="contract", k=20)
    assert hits and all(h.doc_type == "contract" for h in hits)
    hits = search(container, ADMIN, "termination notice", matter_id="M-2024-002", k=20)
    assert hits and all("Vendor" in h.doc_title for h in hits)


def test_no_accessible_docs_returns_nothing(container):
    assert search(container, User(id="stranger"), "indemnification") == [] or all(
        h.doc_type == "case_law" for h in search(container, User(id="stranger"), "indemnification")
    )


def test_delete_removes_from_search(container):
    doc_id = doc_id_by_title(container, ADMIN, "Vendor Supply")
    container.store.delete_document(doc_id)
    hits = search(container, ADMIN, "exclusivity packaging", k=20)
    assert not any("Vendor Supply" in h.doc_title for h in hits)


def test_delete_matter(container):
    assert container.store.delete_matter("M-2024-002") == 1
    assert not any("Vendor" in d.title for d in container.store.list_documents(ADMIN))

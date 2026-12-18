from legal_rag.answer import ask, quote_in_text
from legal_rag.models import AnswerDraft, ClaimVerdict, DraftCitation, DraftClaim, User, ValidationResult
from tests.conftest import ALICE, label_for

Q = "Can the supplier assign the agreement if it is acquired?"
REAL_QUOTE = "A change of control of Supplier shall be deemed an assignment requiring Customer's prior written consent."
FAKE_QUOTE = "Supplier may freely assign this Agreement to any acquirer without consent of any kind."


def good_draft(messages):
    return AnswerDraft(claims=[DraftClaim(
        text="A change of control of the Supplier is treated as an assignment that needs Customer's consent.",
        citations=[DraftCitation(source=label_for(messages, REAL_QUOTE), quote=REAL_QUOTE)])])


def fake_draft(messages):
    return AnswerDraft(claims=[DraftClaim(
        text="Supplier may assign freely.",
        citations=[DraftCitation(source="S1", quote=FAKE_QUOTE)])])


OK = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=True, reason="ok")])
NO = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=False, reason="overstates")])


def test_quote_matching_is_whitespace_and_case_tolerant_but_exact():
    text = "Neither party   may assign\nthis Agreement without consent."
    assert quote_in_text("neither party may assign this agreement", text)
    assert not quote_in_text("either party may assign this agreement", text)
    assert not quote_in_text("short", "short text")  # too short to be a meaningful quote


def test_verified_answer(container, install_llm):
    install_llm({AnswerDraft: [good_draft], ValidationResult: [OK]})
    r = ask(container, ALICE, Q)
    assert r.status == "verified" and len(r.claims) == 1 and not r.rejected
    cite = r.claims[0].citations[0]
    assert cite.quote == REAL_QUOTE and "Master Services Agreement" in cite.doc_title
    assert REAL_QUOTE in cite.passage
    assert "[Master Services Agreement" in r.answer_text


def test_fabricated_quote_is_rejected_after_retries(container, install_llm):
    fake = install_llm({AnswerDraft: [fake_draft], ValidationResult: [OK]})
    r = ask(container, ALICE, Q)
    assert r.status == "insufficient_evidence"
    assert not r.claims and len(r.rejected) == 1
    assert "not found verbatim" in r.rejected[0].reason
    assert fake.calls[AnswerDraft] == 3  # 1 draft + 2 revisions
    assert fake.calls[ValidationResult] == 0  # never reaches the LLM check: deterministic check failed


def test_model_corrects_itself_after_feedback(container, install_llm):
    fake = install_llm({AnswerDraft: [fake_draft, good_draft], ValidationResult: [OK]})
    r = ask(container, ALICE, Q)
    assert r.status == "verified" and r.attempts == 2
    assert fake.calls[AnswerDraft] == 2


def test_entailment_failure_is_rejected(container, install_llm):
    install_llm({AnswerDraft: [good_draft], ValidationResult: [NO]})
    r = ask(container, ALICE, Q)
    assert r.status == "insufficient_evidence"
    assert "not supported by the quoted text" in r.rejected[0].reason


def test_partial_when_some_claims_fail(container, install_llm):
    def mixed(messages):
        good = good_draft(messages).claims[0]
        bad = fake_draft(messages).claims[0]
        return AnswerDraft(claims=[good, bad])

    ok1 = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=True, reason="ok")])
    install_llm({AnswerDraft: [mixed], ValidationResult: [ok1]})
    r = ask(container, ALICE, Q)
    assert r.status == "partial" and len(r.claims) == 1 and len(r.rejected) == 1


def test_model_can_abstain(container, install_llm):
    install_llm({AnswerDraft: [AnswerDraft(claims=[], insufficient_evidence=True, gaps="No such clause.")],
                 ValidationResult: [OK]})
    r = ask(container, ALICE, Q)
    assert r.status == "insufficient_evidence" and r.gaps == "No such clause."


def test_no_accessible_documents_skips_llm_entirely(container, install_llm):
    fake = install_llm({AnswerDraft: [good_draft], ValidationResult: [OK]})
    r = ask(container, User(id="stranger"), "indemnification of intellectual property claims", matter_id="NOPE")
    assert r.status == "insufficient_evidence"
    assert fake.calls[AnswerDraft] == 0


def test_every_question_is_audited(container, install_llm):
    install_llm({AnswerDraft: [good_draft], ValidationResult: [OK]})
    ask(container, ALICE, Q)
    rows = container.store.read_audit()
    assert rows[0]["user_id"] == "alice" and rows[0]["action"] == "ask"
    assert rows[0]["detail"]["question"] == Q and rows[0]["detail"]["chunks"]
    assert rows[0]["status"] == "verified"

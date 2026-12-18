import pytest

from legal_rag.models import AnswerDraft, ValidationResult
from legal_rag.modules.contracts import (
    ClauseExtraction,
    ExtractedClause,
    PlaybookAssessment,
    PlaybookRule,
    RuleAssessment,
    review_contract,
    review_to_markdown,
)
from legal_rag.modules.diligence import run_diligence
from legal_rag.store import NotFound
from tests.conftest import ADMIN, ALICE, CAROL, doc_id_by_title, label_for

GOV = "The laws of the State of Delaware govern this Agreement"
CAP = "Each party's total aggregate liability under this Agreement shall not exceed the fees paid or payable"


def extraction(messages):
    return ClauseExtraction(clauses=[
        ExtractedClause(clause_type="governing_law", source=label_for(messages, GOV), quote=GOV,
                        summary="Delaware law governs."),
        ExtractedClause(clause_type="limitation_of_liability", source="S1",
                        quote="Liability is unlimited for all claims of any kind whatsoever.",  # fabricated
                        summary="Unlimited."),
    ])


def test_clause_extraction_verifies_quotes(container, install_llm):
    install_llm({ClauseExtraction: [extraction]})
    doc_id = doc_id_by_title(container, ALICE, "Master Services")
    review = review_contract(container, ALICE, doc_id)
    assert [c.clause_type for c in review.clauses] == ["governing_law"]
    assert review.unverified_extractions == 1
    assert "limitation_of_liability" in review.missing_clause_types  # fabricated one did not count
    assert "governing_law" not in review.missing_clause_types
    assert review.clauses[0].section.startswith("9.")


def test_playbook_comparison(container, install_llm):
    def assess(messages):
        return PlaybookAssessment(assessments=[
            RuleAssessment(clause_type="limitation_of_liability", status="compliant",
                           explanation="Cap equals 12 months of fees.",
                           source=label_for(messages, CAP), quote=CAP),
            RuleAssessment(clause_type="insurance", status="missing", explanation="No insurance clause."),
            RuleAssessment(clause_type="indemnification", status="deviation",
                           explanation="Claims it is capped.", source="S1",
                           quote="The indemnity is capped at one thousand dollars in total."),  # fabricated
        ])

    install_llm({ClauseExtraction: [ClauseExtraction(clauses=[])], PlaybookAssessment: [assess]})
    rules = [PlaybookRule(clause_type=t, requirement="x") for t in
             ("limitation_of_liability", "insurance", "indemnification", "term_and_termination")]
    review = review_contract(container, ALICE, doc_id_by_title(container, ALICE, "Master Services"), rules)
    status = {f.clause_type: f.status for f in review.findings}
    assert status == {
        "limitation_of_liability": "compliant",
        "insurance": "missing",
        "indemnification": "needs_review",       # unverifiable quote is never trusted
        "term_and_termination": "needs_review",  # assessor returned nothing for this rule
    }
    md = review_to_markdown(review)
    assert "Playbook comparison" in md and CAP in md


def test_review_respects_access_control(container, install_llm):
    install_llm({ClauseExtraction: [ClauseExtraction(clauses=[])]})
    msa = doc_id_by_title(container, ADMIN, "Master Services")
    with pytest.raises(NotFound):
        review_contract(container, CAROL, msa)  # Carol is not on matter 001
    with pytest.raises(NotFound):
        review_contract(container, ALICE, "does-not-exist")  # same error: existence never leaks


def test_contract_too_long_is_rejected(container, install_llm):
    import dataclasses

    install_llm({ClauseExtraction: [ClauseExtraction(clauses=[])]})
    container.settings = dataclasses.replace(container.settings, max_context_chars=500)
    with pytest.raises(ValueError, match="too long"):
        review_contract(container, ALICE, doc_id_by_title(container, ALICE, "Master Services"))


def test_diligence_runs_scoped_to_matter(container, install_llm):
    seen = []

    def draft(messages):
        seen.append(messages[-1][1])
        return AnswerDraft(claims=[], insufficient_evidence=True, gaps="Nothing relevant.")

    install_llm({AnswerDraft: [draft], ValidationResult: []})
    report = run_diligence(container, ALICE, "M-2024-001", topics=["assignment", "termination"])
    assert [f.topic for f in report.findings] == ["assignment", "termination"]
    assert all("Vendor Supply" not in s for s in seen)  # other matter's documents never in the prompt
    md = report.to_markdown()
    assert "M-2024-001" in md and "No supported findings" in md

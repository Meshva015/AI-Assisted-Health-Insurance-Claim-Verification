"""End-to-end tests for the LangGraph claim verification workflow."""

from pathlib import Path

from src.config import DATASETS_DIR
from src.prompts.assessment_templates import (
    ASSESSMENT_STATUS_CONSISTENT,
    ASSESSMENT_STATUS_REVIEW_REQUIRED,
)
from src.workflow.graph import ClaimVerificationWorkflow


def test_workflow_valid_claim():
    workflow = ClaimVerificationWorkflow()
    report = workflow.run(
        claim_pdf_paths=sorted((DATASETS_DIR / "claim_valid").glob("*.pdf")),
        policy_pdf_path=DATASETS_DIR / "policy" / "health_insurance_policy.pdf",
    )

    assert report["preliminary_claim_assessment"]["status"] == ASSESSMENT_STATUS_CONSISTENT
    assert report["preliminary_claim_assessment"]["requires_human_review"] is True
    assert report["preliminary_claim_assessment"]["workflow_trace"] == [
        "Node A: process_documents",
        "Node B: retrieve_policy_clauses",
        "Node C: validate_claim",
        "Node D: generate_assessment",
    ]
    assert len(report["relevant_insurance_policy_clauses"]) > 0


def test_workflow_inconsistent_claim():
    workflow = ClaimVerificationWorkflow()
    report = workflow.run(
        claim_pdf_paths=sorted((DATASETS_DIR / "claim_inconsistent").glob("*.pdf")),
        policy_pdf_path=DATASETS_DIR / "policy" / "health_insurance_policy.pdf",
    )

    assert report["preliminary_claim_assessment"]["status"] == ASSESSMENT_STATUS_REVIEW_REQUIRED
    assert len(report["identified_inconsistencies"]) >= 3
    assert "discharge_summary" in report["missing_documents_or_information"]["missing_documents"]


def test_workflow_conditional_edge_skips_rag_when_unreadable(tmp_path: Path):
    workflow = ClaimVerificationWorkflow()
    report = workflow.run(
        claim_pdf_paths=[tmp_path / "missing.pdf"],
        policy_pdf_path=DATASETS_DIR / "policy" / "health_insurance_policy.pdf",
    )

    assert report["preliminary_claim_assessment"]["status"] == ASSESSMENT_STATUS_REVIEW_REQUIRED
    assert report["preliminary_claim_assessment"]["workflow_trace"] == [
        "Node A: process_documents",
        "Node D: generate_assessment",
    ]

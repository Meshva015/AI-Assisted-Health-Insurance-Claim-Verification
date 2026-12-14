"""Tests for claim validation rules engine."""

from src.config import DATASETS_DIR
from src.tools.claim_validator import ClaimValidator
from src.tools.extraction_tool import DocumentExtractionTool


def test_valid_claim_passes_validation():
    extractor = DocumentExtractionTool()
    validator = ClaimValidator()
    data = extractor.process_claim_documents(sorted((DATASETS_DIR / "claim_valid").glob("*.pdf")))
    result = validator.validate(data["extracted_documents"], data["consolidated_claim"])

    assert result["is_consistent"] is True
    assert result["total_issues"] == 0
    assert result["missing_documents"] == []
    assert result["missing_fields"] == []
    assert result["inconsistencies"] == []


def test_inconsistent_claim_flags_all_issues():
    extractor = DocumentExtractionTool()
    validator = ClaimValidator()
    data = extractor.process_claim_documents(sorted((DATASETS_DIR / "claim_inconsistent").glob("*.pdf")))
    result = validator.validate(data["extracted_documents"], data["consolidated_claim"])

    assert result["is_consistent"] is False
    assert "discharge_summary" in result["missing_documents"]
    rule_ids = {issue["rule_id"] for issue in result["all_issues"]}
    assert "VAL-001" in rule_ids  # missing mandatory doc
    assert "VAL-003" in rule_ids  # patient name mismatch
    assert "VAL-007" in rule_ids  # admission date outside policy period
    assert "VAL-008" in rule_ids  # discharge date outside policy period
    assert "VAL-009" in rule_ids  # invoice vs claim amount mismatch

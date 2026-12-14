"""Tests for PDF reading, text cleaning, and regex field extraction."""

from pathlib import Path

from src.config import DATASETS_DIR
from src.tools.extraction_tool import DocumentExtractionTool


def test_extract_valid_claim_documents():
    tool = DocumentExtractionTool()
    claim_dir = DATASETS_DIR / "claim_valid"
    result = tool.process_claim_documents(sorted(claim_dir.glob("*.pdf")))

    docs = result["extracted_documents"]
    assert len(docs) == 3
    assert all(doc["extraction_error"] is None for doc in docs)

    consolidated = result["consolidated_claim"]
    assert consolidated["patient_name"] == "Aarav Mehta"
    assert consolidated["policy_number"] == "POL-2026-88421"
    assert consolidated["hospital_name"] == "Sunrise Multispecialty Hospital"
    assert consolidated["admission_date"] == "2026-06-10"
    assert consolidated["discharge_date"] == "2026-06-14"
    assert consolidated["total_invoice_amount"] == 4250.0
    assert consolidated["claim_amount"] == 4250.0


def test_extract_missing_or_invalid_pdf(tmp_path: Path):
    tool = DocumentExtractionTool()
    missing_pdf = tmp_path / "does_not_exist.pdf"
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_text("not a real pdf", encoding="utf-8")

    result = tool.process_claim_documents([missing_pdf, corrupt_pdf])
    docs = result["extracted_documents"]
    assert len(docs) == 2
    assert docs[0]["extraction_error"] is not None
    assert docs[1]["extraction_error"] is not None

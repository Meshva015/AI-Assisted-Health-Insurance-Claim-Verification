"""Extraction tests on real-world (GritWorks) OCR text, checked against the dataset's ground truth.

The fixtures in tests/fixtures are the raw Tesseract output for the dataset PDFs, so these tests run
without Tesseract. One integration test runs the full PDF -> OCR -> fields path when Tesseract exists.
"""

import json
from pathlib import Path

import pytest

from src.config import DATASETS_DIR
from src.helpers.field_extractor import FieldExtractor
from src.tools.extraction_tool import DocumentExtractionTool
from src.utilities.pdf_reader import find_tesseract
from src.utilities.text_cleaner import TextCleaner

FIXTURES = Path(__file__).parent / "fixtures"
TRUTH = DATASETS_DIR / "claims" / "ground_truth"


def extract(stem: str) -> dict:
    text = TextCleaner.clean_text((FIXTURES / f"{stem}.ocr.txt").read_text(encoding="utf-8"))
    return FieldExtractor.extract_fields(text, file_name=f"{stem}.pdf")


def test_cms1500_form():
    f = extract("cms1500_claim_clean")
    assert f["document_type"] == "claim_form"
    assert f["patient_name"] == "Avery Morgan"
    assert f["member_id"] == "CHP0842719" and f["policy_number"] == "CHP0842719"
    assert f["group_number"] == "GRP-04217"
    assert f["diagnosis_code"] == "R53.83"
    assert f["claim_amount"] == 600.0 and f["amount_paid"] == 30.0
    assert f["service_date"] == "2026-04-15"
    assert f["admission_date"] == f["discharge_date"] == "2026-04-15"  # single-day outpatient service
    assert [l["code"] for l in f["service_lines"]] == ["99213", "85025", "80053"]
    assert [l["charge"] for l in f["service_lines"]] == [250.0, 100.0, 250.0]  # OCR "100/00" tolerated


def test_itemized_invoice():
    f = extract("itemized_invoice_clean")
    assert f["document_type"] == "hospital_invoice"
    assert f["patient_name"] == "Avery Morgan"
    assert f["hospital_name"] == "Alder Creek Medical Group"
    assert f["invoice_number"] == "MI-260416-04217" and f["claim_id"] == "CLM-260415-04217"
    assert f["invoice_date"] == "2026-04-16" and f["service_date"] == "2026-04-15"
    assert f["total_invoice_amount"] == 600.0 and f["amount_paid"] == 30.0 and f["balance_due"] == 570.0
    assert f["insurer_name"] == "Cedar Health Plan" and f["plan_name"] == "Cedar Choice PPO"
    assert "99213 Established patient office visit" in f["treatment_details"]


def test_coffee_stained_invoice_tolerates_ocr_noise():
    f = extract("itemized_invoice__coffee_stain")
    assert f["patient_name"] == "Avery Morgan"
    assert f["diagnosis"] == "R53.83 - Other fatigue"
    assert f["total_invoice_amount"] == 600.0


def test_explanation_of_benefits():
    f = extract("explanation_of_benefits_clean")
    assert f["document_type"] == "explanation_of_benefits"
    assert f["patient_name"] == "Avery Morgan"
    assert f["claim_amount"] == 600.0 and f["plan_paid"] == 326.0 and f["patient_responsibility"] == 74.0
    assert f["processed_date"] == "2026-04-22"
    assert f["policy_start_date"] == "2026-01-01" and f["policy_end_date"] == "2026-12-31"
    assert len(f["service_lines"]) == 3 and f["service_lines"][0]["plan_paid"] == 150.0


def test_patient_statement():
    f = extract("patient_statement_clean")
    assert f["document_type"] == "patient_statement"
    assert f["patient_name"] == "Avery Morgan" and f["patient_account"] == "PT-04217"
    assert f["balance_due"] == 44.0 and f["claim_amount"] == 600.0
    assert f["statement_date"] == "2026-04-24" and f["due_date"] == "2026-05-15"


def test_premium_statement():
    f = extract("premium_statement_clean")
    assert f["document_type"] == "premium_statement"
    assert f["patient_name"] == "Avery Morgan" and f["member_id"] == "CHP0842719"
    assert f["policy_account"] == "POL-04217"
    assert f["premium_amount"] == 460.0
    assert f["policy_start_date"] == "2026-01-01" and f["policy_end_date"] == "2026-12-31"


def test_ground_truth_agreement_on_shared_fields():
    truth = json.loads((TRUTH / "case_ground_truth.json").read_text(encoding="utf-8"))
    f = extract("itemized_invoice_clean")
    assert f["member_id"] == truth["member"]["member_id"]
    assert f["group_number"] == truth["member"]["group"]
    assert f["total_invoice_amount"] == float(truth["totals"]["billed"])


def test_unreadable_garbage_yields_no_invented_values():
    f = FieldExtractor.extract_fields("~~ ee -- \n a = ;; ..\n", file_name="cms1500_claim__blur.pdf")
    assert f["patient_name"] is None and f["member_id"] is None
    assert f["claim_amount"] is None and f["service_lines"] == []


def test_consolidation_votes_out_a_single_ocr_slip():
    docs = [
        {"claim_id": "CLM-260415-04217", "patient_name": "Avery Morgan", "ocr_used": True, "ocr_quality": 0.9},
        {"claim_id": "CUW-260415-04219", "patient_name": "Avery Morgan", "ocr_used": True, "ocr_quality": 0.3},
        {"claim_id": "CLM-260415-04217", "patient_name": "Avery Morgan", "ocr_used": True, "ocr_quality": 0.8},
    ]
    merged = DocumentExtractionTool()._consolidate(docs)
    assert merged["claim_id"] == "CLM-260415-04217"


@pytest.mark.skipif(find_tesseract() is None, reason="Tesseract OCR not installed")
def test_pdf_to_fields_with_ocr():
    pdf = DATASETS_DIR / "claims" / "PDF" / "itemized_invoice_clean.pdf"
    doc = DocumentExtractionTool().process_document(pdf)
    assert doc.extraction_error is None and doc.ocr_used
    assert doc.patient_name == "Avery Morgan"
    assert doc.total_invoice_amount == 600.0


def test_cms_boilerplate_is_not_part_of_hospital_name():
    f = extract("cms1500_claim_clean")
    assert f["hospital_name"] == "Alder Creek Medical Group"


def test_invoice_number_is_not_mistaken_for_claim_id():
    f = extract("premium_statement_clean")
    assert f["claim_id"] is None and f["invoice_number"] == "INV-260315-04217"


def test_diagnosis_tail_noise_is_trimmed():
    f = FieldExtractor.extract_fields("Diagnosis: R53.83 - Other fatigue -_ A...\nTOTAL CHARGES $600.00", "inv.pdf")
    assert f["diagnosis"] == "R53.83 - Other fatigue"


NOISY_BILL = """Christian Medical College (CMC)

PATIENT ACCOUNT STATEMENT

Statement Date: 05/22/2026 Primary Insurance: HDFC ERGO General Insurance
Guarantor No: MRN-1039485 Group No: GRP-2960

Patient Name: Amit Singh Primary Diagnosis: Hypertension

Date of Birth: 1978-11-03 ICD-10 Code: I10

Date CPT Description Charges
05/22/2026 0260 IV Therapy $243.00
05/22/2026 99283 Emergency Room Level 3 $801.00
Total Billed Charges: $1044.00
Insurance Adjustments: -$900.00
PATIENT AMOUNT DUE: $144.00
"""

NOISY_SUMMARY = """Lilavati Hospital

DISCHARGE INSTRUCTIONS & CLINICAL SUMMARY

Patient: MRN: DOB:

Vikram Reddy MRN-3920184 1982-09-30

2. ADMISSION DIAGNOSIS

Osteoarthritis of Knee (ICD-10: M17.9)

3. HOSPITAL COURSE

Admitted for severe knee exacerbation. Received an injection.
Discharged with outpatient PT referrals.

4. PERTINENT LABS
"""


def test_hospital_bill_layout():
    f = FieldExtractor.extract_fields(NOISY_BILL, "med_doc_bill_1.jpg")
    assert f["document_type"] == "hospital_invoice"
    assert f["hospital_name"] == "Christian Medical College (CMC)"
    assert f["patient_name"] == "Amit Singh" and f["policy_number"] == "MRN-1039485"
    assert f["insurer_name"] == "HDFC ERGO General Insurance"
    assert f["diagnosis"] == "Hypertension" and f["diagnosis_code"] == "I10"
    assert f["total_invoice_amount"] == 1044.0
    assert f["service_date"] == "2026-05-22"
    assert f["treatment_details"] == "0260 IV Therapy; 99283 Emergency Room Level 3"


def test_discharge_summary_layout():
    f = FieldExtractor.extract_fields(NOISY_SUMMARY, "med_doc_discharge_summary_1.jpg")
    assert f["document_type"] == "discharge_summary"
    assert f["hospital_name"] == "Lilavati Hospital" and f["patient_name"] == "Vikram Reddy"
    assert f["diagnosis"] == "Osteoarthritis of Knee" and f["diagnosis_code"] == "M17.9"
    assert f["treatment_details"].startswith("Admitted for severe knee exacerbation.")

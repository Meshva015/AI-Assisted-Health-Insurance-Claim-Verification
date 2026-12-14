"""Generate synthetic health insurance policy and claim PDF documents for testing."""

from pathlib import Path
from typing import List

import pymupdf

from src.config import DATASETS_DIR


def create_pdf(output_path: Path, pages_content: List[str]) -> None:
    """Create a multi-page or single-page text PDF using PyMuPDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for page_text in pages_content:
        page = doc.new_page(width=595, height=842)  # A4
        rect = pymupdf.Rect(50, 50, 545, 792)
        page.insert_textbox(rect, page_text, fontsize=10.5, fontname="helv", align=0)
    doc.save(str(output_path))
    doc.close()


def generate_policy_pdf(policy_path: Path) -> None:
    """Generate a realistic multi-page synthetic health insurance policy PDF."""
    page_1 = """HEALTHCARE SHIELD COMPREHENSIVE INSURANCE POLICY
Policy Document ID: POL-DOC-2026-V1

Section 1: Policy Coverage Period and Eligibility
Coverage applies only to inpatient hospitalizations and medically necessary procedures whose admission and discharge dates fall strictly within the active Policy Start Date and Policy End Date stated on the insured member's schedule. Claims for dates outside the active policy period are ineligible unless an approved extension endorsement is attached.

Section 2: Covered Inpatient Benefits
2.1 Acute Appendicitis and Emergency Surgery: Inpatient surgical intervention, including laparoscopic appendectomy, anesthesia, operating room charges, and up to 5 days of standard ward hospitalization, is covered up to 100% of reasonable and customary charges after deductible.
2.2 Diagnostic Imaging and Laboratory Tests: Pre-operative blood panels, abdominal ultrasound, and CT scans ordered during covered inpatient admission are included under inpatient benefits.
2.3 Cardiac and Respiratory Care: Emergency stabilization and ICU monitoring for acute cardiac events are covered up to the annual sum insured, subject to clinical documentation.
"""

    page_2 = """Section 3: Exclusions and Limitations
3.1 Cosmetic and Elective Procedures: Purely cosmetic procedures, weight-loss surgeries without documented medical necessity, and routine wellness supplements are excluded from coverage.
3.2 Pre-Existing Conditions Waiting Period: Treatment directly arising from undisclosed pre-existing conditions is subject to a 24-month waiting period from the initial policy inception date.
3.3 Experimental Treatments: Unapproved investigational drugs or experimental therapies not recognized by national medical guidelines are excluded.

Section 4: Mandatory Claim Submission Requirements
4.1 Required Documents: Every inpatient reimbursement claim must include all three mandatory documents: (a) a signed Health Insurance Claim Form, (b) an itemized Hospital Invoice showing total charges, and (c) a clinical Discharge Summary signed by the attending physician.
4.2 Consistency and Verification: The Patient Name, Policy Number, and Hospital Name must match across all submitted documents. The submitted Claim Amount must correspond to the Total Invoice Amount unless itemized non-payable deductions are explicitly documented.
4.3 Filing Timeline: Claims must be submitted within 30 days of the discharge date. Incomplete submissions will be placed on hold for human reviewer follow-up.
"""
    create_pdf(policy_path, [page_1, page_2])


def generate_valid_claim(claim_dir: Path) -> None:
    """Generate a complete, consistent claim package (3 mandatory PDFs)."""
    claim_form = """HEALTH INSURANCE CLAIM FORM (CMS-1500 EQUIVALENT)
Document Type: Claim Form
Patient Name: Aarav Mehta
Policy Number: POL-2026-88421
Policy Start Date: 2026-01-01
Policy End Date: 2026-12-31
Hospital Name: Sunrise Multispecialty Hospital
Admission Date: 2026-06-10
Discharge Date: 2026-06-14
Diagnosis: Acute Appendicitis
Treatment Details: Laparoscopic appendectomy and post-operative inpatient care
Total Invoice Amount: $4,250.00
Claim Amount: $4,250.00
Claimant Signature: Aarav Mehta (Signed 2026-06-18)
"""

    hospital_invoice = """ITEMIZED HOSPITAL INVOICE
Document Type: Hospital Bill / Invoice
Patient Name: Aarav Mehta
Policy Number: POL-2026-88421
Hospital Name: Sunrise Multispecialty Hospital
Admission Date: 2026-06-10
Discharge Date: 2026-06-14
Itemized Charges:
- Operating Room & Anesthesia: $2,100.00
- Inpatient Room & Nursing (4 nights): $1,400.00
- Diagnostic Ultrasound & Lab Panel: $450.00
- Post-Op Medications & Consumables: $300.00
Total Invoice Amount: $4,250.00
"""

    discharge_summary = """CLINICAL DISCHARGE SUMMARY
Document Type: Discharge Summary
Patient Name: Aarav Mehta
Policy Number: POL-2026-88421
Hospital Name: Sunrise Multispecialty Hospital
Admission Date: 2026-06-10
Discharge Date: 2026-06-14
Primary Diagnosis: Acute Appendicitis
Treatment Given: Emergency laparoscopic appendectomy performed without complications. Patient recovered steadily and was discharged in stable condition with oral antibiotics.
Attending Physician: Dr. Priya Nair, MD
"""

    create_pdf(claim_dir / "claim_form.pdf", [claim_form])
    create_pdf(claim_dir / "hospital_invoice.pdf", [hospital_invoice])
    create_pdf(claim_dir / "discharge_summary.pdf", [discharge_summary])


def generate_inconsistent_claim(claim_dir: Path) -> None:
    """Generate an inconsistent claim package (missing discharge summary, name/amount mismatch, out-of-policy date)."""
    claim_form = """HEALTH INSURANCE CLAIM FORM
Document Type: Claim Form
Patient Name: Rohan Sharma
Policy Number: POL-2026-55109
Policy Start Date: 2026-01-01
Policy End Date: 2026-06-30
Hospital Name: Metro Care Medical Center
Admission Date: 2026-07-05
Discharge Date: 2026-07-09
Diagnosis: Elective Cosmetic Rhinoplasty
Treatment Details: Cosmetic nasal reconstruction
Claim Amount: $6,500.00
"""

    hospital_invoice = """HOSPITAL BILLING STATEMENT
Document Type: Hospital Invoice
Patient Name: Rohan S. Verma
Policy Number: POL-2026-55109
Hospital Name: Metro Care Medical Center
Admission Date: 2026-07-05
Discharge Date: 2026-07-09
Total Invoice Amount: $5,200.00
"""

    create_pdf(claim_dir / "claim_form.pdf", [claim_form])
    create_pdf(claim_dir / "hospital_invoice.pdf", [hospital_invoice])


def main() -> None:
    """Generate all sample PDFs under datasets/."""
    generate_policy_pdf(DATASETS_DIR / "policy" / "health_insurance_policy.pdf")
    generate_policy_pdf(DATASETS_DIR / "policy" / "policy.pdf")
    generate_valid_claim(DATASETS_DIR / "claim_valid")
    generate_inconsistent_claim(DATASETS_DIR / "claim_inconsistent")
    print(f"Sample PDFs generated successfully under {DATASETS_DIR}")


if __name__ == "__main__":
    main()

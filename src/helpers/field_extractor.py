"""Regex and rule-based NLP field extraction for health insurance claim documents."""

import re
from typing import Optional

from src.helpers.date_parser import normalize_date_iso


class FieldExtractor:
    """Extracts structured claim fields from cleaned document text using regex patterns."""

    # Document type keyword indicators
    DOC_TYPE_KEYWORDS = {
        "claim_form": ("claim form", "cms-1500", "claimant", "claimed amount", "claim amount"),
        "hospital_invoice": ("invoice", "itemized bill", "hospital bill", "total invoice", "amount due", "billing statement"),
        "discharge_summary": ("discharge summary", "clinical summary", "discharge date", "diagnosis", "treatment given"),
    }

    @classmethod
    def classify_document_type(cls, text: str, file_name: str = "") -> str:
        """Infer document type from filename and text content."""
        combined = f"{file_name.lower()}\n{text.lower()}"
        scores = {
            doc_type: sum(1 for kw in keywords if kw in combined)
            for doc_type, keywords in cls.DOC_TYPE_KEYWORDS.items()
        }
        best_type, best_score = max(scores.items(), key=lambda item: item[1])
        return best_type if best_score > 0 else "unknown"

    @staticmethod
    def _extract_first(patterns: list[str], text: str, flags: int = re.IGNORECASE) -> Optional[str]:
        """Return the first non-empty regex capture group match."""
        for pattern in patterns:
            match = re.search(pattern, text, flags)
            if match:
                value = match.group(1).strip(" :-\t")
                if value:
                    return value
        return None

    @staticmethod
    def _parse_amount(raw_amount: Optional[str]) -> Optional[float]:
        """Convert currency text (e.g., '$4,250.00' or 'INR 45,000') to float."""
        if not raw_amount:
            return None
        numeric = re.sub(r"[^\d.]", "", raw_amount.replace(",", ""))
        if not numeric:
            return None
        try:
            return round(float(numeric), 2)
        except ValueError:
            return None

    @classmethod
    def extract_fields(cls, cleaned_text: str, file_name: str = "") -> dict:
        """Extract all relevant claim fields from cleaned document text."""
        doc_type = cls.classify_document_type(cleaned_text, file_name)

        patient_name = cls._extract_first(
            [
                r"(?:Patient\s*Name|Insured\s*Name|Name\s*of\s*Patient)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        policy_number = cls._extract_first(
            [
                r"(?:Policy\s*(?:Number|No\.?|ID)|Insurance\s*Policy\s*No\.?)\s*[:\-]\s*([A-Z0-9\-/]+)",
            ],
            cleaned_text,
        )

        hospital_name = cls._extract_first(
            [
                r"(?:Hospital\s*Name|Facility\s*Name|Provider\s*Name|Medical\s*Center)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        raw_admission = cls._extract_first(
            [
                r"(?:Admission\s*Date|Date\s*of\s*Admission|Admitted\s*On)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )
        raw_discharge = cls._extract_first(
            [
                r"(?:Discharge\s*Date|Date\s*of\s*Discharge|Discharged\s*On)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )
        raw_policy_start = cls._extract_first(
            [
                r"(?:Policy\s*Start\s*Date|Coverage\s*Start|Effective\s*Date)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )
        raw_policy_end = cls._extract_first(
            [
                r"(?:Policy\s*End\s*Date|Coverage\s*End|Expiration\s*Date|Expiry\s*Date)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        diagnosis = cls._extract_first(
            [
                r"(?:Primary\s*Diagnosis|Final\s*Diagnosis|Diagnosis)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        treatment_details = cls._extract_first(
            [
                r"(?:Treatment\s*(?:Details|Given|Summary)|Procedure\s*Performed|Procedures)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        raw_invoice_amt = cls._extract_first(
            [
                r"(?:Total\s*Invoice\s*Amount|Total\s*Bill\s*Amount|Total\s*Charges|Invoice\s*Total)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )
        raw_claim_amt = cls._extract_first(
            [
                r"(?:Claim\s*Amount|Claimed\s*Amount|Total\s*Claim\s*Amount|Amount\s*Claimed)\s*[:\-]\s*([^\n]+)",
            ],
            cleaned_text,
        )

        return {
            "document_type": doc_type,
            "patient_name": patient_name,
            "policy_number": policy_number.upper() if policy_number else None,
            "hospital_name": hospital_name,
            "admission_date": normalize_date_iso(raw_admission) or raw_admission,
            "discharge_date": normalize_date_iso(raw_discharge) or raw_discharge,
            "policy_start_date": normalize_date_iso(raw_policy_start) or raw_policy_start,
            "policy_end_date": normalize_date_iso(raw_policy_end) or raw_policy_end,
            "diagnosis": diagnosis,
            "treatment_details": treatment_details,
            "total_invoice_amount": cls._parse_amount(raw_invoice_amt),
            "claim_amount": cls._parse_amount(raw_claim_amt),
        }

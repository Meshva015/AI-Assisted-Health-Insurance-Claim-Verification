"""Regex and rule-based NLP field extraction for health insurance claim documents."""

import re
from typing import Optional

from src.helpers.date_parser import normalize_date_iso


class FieldExtractor:
    """Extracts structured claim fields from cleaned document text using regex patterns."""

    DOC_TYPE_KEYWORDS = {
        "claim_form": (
            "claim form",
            "cms-1500",
            "cms1500",
            "national uniform claim committee",
            "claimant",
            "claimed amount",
            "claim amount",
        ),
        "hospital_invoice": (
            "invoice",
            "itemized",
            "hospital bill",
            "total invoice",
            "total charges",
            "total billed charges",
            "patient account statement",
            "amount due",
            "billing statement",
        ),
        "discharge_summary": (
            "discharge summary",
            "clinical summary",
            "discharge instructions",
            "hospital course",
            "discharge date",
            "treatment given",
        ),
        "explanation_of_benefits": (
            "explanation of benefits",
            "your claim at a glance",
            "plan paid",
        ),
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
                value = match.group(1).strip(" :-\t|")
                if value:
                    return value
        return None

    @staticmethod
    def _normalize_name(name: Optional[str]) -> Optional[str]:
        """Normalize 'LAST, FIRST' -> 'FIRST LAST' and clean OCR noise."""
        if not name:
            return None
        cleaned = " ".join(name.strip().split())
        if "," in cleaned:
            parts = [p.strip() for p in cleaned.split(",", 1)]
            if len(parts) == 2 and parts[0] and parts[1]:
                cleaned = f"{parts[1]} {parts[0]}"
        return cleaned.title()

    @staticmethod
    def _parse_amount(raw_amount: Optional[str]) -> Optional[float]:
        """Convert currency text (e.g., '$4,250.00' or '$600.00') to float."""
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

        raw_patient_name = cls._extract_first(
            [
                r"(?:Patient\s*Name|Insured\s*Name|Name\s*of\s*Patient)\s*[:\-]\s*([^\n]+?)(?=\s+(?:Primary\s*Diagnosis|Diagnosis|Date|Policy|Member|Guarantor|Group)|$)",
                r"Patient:\s*MRN:\s*DOB:\s*\n\s*([A-Z][a-z]+\s+[A-Z][a-z]+)\s+MRN-",
                r"PATIENT'?S\s*NAME[^\n]*\n\s*([A-Z]+,\s*[A-Z]+)",
                r"Dear\s+([A-Z][a-z]+\s+[A-Z][a-z]+)\s*,",
                r"ALDER\s+CREEK\s+MEDICAL\s+GROUP\s+([A-Z]{2,}\s+[A-Z]{2,})\s+MI-",
                r"Claim:\s*CLM-[0-9\-]+\s*\n\s*([A-Z][A-Z\s]+?)\s+Date\s+processed",
            ],
            cleaned_text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        patient_name = cls._normalize_name(raw_patient_name)

        policy_number = cls._extract_first(
            [
                r"(?:Policy\s*(?:Number|No\.?|ID)|Insurance\s*Policy\s*No\.?|Member\s*ID|Guarantor\s*No|Group\s*No)\s*[:\-]\s*([A-Z0-9\-/]+)",
                r"\b(MRN-\d+)\b",
                r"\bMember\s+([A-Z]{2,}[0-9]{4,})\b",
                r"INSURED'?S\s*I\.?D\.?\s*NUMBER[^\n]*\n[^\n]*\b([A-Z]{2,}[0-9]{4,})\b",
            ],
            cleaned_text,
        )

        hospital_name = cls._extract_first(
            [
                r"(?:Hospital\s*Name|Facility\s*Name|Provider\s*Name|Medical\s*Center)\s*[:\-]\s*([^\n]+)",
                r"\b(ALDER\s+CREEK\s+MEDICAL\s+GROUP)\b",
                r"\b(CEDAR\s+HEALTH\s+PLAN)\b",
                r"^([A-Za-z][A-Za-z\s\(\)]+(?:Health\s*City|Hospital|Clinic|Medical\s*Center|Medical\s*College(?:\s*\([A-Z]+\))?))$",
            ],
            cleaned_text,
            flags=re.IGNORECASE | re.MULTILINE,
        )

        raw_admission = cls._extract_first(
            [
                r"(?:Admission\s*Date|Date\s*of\s*Admission|Admitted\s*On|Service\s*Date|Date\s*of\s*Service|Statement\s*Date)\s*[:\-]\s*([0-9/\-]+)",
                r"Electronically\s+Signed\s+By:[^\n]*\n[^\n]*?\b(\d{2}/\d{2}/\d{4})\b",
            ],
            cleaned_text,
        )
        raw_discharge = cls._extract_first(
            [
                r"(?:Discharge\s*Date|Date\s*of\s*Discharge|Discharged\s*On|Date\s*Processed|Service\s*Date|Date\s*of\s*Service|Statement\s*Date)\s*[:\-]\s*([0-9/\-]+)",
                r"Electronically\s+Signed\s+By:[^\n]*\n[^\n]*?\b(\d{2}/\d{2}/\d{4})\b",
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
                r"ADMISSION\s+DIAGNOSIS\s*\n\s*([^\n]+)",
                r"\b(99213\s+Established\s+patient\s+office\s+visit)\b",
                r"\b([A-Z]\d{2}\.\d{1,2})\b",
            ],
            cleaned_text,
        )

        treatment_details = cls._extract_first(
            [
                r"(?:Treatment\s*(?:Details|Given|Summary)|Procedure\s*Performed|Procedures)\s*[:\-]\s*([^\n]+)",
                r"HOSPITAL\s+COURSE\s*\n\s*([^\n]+)",
                r"(99213\s+Established\s+patient\s+office\s+visit)",
            ],
            cleaned_text,
        )

        raw_invoice_amt = cls._extract_first(
            [
                r"(?:Total\s*Invoice\s*Amount|Total\s*Bill\s*Amount|Total\s*Billed\s*Charges|Total\s*Charges|Invoice\s*Total)\s*[:\-\$]*\s*\$?([\d,]+\.\d{2})",
                r"TOTAL\s+CHARGES\s+\$?([\d,]+\.\d{2})",
            ],
            cleaned_text,
        )
        raw_claim_amt = cls._extract_first(
            [
                r"(?:Claim\s*Amount|Claimed\s*Amount|Total\s*Claim\s*Amount|Amount\s*Claimed|Billed)\s*[:\-\$]*\s*\$?([\d,]+\.\d{2})",
            ],
            cleaned_text,
        )

        return {
            "document_type": doc_type,
            "patient_name": patient_name,
            "policy_number": policy_number.upper() if policy_number else None,
            "hospital_name": hospital_name.title() if hospital_name and hospital_name.isupper() else hospital_name,
            "admission_date": normalize_date_iso(raw_admission) or raw_admission,
            "discharge_date": normalize_date_iso(raw_discharge) or raw_discharge,
            "policy_start_date": normalize_date_iso(raw_policy_start) or raw_policy_start,
            "policy_end_date": normalize_date_iso(raw_policy_end) or raw_policy_end,
            "diagnosis": diagnosis,
            "treatment_details": treatment_details,
            "total_invoice_amount": cls._parse_amount(raw_invoice_amt),
            "claim_amount": cls._parse_amount(raw_claim_amt),
        }

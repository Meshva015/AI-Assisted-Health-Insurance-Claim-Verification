"""Structured dataclasses and dictionary converters for the claim verification pipeline."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExtractedDocument:
    """Represents text and structured fields extracted from a single PDF document."""

    file_name: str
    file_path: str
    document_type: str
    page_count: int
    raw_text_length: int
    cleaned_text: str
    patient_name: Optional[str] = None
    policy_number: Optional[str] = None
    hospital_name: Optional[str] = None
    admission_date: Optional[str] = None
    discharge_date: Optional[str] = None
    policy_start_date: Optional[str] = None
    policy_end_date: Optional[str] = None
    diagnosis: Optional[str] = None
    treatment_details: Optional[str] = None
    total_invoice_amount: Optional[float] = None
    claim_amount: Optional[float] = None
    # Identifiers
    member_id: Optional[str] = None
    group_number: Optional[str] = None
    claim_id: Optional[str] = None
    invoice_number: Optional[str] = None
    patient_account: Optional[str] = None
    policy_account: Optional[str] = None
    insurer_name: Optional[str] = None
    plan_name: Optional[str] = None
    # Additional dates
    service_date: Optional[str] = None
    invoice_date: Optional[str] = None
    processed_date: Optional[str] = None
    statement_date: Optional[str] = None
    due_date: Optional[str] = None
    # Additional clinical / financial details
    diagnosis_code: Optional[str] = None
    amount_paid: Optional[float] = None
    plan_paid: Optional[float] = None
    patient_responsibility: Optional[float] = None
    balance_due: Optional[float] = None
    premium_amount: Optional[float] = None
    service_lines: List[Dict[str, Any]] = field(default_factory=list)
    # OCR metadata (None when the PDF had a usable text layer)
    ocr_used: bool = False
    ocr_quality: Optional[float] = None
    extraction_warnings: List[str] = field(default_factory=list)
    extraction_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the extracted document to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class ValidationIssue:
    """Represents a single validation finding (missing info, inconsistency, or rule failure)."""

    rule_id: str
    severity: str  # "error" | "warning"
    category: str  # "missing_document" | "missing_field" | "inconsistency" | "date_validation" | "amount_mismatch"
    field_or_document: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert validation issue to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class PolicyClauseMatch:
    """Represents a retrieved policy clause from the TF-IDF RAG pipeline."""

    clause_id: str
    section_title: str
    page_number: int
    similarity_score: float
    text: str
    source_reference: str
    query_used: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert policy clause match to a JSON-serializable dictionary."""
        return asdict(self)

"""Configuration constants for the claim verification system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Mandatory document types expected for a complete health insurance claim
MANDATORY_DOCUMENT_TYPES = (
    "claim_form",
    "hospital_invoice",
    "discharge_summary",
)

# Required fields that should be present across the claim package
REQUIRED_CLAIM_FIELDS = (
    "patient_name",
    "policy_number",
    "hospital_name",
    "admission_date",
    "discharge_date",
    "diagnosis",
    "total_invoice_amount",
    "claim_amount",
)

# RAG chunking & retrieval defaults
DEFAULT_CHUNK_SIZE = 450
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K_CLAUSES = 4

# Numeric tolerance for invoice vs claim amount comparison (currency units)
AMOUNT_MATCH_TOLERANCE = 0.01

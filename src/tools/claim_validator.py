"""Claim validation rules engine (Node C)."""

from typing import Any, Dict, List

from src.config import (
    AMOUNT_MATCH_TOLERANCE,
    MANDATORY_DOCUMENT_TYPES,
    REQUIRED_CLAIM_FIELDS,
)
from src.helpers.date_parser import parse_date
from src.models.schemas import ValidationIssue


class ClaimValidator:
    """Validates extracted claim documents for completeness, consistency, and rule compliance."""

    CROSS_DOC_FIELDS = (
        ("patient_name", "VAL-003", "Patient name mismatch across submitted documents"),
        ("policy_number", "VAL-004", "Policy number mismatch across submitted documents"),
        ("hospital_name", "VAL-005", "Hospital name mismatch across submitted documents"),
    )

    @staticmethod
    def _normalize_text_value(value: Any) -> str:
        """Normalize string values for case-insensitive, whitespace-insensitive comparison."""
        return " ".join(str(value).strip().lower().split())

    def validate(
        self,
        extracted_documents: List[Dict[str, Any]],
        consolidated_claim: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run all validation rules and return structured, dataset-aware findings."""
        issues: List[ValidationIssue] = []
        valid_docs = [doc for doc in extracted_documents if not doc.get("extraction_error")]
        is_single_doc_input = len(valid_docs) == 1

        # 0. Check for unreadable/invalid files
        for doc in extracted_documents:
            if doc.get("extraction_error"):
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-000",
                        severity="high",
                        category="unreadable_document",
                        field_or_document=str(doc.get("file_name", "unknown")),
                        message=f"Document could not be read: {doc['extraction_error']}",
                        details={"file_path": doc.get("file_path")},
                    )
                )

        # 1. Mandatory document availability
        present_doc_types = {doc.get("document_type") for doc in valid_docs}
        missing_documents = [
            doc_type for doc_type in MANDATORY_DOCUMENT_TYPES if doc_type not in present_doc_types
        ]
        for doc_type in missing_documents:
            doc_severity = "low" if is_single_doc_input else "medium"
            issues.append(
                ValidationIssue(
                    rule_id="VAL-001",
                    severity=doc_severity,
                    category="missing_document",
                    field_or_document=doc_type,
                    message=(
                        f"Companion document '{doc_type}' was not included in this single-document check."
                        if is_single_doc_input
                        else f"Mandatory document '{doc_type}' is missing from the claim submission."
                    ),
                )
            )

        # 2. Required fields presence
        missing_fields = [
            field
            for field in REQUIRED_CLAIM_FIELDS
            if consolidated_claim.get(field) is None or str(consolidated_claim.get(field)).strip() == ""
        ]
        for field in missing_fields:
            field_severity = "low" if (is_single_doc_input and field == "claim_amount") else "medium"
            issues.append(
                ValidationIssue(
                    rule_id="VAL-002",
                    severity=field_severity,
                    category="missing_field",
                    field_or_document=field,
                    message=f"Required claim field '{field}' is not present in the provided document(s).",
                )
            )

        # 3. Cross-document consistency (patient_name, policy_number, hospital_name)
        for field_name, rule_id, message in self.CROSS_DOC_FIELDS:
            observed: Dict[str, List[str]] = {}
            for doc in valid_docs:
                val = doc.get(field_name)
                if val is not None and str(val).strip():
                    norm = self._normalize_text_value(val)
                    observed.setdefault(norm, []).append(f"{doc['file_name']}: {val}")
            if len(observed) > 1:
                issues.append(
                    ValidationIssue(
                        rule_id=rule_id,
                        severity="high",
                        category="inconsistency",
                        field_or_document=field_name,
                        message=message,
                        details={"values_by_document": [item for vals in observed.values() for item in vals]},
                    )
                )

        # 4. Date validity & policy period check
        admission_dt = parse_date(consolidated_claim.get("admission_date"))
        discharge_dt = parse_date(consolidated_claim.get("discharge_date"))
        policy_start_dt = parse_date(consolidated_claim.get("policy_start_date"))
        policy_end_dt = parse_date(consolidated_claim.get("policy_end_date"))

        if consolidated_claim.get("admission_date") and admission_dt is None:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-006A",
                    severity="medium",
                    category="date_validation",
                    field_or_document="admission_date",
                    message=f"Unparseable admission date: {consolidated_claim.get('admission_date')}",
                )
            )
        if consolidated_claim.get("discharge_date") and discharge_dt is None:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-006B",
                    severity="medium",
                    category="date_validation",
                    field_or_document="discharge_date",
                    message=f"Unparseable discharge date: {consolidated_claim.get('discharge_date')}",
                )
            )

        if admission_dt and discharge_dt and discharge_dt < admission_dt:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-006",
                    severity="high",
                    category="date_validation",
                    field_or_document="admission_date / discharge_date",
                    message=(
                        f"Discharge date ({discharge_dt.isoformat()}) precedes "
                        f"admission date ({admission_dt.isoformat()})."
                    ),
                )
            )

        if policy_start_dt and policy_end_dt:
            if admission_dt and not (policy_start_dt <= admission_dt <= policy_end_dt):
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-007",
                        severity="high",
                        category="date_validation",
                        field_or_document="admission_date",
                        message=(
                            f"Admission date ({admission_dt.isoformat()}) falls outside policy "
                            f"coverage period ({policy_start_dt.isoformat()} to {policy_end_dt.isoformat()})."
                        ),
                    )
                )
            if discharge_dt and not (policy_start_dt <= discharge_dt <= policy_end_dt):
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-008",
                        severity="high",
                        category="date_validation",
                        field_or_document="discharge_date",
                        message=(
                            f"Discharge date ({discharge_dt.isoformat()}) falls outside policy "
                            f"coverage period ({policy_start_dt.isoformat()} to {policy_end_dt.isoformat()})."
                        ),
                    )
                )

        # 5. Invoice amount vs Claim amount check
        invoice_amt = consolidated_claim.get("total_invoice_amount")
        claim_amt = consolidated_claim.get("claim_amount")
        if invoice_amt is not None and claim_amt is not None:
            diff = abs(float(invoice_amt) - float(claim_amt))
            if diff > AMOUNT_MATCH_TOLERANCE:
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-009",
                        severity="high",
                        category="amount_mismatch",
                        field_or_document="total_invoice_amount / claim_amount",
                        message=(
                            f"Submitted claim amount ({claim_amt:.2f}) does not match "
                            f"total invoice amount ({invoice_amt:.2f}); difference is {diff:.2f}."
                        ),
                        details={
                            "total_invoice_amount": invoice_amt,
                            "claim_amount": claim_amt,
                            "difference": round(diff, 2),
                        },
                    )
                )

        inconsistencies = [
            issue.to_dict()
            for issue in issues
            if issue.category in ("inconsistency", "date_validation", "amount_mismatch", "unreadable_document")
        ]

        return {
            "validation_mode": "single_document_verification" if is_single_doc_input else "multi_document_claim_package",
            "is_consistent": len(issues) == 0,
            "total_issues": len(issues),
            "missing_documents": missing_documents,
            "missing_fields": missing_fields,
            "inconsistencies": inconsistencies,
            "all_issues": [issue.to_dict() for issue in issues],
        }

"""Structured templates and disclaimers for preliminary claim assessments."""

ASSISTIVE_DISCLAIMER = (
    "PRELIMINARY AI-ASSISTED VERIFICATION ONLY: This report is generated to assist "
    "human claim reviewers by highlighting extracted data, potential inconsistencies, "
    "and relevant policy clauses. It does NOT constitute an automated claim approval "
    "or rejection decision."
)

ASSESSMENT_STATUS_CONSISTENT = "CONSISTENT_WITH_DOCUMENTS_AND_POLICY"
ASSESSMENT_STATUS_REVIEW_REQUIRED = "FURTHER_REVIEW_REQUIRED"


def build_assessment_summary(
    status: str,
    missing_docs_count: int,
    missing_fields_count: int,
    inconsistencies_count: int,
    clauses_count: int,
) -> str:
    """Format a clear human-readable preliminary assessment summary."""
    if status == ASSESSMENT_STATUS_CONSISTENT:
        return (
            f"The submitted claim appears consistent with the available documents and "
            f"retrieved policy clauses ({clauses_count} relevant policy clause(s) matched). "
            f"No missing mandatory documents, missing required fields, or data inconsistencies "
            f"were detected. Recommended next step: standard human reviewer sign-off."
        )

    return (
        f"Further human review is required before processing this claim. "
        f"Detected {missing_docs_count} missing mandatory document(s), "
        f"{missing_fields_count} missing required field(s), and "
        f"{inconsistencies_count} data/rule inconsistenc(ies), with {clauses_count} "
        f"relevant policy clause(s) retrieved for reviewer reference."
    )

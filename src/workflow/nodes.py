"""LangGraph workflow nodes (A, B, C, D) and conditional routing logic."""

from datetime import datetime, timezone
from typing import Any, Dict, List

from src.config import DEFAULT_TOP_K_CLAUSES
from src.prompts.assessment_templates import (
    ASSESSMENT_STATUS_CONSISTENT,
    ASSESSMENT_STATUS_REVIEW_REQUIRED,
    ASSISTIVE_DISCLAIMER,
    build_assessment_summary,
)
from src.tools.claim_validator import ClaimValidator
from src.tools.extraction_tool import DocumentExtractionTool
from src.tools.rag_retriever import PolicyRAGRetriever
from src.utilities.pdf_reader import PDFReadError
from src.workflow.state import ClaimVerificationState


def process_documents_node(state: ClaimVerificationState) -> Dict[str, Any]:
    """Node A: Extract text and structured fields from claim PDF documents."""
    trace = list(state.get("workflow_trace", []))
    trace.append("Node A: process_documents")

    extractor = DocumentExtractionTool()
    result = extractor.process_claim_documents(state.get("claim_pdf_paths", []))
    extracted_docs = result["extracted_documents"]
    has_readable = any(not doc.get("extraction_error") for doc in extracted_docs)

    return {
        "extracted_documents": extracted_docs,
        "consolidated_claim": result["consolidated_claim"],
        "has_readable_documents": has_readable,
        "workflow_trace": trace,
    }


def route_after_extraction(state: ClaimVerificationState) -> str:
    """Conditional edge: proceed to policy retrieval if readable docs exist, else jump to assessment."""
    if state.get("has_readable_documents", False):
        return "retrieve_policy_clauses"
    return "generate_assessment"


def retrieve_policy_clauses_node(state: ClaimVerificationState) -> Dict[str, Any]:
    """Node B: Retrieve relevant insurance policy clauses using TF-IDF RAG."""
    trace = list(state.get("workflow_trace", []))
    trace.append("Node B: retrieve_policy_clauses")

    policy_path = state.get("policy_pdf_path", "")
    top_k = int(state.get("top_k_clauses", DEFAULT_TOP_K_CLAUSES))
    consolidated = state.get("consolidated_claim", {})

    queries: List[str] = []
    if consolidated.get("diagnosis"):
        queries.append(f"coverage and exclusions for {consolidated['diagnosis']}")
    if consolidated.get("treatment_details"):
        queries.append(f"treatment procedure coverage {consolidated['treatment_details']}")
    queries.append("claim submission required documents hospitalization waiting period")

    try:
        retriever = PolicyRAGRetriever(policy_path)
        seen_ids = set()
        merged_clauses: List[Dict[str, Any]] = []
        for query in queries:
            for match in retriever.retrieve(query=query, top_k=top_k):
                if match.clause_id not in seen_ids:
                    seen_ids.add(match.clause_id)
                    merged_clauses.append(match.to_dict())

        # Sort by similarity descending and keep top_k overall
        merged_clauses.sort(key=lambda c: c["similarity_score"], reverse=True)
        return {
            "rag_queries": queries,
            "retrieved_clauses": merged_clauses[:top_k],
            "policy_retrieval_error": "",
            "workflow_trace": trace,
        }
    except (PDFReadError, ValueError) as exc:
        return {
            "rag_queries": queries,
            "retrieved_clauses": [],
            "policy_retrieval_error": str(exc),
            "workflow_trace": trace,
        }


def validate_claim_node(state: ClaimVerificationState) -> Dict[str, Any]:
    """Node C: Validate extracted claim data against predefined consistency rules."""
    trace = list(state.get("workflow_trace", []))
    trace.append("Node C: validate_claim")

    validator = ClaimValidator()
    validation_results = validator.validate(
        extracted_documents=state.get("extracted_documents", []),
        consolidated_claim=state.get("consolidated_claim", {}),
    )
    return {
        "validation_results": validation_results,
        "workflow_trace": trace,
    }


def _omit_nulls(obj: Any) -> Any:
    """Recursively remove keys whose value is None so null fields are not shown in JSON output."""
    if isinstance(obj, dict):
        return {k: _omit_nulls(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_omit_nulls(item) for item in obj]
    return obj


def generate_assessment_node(state: ClaimVerificationState) -> Dict[str, Any]:
    """Node D: Compile the final structured JSON preliminary claim assessment."""
    trace = list(state.get("workflow_trace", []))
    trace.append("Node D: generate_assessment")

    consolidated = state.get("consolidated_claim", {})
    extracted_docs = state.get("extracted_documents", [])
    retrieved_clauses = state.get("retrieved_clauses", [])
    policy_error = state.get("policy_retrieval_error", "")

    # If Node C was skipped due to unreadable documents, synthesize validation results
    validation = state.get("validation_results")
    if not validation:
        validator = ClaimValidator()
        validation = validator.validate(
            extracted_documents=extracted_docs,
            consolidated_claim=consolidated,
        )

    is_consistent = bool(validation.get("is_consistent", False)) and not bool(policy_error)
    status = ASSESSMENT_STATUS_CONSISTENT if is_consistent else ASSESSMENT_STATUS_REVIEW_REQUIRED

    missing_docs = validation.get("missing_documents", [])
    missing_fields = validation.get("missing_fields", [])
    inconsistencies = validation.get("inconsistencies", [])

    summary = build_assessment_summary(
        status=status,
        missing_docs_count=len(missing_docs),
        missing_fields_count=len(missing_fields),
        inconsistencies_count=len(inconsistencies),
        clauses_count=len(retrieved_clauses),
    )

    # Keep extracted_information clean in final JSON (omit verbose full cleaned_text)
    compact_docs = [
        {k: v for k, v in doc.items() if k != "cleaned_text"}
        for doc in extracted_docs
    ]

    final_assessment = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": ASSISTIVE_DISCLAIMER,
        "claim_and_patient_details": {
            "patient_name": consolidated.get("patient_name"),
            "policy_number": consolidated.get("policy_number"),
            "member_id": consolidated.get("member_id"),
            "group_number": consolidated.get("group_number"),
            "claim_id": consolidated.get("claim_id"),
            "patient_account": consolidated.get("patient_account"),
            "insurer_name": consolidated.get("insurer_name"),
            "plan_name": consolidated.get("plan_name"),
            "hospital_name": consolidated.get("hospital_name"),
            "admission_date": consolidated.get("admission_date"),
            "discharge_date": consolidated.get("discharge_date"),
            "policy_start_date": consolidated.get("policy_start_date"),
            "policy_end_date": consolidated.get("policy_end_date"),
            "diagnosis": consolidated.get("diagnosis"),
            "treatment_details": consolidated.get("treatment_details"),
            "total_invoice_amount": consolidated.get("total_invoice_amount"),
            "claim_amount": consolidated.get("claim_amount"),
            "plan_paid": consolidated.get("plan_paid"),
            "patient_responsibility": consolidated.get("patient_responsibility"),
            "balance_due": consolidated.get("balance_due"),
        },
        "extracted_information": compact_docs,
        "validation_results": {
            "validation_mode": validation.get("validation_mode", "multi_document_claim_package"),
            "is_consistent": is_consistent,
            "total_issues": validation.get("total_issues", 0),
            "all_issues": validation.get("all_issues", []),
        },
        "missing_documents_or_information": {
            "missing_documents": missing_docs,
            "missing_fields": missing_fields,
        },
        "identified_inconsistencies": inconsistencies,
        "relevant_insurance_policy_clauses": retrieved_clauses,
        "policy_retrieval_error": policy_error or None,
        "preliminary_claim_assessment": {
            "status": status,
            "summary": summary,
            "requires_human_review": True,
            "workflow_trace": trace,
        },
    }

    return {
        "final_assessment": _omit_nulls(final_assessment),
        "workflow_trace": trace,
    }

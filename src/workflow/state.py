"""Shared LangGraph state definition for the claim verification workflow."""

from typing import Any, Dict, List, TypedDict


class ClaimVerificationState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes A, B, C, and D."""

    # Inputs
    claim_pdf_paths: List[str]
    policy_pdf_path: str
    top_k_clauses: int

    # Node A outputs
    extracted_documents: List[Dict[str, Any]]
    consolidated_claim: Dict[str, Any]
    has_readable_documents: bool

    # Node B outputs
    rag_queries: List[str]
    retrieved_clauses: List[Dict[str, Any]]
    policy_retrieval_error: str

    # Node C outputs
    validation_results: Dict[str, Any]

    # Node D output
    final_assessment: Dict[str, Any]
    workflow_trace: List[str]

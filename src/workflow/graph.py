"""LangGraph StateGraph assembly and execution wrapper."""

from pathlib import Path
from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph

from src.config import DEFAULT_TOP_K_CLAUSES
from src.workflow.nodes import (
    generate_assessment_node,
    process_documents_node,
    retrieve_policy_clauses_node,
    route_after_extraction,
    validate_claim_node,
)
from src.workflow.state import ClaimVerificationState


class ClaimVerificationWorkflow:
    """Builds and executes the static LangGraph claim verification pipeline."""

    def __init__(self) -> None:
        self.graph = self._build_graph()

    @staticmethod
    def _build_graph():
        builder = StateGraph(ClaimVerificationState)

        builder.add_node("process_documents", process_documents_node)
        builder.add_node("retrieve_policy_clauses", retrieve_policy_clauses_node)
        builder.add_node("validate_claim", validate_claim_node)
        builder.add_node("generate_assessment", generate_assessment_node)

        builder.add_edge(START, "process_documents")
        builder.add_conditional_edges(
            "process_documents",
            route_after_extraction,
            {
                "retrieve_policy_clauses": "retrieve_policy_clauses",
                "generate_assessment": "generate_assessment",
            },
        )
        builder.add_edge("retrieve_policy_clauses", "validate_claim")
        builder.add_edge("validate_claim", "generate_assessment")
        builder.add_edge("generate_assessment", END)

        return builder.compile()

    def run(
        self,
        claim_pdf_paths: List[str | Path],
        policy_pdf_path: str | Path,
        top_k_clauses: int = DEFAULT_TOP_K_CLAUSES,
    ) -> Dict[str, Any]:
        """Run the end-to-end claim verification workflow and return the final assessment."""
        initial_state: ClaimVerificationState = {
            "claim_pdf_paths": [str(p) for p in claim_pdf_paths],
            "policy_pdf_path": str(policy_pdf_path),
            "top_k_clauses": top_k_clauses,
            "workflow_trace": [],
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["final_assessment"]

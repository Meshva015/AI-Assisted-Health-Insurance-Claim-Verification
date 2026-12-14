"""Fresher-friendly, single-file version of the AI-Assisted Health Insurance Claim Verification System.

This script demonstrates the exact same 4-node LangGraph pipeline in a simple,
easy-to-read structure:
  Node A -> Extract text & fields from claim PDFs (PyMuPDF + Regex)
  Node B -> Retrieve relevant policy clauses (TF-IDF + Cosine Similarity)
  Node C -> Validate claim rules (missing docs, mismatches, dates, amounts)
  Node D -> Generate final preliminary JSON assessment
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import pymupdf
from langgraph.graph import END, START, StateGraph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1. Shared State for LangGraph
# ---------------------------------------------------------------------------
class ClaimState(TypedDict, total=False):
    claim_pdf_paths: List[str]
    policy_pdf_path: str
    extracted_docs: List[Dict[str, Any]]
    consolidated_claim: Dict[str, Any]
    has_readable_docs: bool
    retrieved_clauses: List[Dict[str, Any]]
    validation_issues: List[Dict[str, str]]
    final_report: Dict[str, Any]


# ---------------------------------------------------------------------------
# 2. Helper Functions (PDF Reading, Cleaning, Regex Extraction)
# ---------------------------------------------------------------------------
def read_pdf_text(pdf_path: str) -> str:
    """Open a PDF with PyMuPDF and return cleaned text."""
    doc = pymupdf.open(pdf_path)
    text = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    return re.sub(r"[ \t]+", " ", text).strip()


def find_field(pattern: str, text: str) -> str | None:
    """Return the first regex match group, or None if not found."""
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def parse_money(raw_value: str | None) -> float | None:
    """Convert '$4,250.00' into 4250.0."""
    if not raw_value:
        return None
    digits = re.sub(r"[^\d.]", "", raw_value.replace(",", ""))
    return float(digits) if digits else None


def parse_date(raw_date: str | None):
    """Try common date formats and return a date object."""
    if not raw_date:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw_date.strip(), fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# 3. LangGraph Nodes (A, B, C, D)
# ---------------------------------------------------------------------------
def node_a_extract_documents(state: ClaimState) -> Dict[str, Any]:
    """Node A: Read each claim PDF and extract key fields with regex."""
    extracted_docs = []
    consolidated = {
        "patient_name": None,
        "policy_number": None,
        "hospital_name": None,
        "admission_date": None,
        "discharge_date": None,
        "policy_start_date": None,
        "policy_end_date": None,
        "diagnosis": None,
        "total_invoice_amount": None,
        "claim_amount": None,
    }

    for path_str in state["claim_pdf_paths"]:
        path = Path(path_str)
        try:
            text = read_pdf_text(str(path))
            lower = text.lower()
            if "claim form" in lower or "cms-1500" in lower:
                doc_type = "claim_form"
            elif "invoice" in lower or "bill" in lower:
                doc_type = "hospital_invoice"
            elif "discharge summary" in lower:
                doc_type = "discharge_summary"
            else:
                doc_type = "unknown"

            fields = {
                "file_name": path.name,
                "document_type": doc_type,
                "patient_name": find_field(r"Patient\s*Name\s*[:\-]\s*([^\n]+)", text),
                "policy_number": find_field(r"Policy\s*Number\s*[:\-]\s*([A-Z0-9\-/]+)", text),
                "hospital_name": find_field(r"Hospital\s*Name\s*[:\-]\s*([^\n]+)", text),
                "admission_date": find_field(r"Admission\s*Date\s*[:\-]\s*([^\n]+)", text),
                "discharge_date": find_field(r"Discharge\s*Date\s*[:\-]\s*([^\n]+)", text),
                "policy_start_date": find_field(r"Policy\s*Start\s*Date\s*[:\-]\s*([^\n]+)", text),
                "policy_end_date": find_field(r"Policy\s*End\s*Date\s*[:\-]\s*([^\n]+)", text),
                "diagnosis": find_field(r"(?:Primary\s*)?Diagnosis\s*[:\-]\s*([^\n]+)", text),
                "total_invoice_amount": parse_money(
                    find_field(r"Total\s*Invoice\s*Amount\s*[:\-]\s*([^\n]+)", text)
                ),
                "claim_amount": parse_money(
                    find_field(r"Claim\s*Amount\s*[:\-]\s*([^\n]+)", text)
                ),
                "error": None,
            }
            for key in consolidated:
                if consolidated[key] is None and fields.get(key) is not None:
                    consolidated[key] = fields[key]
            extracted_docs.append(fields)
        except Exception as exc:
            extracted_docs.append({"file_name": path.name, "document_type": "unreadable", "error": str(exc)})

    has_readable = any(d.get("error") is None for d in extracted_docs)
    return {
        "extracted_docs": extracted_docs,
        "consolidated_claim": consolidated,
        "has_readable_docs": has_readable,
    }


def route_after_extraction(state: ClaimState) -> str:
    """Conditional Edge: Skip RAG if no readable claim PDFs were found."""
    return "node_b_rag" if state.get("has_readable_docs") else "node_d_assessment"


def node_b_retrieve_policy(state: ClaimState) -> Dict[str, Any]:
    """Node B: Split policy PDF into chunks and retrieve top clauses using TF-IDF."""
    policy_path = Path(state["policy_pdf_path"])
    doc = pymupdf.open(str(policy_path))
    chunks = []
    for page_num, page in enumerate(doc, start=1):
        for para in page.get_text("text").split("\n\n"):
            cleaned = " ".join(para.split())
            if len(cleaned) > 40:
                chunks.append({"page": page_num, "text": cleaned})
    doc.close()

    diagnosis = state["consolidated_claim"].get("diagnosis") or "hospitalization coverage"
    query = f"{diagnosis} inpatient coverage exclusions mandatory documents"

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    scores = cosine_similarity(vectorizer.transform([query]), matrix).flatten()

    top_indices = scores.argsort()[::-1][:3]
    clauses = [
        {
            "source": f"{policy_path.name} (Page {chunks[i]['page']})",
            "score": round(float(scores[i]), 3),
            "clause_text": chunks[i]["text"],
        }
        for i in top_indices
        if scores[i] > 0.05
    ]
    return {"retrieved_clauses": clauses}


def node_c_validate_claim(state: ClaimState) -> Dict[str, Any]:
    """Node C: Run basic rule-based checks for missing docs, mismatches, dates, and amounts."""
    docs = state.get("extracted_docs", [])
    claim = state.get("consolidated_claim", {})
    issues = []

    # Check mandatory documents
    present_types = {d.get("document_type") for d in docs if d.get("error") is None}
    for required in ("claim_form", "hospital_invoice", "discharge_summary"):
        if required not in present_types:
            issues.append({"field": required, "issue": f"Missing mandatory document: {required}"})

    # Check patient name & policy number consistency across documents
    names = {d["patient_name"].lower() for d in docs if d.get("patient_name")}
    if len(names) > 1:
        issues.append({"field": "patient_name", "issue": f"Patient name mismatch: {sorted(names)}"})

    policies = {d["policy_number"].upper() for d in docs if d.get("policy_number")}
    if len(policies) > 1:
        issues.append({"field": "policy_number", "issue": f"Policy number mismatch: {sorted(policies)}"})

    # Check dates within policy period
    adm = parse_date(claim.get("admission_date"))
    dis = parse_date(claim.get("discharge_date"))
    p_start = parse_date(claim.get("policy_start_date"))
    p_end = parse_date(claim.get("policy_end_date"))
    if adm and dis and dis < adm:
        issues.append({"field": "dates", "issue": "Discharge date is before admission date."})
    if p_start and p_end and adm and not (p_start <= adm <= p_end):
        issues.append({"field": "admission_date", "issue": "Admission date is outside policy period."})

    # Check invoice amount vs claim amount
    inv_amt = claim.get("total_invoice_amount")
    clm_amt = claim.get("claim_amount")
    if inv_amt is not None and clm_amt is not None and abs(inv_amt - clm_amt) > 0.01:
        issues.append({"field": "amount", "issue": f"Invoice ({inv_amt}) != Claim ({clm_amt})"})

    return {"validation_issues": issues}


def node_d_generate_assessment(state: ClaimState) -> Dict[str, Any]:
    """Node D: Build the final preliminary JSON report (assistive only)."""
    issues = state.get("validation_issues", [])
    status = "CONSISTENT_WITH_DOCUMENTS" if len(issues) == 0 else "FURTHER_REVIEW_REQUIRED"

    report = {
        "disclaimer": "Assistive tool only. Does not autonomously approve or reject claims.",
        "preliminary_status": status,
        "claim_details": state.get("consolidated_claim", {}),
        "validation_issues": issues,
        "relevant_policy_clauses": state.get("retrieved_clauses", []),
    }
    return {"final_report": report}


# ---------------------------------------------------------------------------
# 4. Build and Run the LangGraph Workflow
# ---------------------------------------------------------------------------
def build_workflow():
    graph = StateGraph(ClaimState)
    graph.add_node("node_a_extract", node_a_extract_documents)
    graph.add_node("node_b_rag", node_b_retrieve_policy)
    graph.add_node("node_c_validate", node_c_validate_claim)
    graph.add_node("node_d_assessment", node_d_generate_assessment)

    graph.add_edge(START, "node_a_extract")
    graph.add_conditional_edges(
        "node_a_extract",
        route_after_extraction,
        {"node_b_rag": "node_b_rag", "node_d_assessment": "node_d_assessment"},
    )
    graph.add_edge("node_b_rag", "node_c_validate")
    graph.add_edge("node_c_validate", "node_d_assessment")
    graph.add_edge("node_d_assessment", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_workflow()
    claim_files = [str(p) for p in sorted(Path("datasets/claim_valid").glob("*.pdf"))]
    result = app.invoke(
        {
            "claim_pdf_paths": claim_files,
            "policy_pdf_path": "datasets/policy/policy.pdf",
        }
    )
    print(json.dumps(result["final_report"], indent=2))

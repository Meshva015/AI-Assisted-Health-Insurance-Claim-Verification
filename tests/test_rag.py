"""Tests for TF-IDF + cosine similarity RAG retriever."""

from src.config import DATASETS_DIR
from src.tools.rag_retriever import PolicyRAGRetriever


def test_rag_retrieves_relevant_appendicitis_clause():
    policy_path = DATASETS_DIR / "policy" / "health_insurance_policy.pdf"
    retriever = PolicyRAGRetriever(policy_path)
    matches = retriever.retrieve("Acute Appendicitis laparoscopic appendectomy coverage", top_k=3)

    assert len(matches) >= 1
    top_match = matches[0]
    assert top_match.similarity_score > 0.05
    assert "health_insurance_policy.pdf" in top_match.source_reference
    assert "appendicitis" in top_match.text.lower() or "inpatient" in top_match.text.lower()


def test_rag_retrieves_cosmetic_exclusion_clause():
    policy_path = DATASETS_DIR / "policy" / "health_insurance_policy.pdf"
    retriever = PolicyRAGRetriever(policy_path)
    matches = retriever.retrieve("Elective Cosmetic Rhinoplasty exclusion", top_k=3)

    assert len(matches) >= 1
    combined_text = " ".join(m.text.lower() for m in matches)
    assert "cosmetic" in combined_text or "excluded" in combined_text

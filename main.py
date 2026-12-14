"""Command-line interface for the AI-Assisted Health Insurance Claim Verification System."""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import List

warnings.filterwarnings("ignore", message=".*allowed_objects.*")

from src.config import DATASETS_DIR, DEFAULT_TOP_K_CLAUSES
from src.workflow.graph import ClaimVerificationWorkflow


def collect_claim_pdfs(claim_dir: Path | None, claim_files: List[Path] | None) -> List[Path]:
    """Collect claim PDF paths from a directory and/or explicit file arguments."""
    pdfs: List[Path] = []
    if claim_dir is not None:
        if not claim_dir.exists() or not claim_dir.is_dir():
            raise FileNotFoundError(f"Claim directory not found: {claim_dir}")
        pdfs.extend(sorted(claim_dir.glob("*.pdf")))
    if claim_files:
        pdfs.extend(claim_files)
    # Deduplicate while preserving order
    seen = set()
    unique_pdfs: List[Path] = []
    for pdf in pdfs:
        resolved = pdf.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_pdfs.append(pdf)
    return unique_pdfs


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_policy = DATASETS_DIR / "policy" / "synthetic_health_insurance_policy.pdf"
    if not default_policy.exists():
        default_policy = DATASETS_DIR / "policy" / "policy.pdf"

    parser = argparse.ArgumentParser(
        description="AI-Assisted Health Insurance Claim Verification System (LangGraph + TF-IDF RAG)"
    )
    parser.add_argument(
        "--claim-dir",
        type=Path,
        default=None,
        help="Directory containing claim PDF documents (defaults to datasets/claims/PDF clean samples).",
    )
    parser.add_argument(
        "--claim-files",
        type=Path,
        nargs="+",
        help="Explicit list of claim PDF file paths.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=default_policy,
        help="Path to the insurance policy PDF document.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON file path. Prints to stdout if omitted.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K_CLAUSES,
        help=f"Number of policy clauses to retrieve (default: {DEFAULT_TOP_K_CLAUSES}).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if not args.claim_dir and not args.claim_files:
        claims_pdf_dir = DATASETS_DIR / "claims" / "PDF"
        if claims_pdf_dir.exists():
            args.claim_files = [
                claims_pdf_dir / "cms1500_claim_clean.pdf",
                claims_pdf_dir / "itemized_invoice_clean.pdf",
                claims_pdf_dir / "explanation_of_benefits_clean.pdf",
            ]
        else:
            args.claim_dir = DATASETS_DIR / "claim_valid"

    try:
        claim_pdfs = collect_claim_pdfs(args.claim_dir, args.claim_files)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not claim_pdfs:
        print("Error: No PDF files found in the specified claim input.", file=sys.stderr)
        return 1

    workflow = ClaimVerificationWorkflow()
    assessment = workflow.run(
        claim_pdf_paths=claim_pdfs,
        policy_pdf_path=args.policy,
        top_k_clauses=args.top_k,
    )

    formatted_json = json.dumps(assessment, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted_json, encoding="utf-8")
        print(f"Assessment saved to: {args.output}")
        print(f"Preliminary Status: {assessment['preliminary_claim_assessment']['status']}")
    else:
        print(formatted_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

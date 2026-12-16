"""Score the extraction pipeline against the GritWorks ground-truth JSON files.

Usage:  python -m scripts.evaluate_extraction [--verbose] [--noisy N]

--noisy N additionally scores N bills and N discharge summaries from the noisy-medical-documents
image dataset (ground truth in CSV).
"""

import argparse
import csv
import json
from pathlib import Path

from src.config import DATASETS_DIR
from src.tools.extraction_tool import DocumentExtractionTool

PDF_DIR = DATASETS_DIR / "claims" / "PDF"
TRUTH_DIR = DATASETS_DIR / "claims" / "ground_truth"

# extracted field -> ground-truth keys (per document type) it should equal
EXPECTED = {
    "claim_form": {
        "patient_name": "patient_name", "member_id": "member_id", "group_number": "group_number",
        "claim_amount": "total_charge", "diagnosis_code": "diagnosis_code", "claim_id": "claim_id",
        "patient_account": "patient_account", "amount_paid": "amount_paid", "service_date": "lines.1.service_date_from",
    },
    "hospital_invoice": {
        "patient_name": "patient_name", "member_id": "member_id", "hospital_name": "provider_name",
        "total_invoice_amount": "total_charge", "diagnosis_code": "diagnosis", "claim_id": "claim_id",
        "invoice_number": "invoice_number", "invoice_date": "invoice_date", "service_date": "service_date",
        "patient_account": "patient_account", "amount_paid": "patient_deposit", "balance_due": "pending_amount",
    },
    "explanation_of_benefits": {
        "patient_name": "patient_name", "member_id": None, "hospital_name": "provider_name", "claim_id": "claim_id",
        "claim_amount": "total_billed", "plan_paid": "plan_paid", "patient_responsibility": "patient_responsibility",
        "processed_date": "processed_date",
    },
    "patient_statement": {
        "patient_name": "patient_name", "claim_id": "claim_id", "patient_account": "patient_account",
        "balance_due": "amount_due", "statement_date": "statement_date", "due_date": "payment_due", "claim_amount": "billed",
    },
    "premium_statement": {},
}
DOC_TYPE_BY_FILE = {
    "cms1500_claim": "claim_form", "itemized_invoice": "hospital_invoice",
    "explanation_of_benefits": "explanation_of_benefits", "patient_statement": "patient_statement",
    "premium_statement": "premium_statement",
}


def _norm(v):
    if v is None:
        return None
    try:
        return round(abs(float(str(v).replace(",", ""))), 2)
    except ValueError:
        return " ".join(str(v).lower().replace(".", "").split())


NOISY_DIR = DATASETS_DIR / "noisy_medical_documents"


def evaluate_noisy(tool: DocumentExtractionTool, per_category: int, verbose: bool):
    """Score image bills / discharge summaries against the CSV ground truth. Returns (hits, total)."""
    csv.field_size_limit(10**7)
    hits = total = 0
    for folder, csv_name in (("bills", "medical_bills_ground_truth.csv"),
                             ("discharge_summaries", "discharge_summaries_ground_truth.csv")):
        with open(NOISY_DIR / csv_name, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        step = max(len(rows) // per_category, 1)
        for row in rows[::step][:per_category]:
            truth = json.loads(row["json_data"])
            doc = tool.process_document(NOISY_DIR / folder / row["filename"]).to_dict()
            checks = [
                ("patient_name", truth["patient"]["name"], doc.get("patient_name")),
                ("hospital_name", truth["hospital"]["name"], doc.get("hospital_name")),
                ("diagnosis", truth["diagnosis"], doc.get("diagnosis")),
                ("diagnosis_code", truth["icd_10"], doc.get("diagnosis_code")),
            ]
            if folder == "bills":
                checks += [
                    ("total_invoice_amount", truth["financials"]["total_charges"], doc.get("total_invoice_amount")),
                    ("insurer_name", truth["insurance"], doc.get("insurer_name")),
                    ("policy_number", truth["patient"]["mrn"], doc.get("policy_number")),
                ]
            h = 0
            for field, want, got in checks:
                ok = _norm(want) == _norm(got)
                h += ok
                if verbose and not ok:
                    print(f"    MISS {field}: expected={want!r} got={got!r}")
            hits += h
            total += len(checks)
            print(f"{row['filename']:48s} {h}/{len(checks)} ocr_quality={doc['ocr_quality']}")
    return hits, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--noisy", type=int, default=0, help="also score N image docs per noisy category")
    args = parser.parse_args()
    tool = DocumentExtractionTool()
    total = hits = 0
    if args.noisy:
        n_hits, n_total = evaluate_noisy(tool, args.noisy, args.verbose)
        print(f"\nNOISY DOCS: {n_hits}/{n_total} fields correct ({100 * n_hits / max(n_total, 1):.0f}%)\n")
        return
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        truth_path = TRUTH_DIR / f"{pdf.stem}.json"
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text(encoding="utf-8"))["fields"]
        doc = tool.process_document(pdf).to_dict()
        base = pdf.stem.split("__")[0].replace("_clean", "")
        expected_type = DOC_TYPE_BY_FILE[base]
        d_hits = d_total = 0
        rows = [("document_type", expected_type, doc["document_type"])]
        for field, key in EXPECTED[expected_type].items():
            if key is None:
                continue
            rows.append((field, truth.get(key), doc.get(field)))
        for field, want, got in rows:
            ok = _norm(want) == _norm(got)
            d_total += 1
            d_hits += ok
            if args.verbose and not ok:
                print(f"    MISS {field}: expected={want!r} got={got!r}")
        total += d_total
        hits += d_hits
        q = doc["ocr_quality"]
        print(f"{pdf.name:42s} {d_hits:2d}/{d_total:<2d} ocr_quality={q}")
    print(f"\nOVERALL: {hits}/{total} fields correct ({100 * hits / max(total, 1):.0f}%)")


if __name__ == "__main__":
    main()

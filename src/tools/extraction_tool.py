"""Document processing and information extraction tool (Node A)."""

from collections import defaultdict
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List

from src.helpers.field_extractor import FieldExtractor
from src.models.schemas import ExtractedDocument
from src.utilities.pdf_reader import PDFReadError, PDFReader
from src.utilities.text_cleaner import TextCleaner


class DocumentExtractionTool:
    """Processes claim PDFs, cleans text, and extracts structured JSON-ready fields."""

    # Identifier-like fields are decided by weighted vote across documents (one OCR slip can't win).
    VOTED_FIELDS = (
        "patient_name",
        "policy_number",
        "hospital_name",
        "member_id",
        "group_number",
        "claim_id",
        "patient_account",
        "policy_account",
        "insurer_name",
        "plan_name",
    )
    # Free-text fields: keep the most descriptive value across documents.
    LONGEST_FIELDS = ("diagnosis", "treatment_details")
    # Everything else: first non-null value in document order.
    FIRST_FIELDS = (
        "admission_date",
        "discharge_date",
        "policy_start_date",
        "policy_end_date",
        "service_date",
        "diagnosis_code",
        "total_invoice_amount",
        "claim_amount",
        "amount_paid",
        "plan_paid",
        "patient_responsibility",
        "balance_due",
        "premium_amount",
    )
    CONSOLIDATABLE_FIELDS = VOTED_FIELDS[:3] + LONGEST_FIELDS + FIRST_FIELDS + VOTED_FIELDS[3:]
    LOW_OCR_QUALITY = PDFReader.LOW_OCR_RATIO
    _SCHEMA_FIELDS = {f.name for f in dataclass_fields(ExtractedDocument)}

    def process_document(self, pdf_path: str | Path) -> ExtractedDocument:
        """Extract and clean text and structured fields from a single PDF or image."""
        path = Path(pdf_path)
        try:
            document = PDFReader.extract_document(path)
            raw_text = document["text"]
            cleaned_text = TextCleaner.clean_text(raw_text)
            fields = FieldExtractor.extract_fields(cleaned_text, file_name=path.name)

            warnings: List[str] = []
            quality = document["ocr_quality"]
            if document["ocr_used"] and quality is not None and quality < self.LOW_OCR_QUALITY:
                warnings.append(
                    f"Low OCR confidence ({quality:.2f}): scan is blurred/degraded; extracted values may be "
                    "incomplete or wrong and should be verified manually."
                )
            core = ("patient_name", "member_id", "policy_number", "claim_amount", "total_invoice_amount", "service_date")
            if document["ocr_used"] and not any(fields.get(k) for k in core):
                warnings.append(
                    "OCR text was produced but no key claim fields (patient, member/policy ID, dates, amounts) "
                    "could be extracted; the document needs manual review."
                )
            return ExtractedDocument(
                file_name=path.name,
                file_path=str(path),
                page_count=document["page_count"],
                raw_text_length=len(raw_text),
                cleaned_text=cleaned_text,
                ocr_used=document["ocr_used"],
                ocr_quality=quality,
                extraction_warnings=warnings,
                **{k: v for k, v in fields.items() if k in self._SCHEMA_FIELDS},
            )
        except PDFReadError as exc:
            return ExtractedDocument(
                file_name=path.name,
                file_path=str(path),
                document_type="unreadable",
                page_count=0,
                raw_text_length=0,
                cleaned_text="",
                extraction_error=str(exc),
            )

    def _consolidate(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge per-document fields into one claim-level view."""
        consolidated: Dict[str, Any] = {field: None for field in self.CONSOLIDATABLE_FIELDS}
        for field in self.CONSOLIDATABLE_FIELDS:
            values = [(d.get(field), d) for d in docs if d.get(field) is not None]
            if not values:
                continue
            if field in self.VOTED_FIELDS:
                votes: Dict[str, float] = defaultdict(float)
                first_seen: Dict[str, Any] = {}
                for value, doc in values:
                    quality = doc.get("ocr_quality")
                    weight = 0.5 if (doc.get("ocr_used") and quality is not None and quality < self.LOW_OCR_QUALITY) else 1.0
                    key = " ".join(str(value).lower().split())
                    votes[key] += weight
                    first_seen.setdefault(key, value)
                winner = max(votes, key=lambda k: votes[k])  # ties keep first-seen order
                consolidated[field] = first_seen[winner]
            elif field in self.LONGEST_FIELDS:
                consolidated[field] = max((v for v, _ in values), key=lambda v: len(str(v)))
            else:
                consolidated[field] = values[0][0]
        return consolidated

    def process_claim_documents(self, pdf_paths: List[str | Path]) -> Dict[str, Any]:
        """Process all PDFs in a claim package and build a consolidated claim summary."""
        extracted_docs = [self.process_document(p) for p in pdf_paths]
        readable = [doc.to_dict() for doc in extracted_docs if not doc.extraction_error]
        return {
            "extracted_documents": [doc.to_dict() for doc in extracted_docs],
            "consolidated_claim": self._consolidate(readable),
        }

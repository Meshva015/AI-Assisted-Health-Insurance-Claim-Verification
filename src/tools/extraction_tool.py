"""Document processing and information extraction tool (Node A)."""

from pathlib import Path
from typing import Any, Dict, List

from src.helpers.field_extractor import FieldExtractor
from src.models.schemas import ExtractedDocument
from src.utilities.pdf_reader import PDFReadError, PDFReader
from src.utilities.text_cleaner import TextCleaner


class DocumentExtractionTool:
    """Processes claim PDFs, cleans text, and extracts structured JSON-ready fields."""

    CONSOLIDATABLE_FIELDS = (
        "patient_name",
        "policy_number",
        "hospital_name",
        "admission_date",
        "discharge_date",
        "policy_start_date",
        "policy_end_date",
        "diagnosis",
        "treatment_details",
        "total_invoice_amount",
        "claim_amount",
    )

    def process_document(self, pdf_path: str | Path) -> ExtractedDocument:
        """Extract and clean text and structured fields from a single PDF."""
        path = Path(pdf_path)
        try:
            raw_text, page_count = PDFReader.extract_full_text(path)
            cleaned_text = TextCleaner.clean_text(raw_text)
            fields = FieldExtractor.extract_fields(cleaned_text, file_name=path.name)
            return ExtractedDocument(
                file_name=path.name,
                file_path=str(path),
                document_type=fields["document_type"],
                page_count=page_count,
                raw_text_length=len(raw_text),
                cleaned_text=cleaned_text,
                patient_name=fields["patient_name"],
                policy_number=fields["policy_number"],
                hospital_name=fields["hospital_name"],
                admission_date=fields["admission_date"],
                discharge_date=fields["discharge_date"],
                policy_start_date=fields["policy_start_date"],
                policy_end_date=fields["policy_end_date"],
                diagnosis=fields["diagnosis"],
                treatment_details=fields["treatment_details"],
                total_invoice_amount=fields["total_invoice_amount"],
                claim_amount=fields["claim_amount"],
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

    def process_claim_documents(self, pdf_paths: List[str | Path]) -> Dict[str, Any]:
        """Process all PDFs in a claim package and build a consolidated claim summary."""
        extracted_docs = [self.process_document(p) for p in pdf_paths]
        consolidated: Dict[str, Any] = {field: None for field in self.CONSOLIDATABLE_FIELDS}

        for doc in extracted_docs:
            if doc.extraction_error:
                continue
            doc_dict = doc.to_dict()
            for field in self.CONSOLIDATABLE_FIELDS:
                if consolidated[field] is None and doc_dict.get(field) is not None:
                    consolidated[field] = doc_dict[field]

        return {
            "extracted_documents": [doc.to_dict() for doc in extracted_docs],
            "consolidated_claim": consolidated,
        }

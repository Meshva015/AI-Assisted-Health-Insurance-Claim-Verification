"""PDF text extraction utility using PyMuPDF (fitz) with robust error handling."""

from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf


class PDFReadError(Exception):
    """Raised when a PDF file cannot be opened or read."""


class PDFReader:
    """Extracts page-by-page and full text from PDF files using PyMuPDF."""

    @staticmethod
    def extract_pages(pdf_path: str | Path) -> List[Dict[str, object]]:
        """Extract text from each page of a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of dicts with keys 'page_number' (1-indexed) and 'text'.

        Raises:
            PDFReadError: If the file does not exist, is not a PDF, is encrypted,
                corrupted, or contains no readable text.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise PDFReadError(f"PDF file not found: {path}")
        if not path.is_file():
            raise PDFReadError(f"Path is not a file: {path}")
        if path.suffix.lower() != ".pdf":
            raise PDFReadError(f"Unsupported file extension (expected .pdf): {path.name}")

        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            raise PDFReadError(f"Failed to open PDF '{path.name}': {exc}") from exc

        try:
            if doc.is_encrypted:
                raise PDFReadError(f"PDF '{path.name}' is encrypted and cannot be read.")
            if doc.page_count == 0:
                raise PDFReadError(f"PDF '{path.name}' has 0 pages.")

            pages: List[Dict[str, object]] = []
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                text = page.get_text("text") or ""
                pages.append({"page_number": idx + 1, "text": text})
            return pages
        except PDFReadError:
            raise
        except Exception as exc:
            raise PDFReadError(f"Error reading pages from '{path.name}': {exc}") from exc
        finally:
            doc.close()

    @classmethod
    def extract_full_text(cls, pdf_path: str | Path) -> Tuple[str, int]:
        """Extract concatenated text and page count from a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Tuple of (full_text, page_count).

        Raises:
            PDFReadError: If the PDF cannot be read or yields no text.
        """
        pages = cls.extract_pages(pdf_path)
        full_text = "\n".join(str(p["text"]) for p in pages).strip()
        if not full_text:
            raise PDFReadError(
                f"PDF '{Path(pdf_path).name}' contains no extractable text (may be scanned image-only)."
            )
        return full_text, len(pages)

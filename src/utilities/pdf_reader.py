"""PDF text extraction utility using PyMuPDF (pymupdf) with Tesseract OCR fallback."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf


class PDFReadError(Exception):
    """Raised when a PDF file cannot be opened or read."""


class PDFReader:
    """Extracts page-by-page and full text from PDF files using PyMuPDF + OCR fallback."""

    MIN_SELECTABLE_TEXT_CHARS = 100

    @staticmethod
    def _ocr_page(page: pymupdf.Page) -> str:
        """Run Tesseract OCR on a rendered PDF page if tesseract is installed."""
        if not shutil.which("tesseract"):
            return ""
        tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()
        try:
            pixmap = page.get_pixmap(dpi=250)
            pixmap.save(tmp_path)
            result = subprocess.run(
                ["tesseract", tmp_path, "stdout", "--psm", "6"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return result.stdout.strip() if result.returncode == 0 else ""
        except Exception:
            return ""
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @classmethod
    def extract_pages(cls, pdf_path: str | Path) -> List[Dict[str, object]]:
        """Extract text from each page of a PDF file, falling back to OCR for image PDFs."""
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
                text = (page.get_text("text") or "").strip()
                # If page has little/no selectable text (e.g. scanned PDF or watermark-only), use OCR
                if len(text) < cls.MIN_SELECTABLE_TEXT_CHARS:
                    ocr_text = cls._ocr_page(page)
                    if len(ocr_text) > len(text):
                        text = f"{text}\n{ocr_text}".strip() if text else ocr_text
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
        """Extract concatenated text and page count from a PDF file."""
        pages = cls.extract_pages(pdf_path)
        full_text = "\n".join(str(p["text"]) for p in pages).strip()
        if not full_text:
            raise PDFReadError(
                f"PDF '{Path(pdf_path).name}' contains no extractable text (may be scanned image-only)."
            )
        return full_text, len(pages)

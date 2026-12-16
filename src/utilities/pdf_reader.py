"""PDF / image text extraction: PyMuPDF text layer first, Tesseract OCR for scanned pages."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

try:  # Pillow enables image pre-processing for degraded scans (optional)
    from PIL import Image, ImageFilter, ImageOps

    PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when Pillow is missing
    PIL_AVAILABLE = False


def find_tesseract() -> Optional[str]:
    """Locate the Tesseract executable (TESSERACT_CMD env var, PATH, then common Windows paths)."""
    candidates = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    candidates += [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


class PDFReadError(Exception):
    """Raised when a PDF file cannot be opened or read."""


# A token that "looks like real text": a word with a vowel, an amount, a date, or an ID/ICD/CPT-like code.
_GOOD_TOKEN = re.compile(
    r"^(?:[A-Za-z]*[AEIOUaeiou][A-Za-z]*(?:'[a-z]+)?"
    r"|\$?[\d,]+\.\d{2}"
    r"|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|[A-Z]{1,5}[-#]?\d{2,}[\d.-]*"
    r"|\d{4,})[.,:;]?$"
)


def text_quality(text: str) -> Tuple[int, float]:
    """Return (good_token_count, good_token_ratio) as a cheap OCR-quality estimate."""
    tokens = [t.strip("|[](){}<>\"'") for t in text.split()]
    tokens = [t for t in tokens if re.search(r"[A-Za-z0-9]", t)]
    if not tokens:
        return 0, 0.0
    good = sum(1 for t in tokens if len(t) >= 2 and _GOOD_TOKEN.match(t))
    return good, good / len(tokens)


class PDFReader:
    """Extracts page-by-page and full text from PDFs and images (OCR fallback via Tesseract)."""

    MIN_SELECTABLE_TEXT_CHARS = 100
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    OCR_DPI = 300
    GOOD_OCR_RATIO = 0.80  # skip the extra pass above this quality; also min quality of merged-in lines
    LOW_OCR_RATIO = 0.55  # below this the text is flagged as low-confidence
    SKIP_EXTRA_PASS_RATIO = 0.95
    PRIMARY_SWITCH_GAIN = 1.15  # another pass must beat pass 1 by 15% (good tokens) to become primary

    # ------------------------------------------------------------------ OCR
    @staticmethod
    def _run_tesseract(image_path: str, psm: int = 6) -> str:
        tesseract = find_tesseract()
        if not tesseract:
            return ""
        try:
            result = subprocess.run(
                [tesseract, image_path, "stdout", "--psm", str(psm)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=False,
            )
            return result.stdout.strip() if result.returncode == 0 else ""
        except Exception:
            return ""

    @staticmethod
    def _norm_line(line: str) -> str:
        return re.sub(r"[^a-z0-9]", "", line.lower())

    @classmethod
    def _ocr_image(cls, img: "Image.Image") -> Tuple[str, float]:
        """OCR a PIL image with up to three passes; return (merged text, quality ratio of the primary pass).

        Pass 1 (psm 6, line-preserving) is the primary text unless another pass is clearly better.
        OCR is not deterministic across pre-processing, so well-formed lines that only another pass
        recovered are appended after the primary text; first-match/voting extraction then prefers
        the primary text. A third, sharpened pass runs unless the first two are already near-perfect.
        """
        base = ImageOps.autocontrast(img, cutoff=1)
        sharpened = base.filter(ImageFilter.UnsharpMask(radius=3, percent=250, threshold=0))
        passes = [("plain-psm6", base, 6), ("plain-psm4", base, 4), ("sharpen-psm6", sharpened, 6)]

        results: List[Tuple[int, float, str]] = []  # (good tokens, ratio, text) in pass order
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "page.png")
            for index, (_name, variant, psm) in enumerate(passes):
                if index == 2 and max(r[1] for r in results) >= cls.SKIP_EXTRA_PASS_RATIO:
                    break  # near-perfect text; skip the third pass
                variant.save(tmp_path)
                text = cls._run_tesseract(tmp_path, psm)
                good, ratio = text_quality(text)
                results.append((good, ratio, text))

        primary_idx = 0
        best_idx = max(range(len(results)), key=lambda i: results[i][0])
        if results[best_idx][0] > cls.PRIMARY_SWITCH_GAIN * results[primary_idx][0]:
            primary_idx = best_idx
        _good, ratio, primary = results[primary_idx]

        seen = {cls._norm_line(line) for line in primary.splitlines()}
        extra: List[str] = []
        for i, (_g, _r, text) in enumerate(results):
            if i == primary_idx:
                continue
            for line in text.splitlines():
                key = cls._norm_line(line)
                if len(key) >= 6 and key not in seen and text_quality(line)[1] >= cls.GOOD_OCR_RATIO:
                    seen.add(key)
                    extra.append(line.strip())
        merged = primary if not extra else primary + "\n" + "\n".join(extra)
        return merged, round(ratio, 3)

    @classmethod
    def _ocr_page(cls, page: pymupdf.Page) -> Tuple[str, float]:
        """OCR a rendered PDF page. Returns (text, quality ratio); ("", 0.0) if OCR is unavailable."""
        if not find_tesseract():
            return "", 0.0
        pixmap = page.get_pixmap(dpi=cls.OCR_DPI, colorspace=pymupdf.csGRAY)
        if PIL_AVAILABLE:
            img = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
            return cls._ocr_image(img)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "page.png")
            pixmap.save(tmp_path)
            text = cls._run_tesseract(tmp_path)
        return text, round(text_quality(text)[1], 3)

    @classmethod
    def _ocr_image_file(cls, image_path: str) -> Tuple[str, float]:
        """OCR an image file (jpg/png/...). Returns (text, quality ratio)."""
        if not find_tesseract():
            return "", 0.0
        if PIL_AVAILABLE:
            with Image.open(image_path) as raw:
                img = raw.convert("L")
                if img.width < 1500:  # small photos/screenshots OCR better when upscaled
                    scale = 1500 / img.width
                    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
                return cls._ocr_image(img)
        text = cls._run_tesseract(image_path)
        return text, round(text_quality(text)[1], 3)

    # --------------------------------------------------------------- reading
    @classmethod
    def extract_pages(cls, pdf_path: str | Path) -> List[Dict[str, Any]]:
        """Extract text per page. Each page dict: page_number, text, ocr_used, ocr_quality."""
        path = Path(pdf_path)
        if not path.exists():
            raise PDFReadError(f"File not found: {path}")
        if not path.is_file():
            raise PDFReadError(f"Path is not a file: {path}")

        suffix = path.suffix.lower()
        if suffix in cls.IMAGE_EXTENSIONS:
            text, quality = cls._ocr_image_file(str(path))
            if not text:
                raise PDFReadError(cls._no_ocr_message(path.name))
            return [{"page_number": 1, "text": text, "ocr_used": True, "ocr_quality": quality}]

        if suffix != ".pdf":
            raise PDFReadError(f"Unsupported file extension (expected .pdf or image): {path.name}")

        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            raise PDFReadError(f"Failed to open PDF '{path.name}': {exc}") from exc

        try:
            if doc.is_encrypted:
                raise PDFReadError(f"PDF '{path.name}' is encrypted and cannot be read.")
            if doc.page_count == 0:
                raise PDFReadError(f"PDF '{path.name}' has 0 pages.")

            pages: List[Dict[str, Any]] = []
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                text = (page.get_text("text") or "").strip()
                ocr_used, quality = False, round(text_quality(text)[1], 3) if text else 0.0
                # Little/no selectable text (scanned page, or just a watermark) -> OCR the rendered page
                if len(text) < cls.MIN_SELECTABLE_TEXT_CHARS:
                    ocr_text, ocr_quality = cls._ocr_page(page)
                    if len(ocr_text) > len(text):
                        # The OCR output already contains any watermark text, so replace rather than append.
                        text, ocr_used, quality = ocr_text, True, ocr_quality
                pages.append(
                    {"page_number": idx + 1, "text": text, "ocr_used": ocr_used, "ocr_quality": quality}
                )
            return pages
        except PDFReadError:
            raise
        except Exception as exc:
            raise PDFReadError(f"Error reading pages from '{path.name}': {exc}") from exc
        finally:
            doc.close()

    @staticmethod
    def _no_ocr_message(name: str) -> str:
        if find_tesseract():
            return f"'{name}' contains no extractable text, and OCR could not read it."
        return (
            f"'{name}' is a scanned/image-only document and Tesseract OCR is not installed "
            "(install Tesseract or set the TESSERACT_CMD environment variable)."
        )

    @classmethod
    def extract_document(cls, pdf_path: str | Path) -> Dict[str, Any]:
        """Extract the full text plus page count and OCR metadata for a document."""
        pages = cls.extract_pages(pdf_path)
        full_text = "\n".join(str(p["text"]) for p in pages).strip()
        if not full_text:
            raise PDFReadError(cls._no_ocr_message(Path(pdf_path).name))
        ocr_pages = [p for p in pages if p["ocr_used"]]
        qualities = [float(p["ocr_quality"]) for p in ocr_pages]
        return {
            "text": full_text,
            "page_count": len(pages),
            "ocr_used": bool(ocr_pages),
            "ocr_quality": round(min(qualities), 3) if qualities else None,
        }

    @classmethod
    def extract_full_text(cls, pdf_path: str | Path) -> Tuple[str, int]:
        """Extract concatenated text and page count from a PDF file."""
        doc = cls.extract_document(pdf_path)
        return doc["text"], doc["page_count"]

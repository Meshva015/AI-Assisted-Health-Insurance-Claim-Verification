"""Text cleaning, normalization, and chunking utilities."""

import re
from typing import List


class TextCleaner:
    """Provides basic NLP text cleaning and chunking operations."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Normalize whitespace, line breaks, and common PDF artifacts.

        Preserves line structure for key-value extraction while removing
        redundant spaces, control characters, and repeated blank lines.
        """
        if not raw_text:
            return ""

        # Replace non-breaking spaces and carriage returns
        text = raw_text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
        # Remove control characters except newlines and tabs
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Collapse multiple horizontal spaces/tabs into a single space per line
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        # Drop consecutive empty lines
        cleaned_lines: List[str] = []
        prev_empty = False
        for line in lines:
            if not line:
                if not prev_empty:
                    cleaned_lines.append("")
                prev_empty = True
            else:
                cleaned_lines.append(line)
                prev_empty = False

        return "\n".join(cleaned_lines).strip()

    @staticmethod
    def normalize_for_nlp(text: str) -> str:
        """Lowercase and strip punctuation for TF-IDF / token comparison."""
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
    ) -> List[str]:
        """Split text into overlapping character chunks respecting sentence/line boundaries.

        Args:
            text: Cleaned input text.
            chunk_size: Target maximum length of each chunk in characters.
            chunk_overlap: Overlap in characters between consecutive chunks.

        Returns:
            List of non-empty text chunks.
        """
        if not text or not text.strip():
            return []
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks: List[str] = []
        current = ""

        for para in paragraphs:
            if len(para) > chunk_size:
                # Flush current buffer before splitting oversized paragraph
                if current:
                    chunks.append(current.strip())
                    current = ""
                start = 0
                step = chunk_size - chunk_overlap
                while start < len(para):
                    end = min(start + chunk_size, len(para))
                    piece = para[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    if end >= len(para):
                        break
                    start += step
                continue

            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                tail = current[-chunk_overlap:].strip() if current and chunk_overlap > 0 else ""
                current = f"{tail}\n\n{para}".strip() if tail else para

        if current:
            chunks.append(current.strip())

        return chunks

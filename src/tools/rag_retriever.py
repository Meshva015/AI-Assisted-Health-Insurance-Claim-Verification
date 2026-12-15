"""TF-IDF and cosine-similarity RAG retriever for insurance policy PDFs (Node B)."""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K_CLAUSES
from src.models.schemas import PolicyClauseMatch
from src.utilities.pdf_reader import PDFReader
from src.utilities.text_cleaner import TextCleaner

_ENGLISH_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "not", "no", "if", "when", "than",
}


class _NumpyTfidfIndex:
    """Lightweight TF-IDF + cosine similarity fallback when scikit-learn DLLs are blocked."""

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _ENGLISH_STOP_WORDS]
        bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def fit_transform(self, documents: List[str]) -> np.ndarray:
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(documents)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df[term])) + 1.0 for term in self.vocab],
            dtype=np.float64,
        )
        return self._vectorize(tokenized_docs)

    def transform(self, documents: List[str]) -> np.ndarray:
        return self._vectorize([self._tokenize(doc) for doc in documents])

    def _vectorize(self, tokenized_docs: List[List[str]]) -> np.ndarray:
        matrix = np.zeros((len(tokenized_docs), len(self.vocab)), dtype=np.float64)
        for row_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, count in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = count * self.idf[col_idx]
            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix


class PolicyRAGRetriever:
    """Indexes an insurance policy PDF with TF-IDF and retrieves relevant clauses."""

    def __init__(
        self,
        policy_pdf_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.policy_pdf_path = Path(policy_pdf_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[Dict[str, object]] = []
        if _HAS_SKLEARN:
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                lowercase=True,
            )
        else:
            self.vectorizer = _NumpyTfidfIndex()
        self.tfidf_matrix = None
        self._build_index()

    @staticmethod
    def _detect_section_title(chunk_text: str) -> str:
        """Extract a likely section heading from the start of a policy chunk."""
        for line in chunk_text.splitlines():
            stripped = line.strip()
            if re.match(r"^(?:Section\s+\d+|Article\s+\d+|\d+\.\s+[A-Z])", stripped, re.IGNORECASE):
                return stripped[:90]
        first_line = chunk_text.splitlines()[0].strip() if chunk_text.splitlines() else "Policy Clause"
        return first_line[:90]

    def _build_index(self) -> None:
        """Load the policy PDF, chunk each page, and compute TF-IDF vectors."""
        pages = PDFReader.extract_pages(self.policy_pdf_path)
        chunk_counter = 1
        current_section = "General Policy Terms"

        for page in pages:
            page_num = int(page["page_number"])
            cleaned = TextCleaner.clean_text(str(page["text"]))
            if not cleaned:
                continue

            page_chunks = TextCleaner.chunk_text(
                cleaned,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for chunk_text in page_chunks:
                detected = self._detect_section_title(chunk_text)
                if re.match(r"^(?:Section\s+\d+|Article\s+\d+)", detected, re.IGNORECASE):
                    current_section = detected

                self.chunks.append(
                    {
                        "clause_id": f"CLAUSE-{chunk_counter:03d}",
                        "page_number": page_num,
                        "section_title": detected if detected != chunk_text.splitlines()[0].strip()[:90] else current_section,
                        "text": chunk_text,
                        "source_reference": f"{self.policy_pdf_path.name} | Page {page_num} | {current_section}",
                    }
                )
                chunk_counter += 1

        if not self.chunks:
            raise ValueError(f"No indexable text chunks found in policy PDF: {self.policy_pdf_path}")

        corpus = [str(c["text"]) for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K_CLAUSES,
        min_score: float = 0.05,
    ) -> List[PolicyClauseMatch]:
        """Retrieve the top-k most relevant policy clauses for a natural-language query."""
        if not query or not query.strip() or self.tfidf_matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        if _HAS_SKLEARN:
            scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        else:
            scores = (self.tfidf_matrix @ query_vec.T).flatten()
        ranked_indices = np.argsort(scores)[::-1]

        results: List[PolicyClauseMatch] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score < min_score:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                PolicyClauseMatch(
                    clause_id=str(chunk["clause_id"]),
                    section_title=str(chunk["section_title"]),
                    page_number=int(chunk["page_number"]),
                    similarity_score=round(score, 4),
                    text=str(chunk["text"]),
                    source_reference=str(chunk["source_reference"]),
                    query_used=query,
                )
            )
        return results

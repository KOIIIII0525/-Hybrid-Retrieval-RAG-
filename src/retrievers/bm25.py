from __future__ import annotations

from collections import Counter
import math
import re

from src.models import Chunk, SearchResult


TOKEN_RE = re.compile(r"[A-Za-z0-9_.+/-]+|[\u4e00-\u9fff]+")


class BM25Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        tokenized_documents: list[list[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.tokenized_documents = tokenized_documents
        self.k1 = k1
        self.b = b
        self.doc_lengths = [len(tokens) for tokens in tokenized_documents]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.term_frequencies = [Counter(tokens) for tokens in tokenized_documents]
        self.idf = self._build_idf(tokenized_documents)

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> "BM25Retriever":
        return cls(
            chunks=chunks,
            tokenized_documents=[tokenize_technical_text(chunk.text) for chunk in chunks],
            k1=k1,
            b=b,
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []

        query_tokens = tokenize_technical_text(query)
        scores = [self._score(query_tokens, index) for index in range(len(self.chunks))]
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]
        return [SearchResult(chunk=self.chunks[index], score=float(scores[index])) for index in ranked]

    def _score(self, query_tokens: list[str], document_index: int) -> float:
        score = 0.0
        frequencies = self.term_frequencies[document_index]
        doc_length = self.doc_lengths[document_index]
        for token in query_tokens:
            frequency = frequencies.get(token, 0)
            if frequency == 0:
                continue
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * doc_length / max(self.avg_doc_length, 1e-9)
            )
            score += self.idf.get(token, 0.0) * (frequency * (self.k1 + 1)) / denominator
        return score

    @staticmethod
    def _build_idf(tokenized_documents: list[list[str]]) -> dict[str, float]:
        document_count = len(tokenized_documents)
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized_documents:
            document_frequency.update(set(tokens))
        return {
            token: math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }


def tokenize_technical_text(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        value = match.group(0).strip()
        if not value:
            continue
        if _contains_latin_or_digit(value):
            tokens.append(value.strip(".,;:()[]{}<>`\"'"))
            continue
        tokens.extend(_chinese_terms(value))
    return [token for token in tokens if token]


def _chinese_terms(text: str) -> list[str]:
    if len(text) <= 2:
        return [text]
    terms = [text]
    terms.extend(text[index : index + 2] for index in range(len(text) - 1))
    return terms


def _contains_latin_or_digit(text: str) -> bool:
    return bool(re.search(r"[a-z0-9]", text))

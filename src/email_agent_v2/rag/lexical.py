"""Vietnamese lexical retrieval with eligibility-scoped BM25 corpus statistics."""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from .ranking import Hit, top_parents

_WORD = re.compile(r"[^\W_]+")
_FINTECH = re.compile(
    r"(?<!\w)(?:t\+\d+|\d+h|\d+(?:[.,]\d+)?%|pv-pol-\d+|"
    r"(?:vnd|₫)\s*\d+(?:[., ]\d{3})*|\d+(?:[., ]\d{3})*\s*(?:vnd|₫|đồng))(?!\w)"
)


def tokenize(text: str, naive=False) -> list[str]:
    text = unicodedata.normalize("NFC", text.casefold())
    words = _WORD.findall(text)
    if naive:
        return words
    stripped = [
        "".join(char for char in unicodedata.normalize("NFD", word) if not unicodedata.combining(char))
        .replace("đ", "d")
        for word in words
    ]
    # Count each word position once when NFC and stripped forms coincide.
    terms = words + [folded for word, folded in zip(words, stripped) if word != folded]
    for i in range(len(words) - 1):
        pair = f"{words[i]} {words[i + 1]}"
        folded = f"{stripped[i]} {stripped[i + 1]}"
        terms.append(pair)
        if folded != pair:
            terms.append(folded)
    terms.extend(f"fin:{' '.join(match.group().split())}" for match in _FINTECH.finditer(text))
    return terms


class _StdlibBM25:
    """Okapi BM25 with the same defaults and negative IDF floor as rank_bm25."""

    def __init__(self, corpus):
        self.documents = [Counter(tokens) for tokens in corpus]
        capacity = len(corpus)
        frequencies = Counter(term for row in self.documents for term in row)
        self.idf = {term: math.log(capacity - count + 0.5) - math.log(count + 0.5)
                    for term, count in frequencies.items()}
        floor = 0.25 * (sum(self.idf.values()) / len(self.idf) if self.idf else 0)
        self.idf = {term: floor if weight < 0 else weight for term, weight in self.idf.items()}
        self.lengths = [len(row) for row in corpus]
        self.average = sum(self.lengths) / capacity

    def get_scores(self, query):
        scores = []
        for row, length in zip(self.documents, self.lengths):
            norm = 1.5 * (0.25 + 0.75 * length / self.average) if self.average else 1.5
            scores.append(sum(self.idf.get(term, 0) * row[term] * 2.5 / (row[term] + norm)
                              for term in query if row[term]))
        return scores


class Bm25Index:
    def __init__(self, chunks, *, naive=False, fixture=False):
        self.chunks = chunks
        self.naive = naive
        self.tokens = {chunk.chunk_id: tokenize(chunk.retrieval_text, naive) for chunk in chunks}
        self._eligible_view = lru_cache(maxsize=64)(self._build_view)
        self._implementation = _StdlibBM25
        if not fixture:
            try:
                from rank_bm25 import BM25Okapi
            except ImportError:
                pass
            else:
                self._implementation = BM25Okapi

    def _build_view(self, spec):
        chunks, tokens = [], []
        for chunk in self.chunks:
            terms = self.tokens[chunk.chunk_id]
            if terms and spec.allows(chunk):
                chunks.append(chunk)
                tokens.append(terms)
        return chunks, [set(row) for row in tokens], self._implementation(tokens) if tokens else None

    def search(self, query, spec, limit=30) -> list[Hit]:
        chunks, vocabularies, index = self._eligible_view(spec)
        terms = tokenize(query, self.naive)
        if index is None or not terms:
            return []
        unique = set(terms)
        hits = (Hit(chunk, float(score)) for chunk, vocabulary, score
                in zip(chunks, vocabularies, index.get_scores(terms), strict=True)
                if unique.intersection(vocabulary))
        return top_parents(hits, limit)

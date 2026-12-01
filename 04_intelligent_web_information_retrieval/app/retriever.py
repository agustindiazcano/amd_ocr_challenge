"""Pure-Python BM25 lexical retriever over parsed webpage chunks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re
from urllib.parse import urlparse

try:
    from .parser import PageChunk
except ImportError:
    from parser import PageChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


def _tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not drop_stopwords or not tokens:
        return tokens
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered if filtered else tokens


def _chunk_search_tokens(chunk: PageChunk) -> list[str]:
    parsed = urlparse(chunk.url)
    url_context = f"{parsed.path} {parsed.query}"
    combined = f"{chunk.title}\n{url_context}\n{chunk.text}"
    return _tokenize(combined, drop_stopwords=False)


class BM25Retriever:
    """Okapi BM25 scorer with strictly positive IDF for small crawled corpora."""

    def __init__(self, chunks: Sequence[PageChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl = 0.0

        if not self.chunks:
            return

        total_len = 0
        for chunk in self.chunks:
            tokens = _chunk_search_tokens(chunk)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            doc_len = len(tokens)
            self._doc_lens.append(doc_len)
            total_len += doc_len
            for term in tf:
                self._df[term] += 1

        self._avgdl = total_len / len(self.chunks) if self.chunks else 0.0

    def _idf(self, term: str) -> float:
        n_docs = len(self.chunks)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> list[float]:
        if not self.chunks:
            return []

        query_tokens = _tokenize(query, drop_stopwords=True)
        if not query_tokens:
            return [0.0] * len(self.chunks)

        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0
        scores: list[float] = []
        for idx, tf in enumerate(self._doc_freqs):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 6) -> list[PageChunk]:
        if not self.chunks or top_k <= 0:
            return []
        scores = self.score_all(query)
        ranked = sorted(
            range(len(self.chunks)),
            key=lambda i: (-scores[i], i),
        )
        return [self.chunks[i] for i in ranked[:top_k]]


def retrieve_top_k(query: str, chunks: Sequence[PageChunk], top_k: int = 6) -> list[PageChunk]:
    """Return the top-K most relevant chunks for query using BM25."""
    return BM25Retriever(chunks).search(query, top_k=top_k)

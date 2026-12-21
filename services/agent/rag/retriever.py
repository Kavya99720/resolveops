"""Hybrid policy search: vector search + BM25, merged with reciprocal rank fusion.

The vector search finds chunks with a similar meaning. BM25 finds chunks that
share exact words (for example "RRN" or "7"). Reciprocal rank fusion (RRF)
merges the two ranked lists. Nothing here reads .env, calls an LLM or uses a
database.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from .search_mode import SEARCH_MODES  # allowed values for PolicyRetriever.search(mode=...)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RRF_K = 60  # damping constant in the RRF formula
CANDIDATES = 10  # how many results each search contributes before merging


class Embedder(Protocol):
    """Turns text into vectors. Tests use a fake; the app uses FastEmbedEmbedder."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed documents (the policy chunks)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...


class FastEmbedEmbedder:
    """Real embedder using fastembed. The model loads on first use, not at import."""

    def __init__(self, model_name: str = EMBED_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        """Load the model the first time it is needed."""
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with .embed()."""
        return [vector.tolist() for vector in self._get_model().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with .query_embed() (bge models need the query prefix)."""
        return next(iter(self._get_model().query_embed(text))).tolist()


@dataclass(frozen=True)
class RetrievedChunk:
    """One search result, with the ranks that produced it."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float  # the RRF score
    vector_rank: int | None  # 1 = best vector match; None = not in the vector top list
    bm25_rank: int | None  # 1 = best BM25 match; None = not in the BM25 top list


# Common English words that BM25 may ignore (only when drop_stopwords=True).
# Words that change the meaning of a policy ("not", "no", "before", "after",
# "twice") and all numbers are deliberately NOT in this list.
STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be",
        "i", "my", "me", "we", "you", "your", "it", "its",
        "of", "on", "in", "to", "for", "and", "or",
        "can", "do", "does", "did",
        "how", "what", "why", "when", "if", "so",
        "that", "this", "with", "at", "by", "from", "as", "there", "will",
    }
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into words and numbers (letters and digits only)."""
    return re.findall(r"[^\W_]+", text.lower())


def rrf_merge(
    rankings: list[list[str]],
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Merge ranked lists of chunk ids with reciprocal rank fusion.

    Each ranking is ordered best first. An id's score is the sum of
    weight / (k + rank) over the rankings it appears in (rank starts at 1).
    There is one weight per ranking; the default is 1.0 for every ranking.
    Returns (id, score) pairs, best first; equal scores are ordered by id so the
    result is deterministic.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must have one value per ranking")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    # Rounding in the sort key stops tiny float differences from breaking ties.
    return sorted(scores.items(), key=lambda item: (-round(item[1], 12), item[0]))


def _require_query(query: str) -> None:
    """Raise ValueError for an empty or whitespace-only query."""
    if not query.strip():
        raise ValueError("query must not be empty")


def _rank_of(ranking: list[str], chunk_id: str) -> int | None:
    """1-based position of chunk_id in a ranking, or None if it is not there."""
    return ranking.index(chunk_id) + 1 if chunk_id in ranking else None


class PolicyRetriever:
    """Search policy chunks by meaning (vectors) and by exact words (BM25)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        drop_stopwords: bool = False,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        """Build both indexes in memory.

        drop_stopwords removes common words from the BM25 index and BM25 queries
        only (the vector search is never changed). vector_weight and bm25_weight
        scale each search's share of the merged score. The defaults keep the
        original behaviour. Raises ValueError for no chunks, repeated ids or a
        negative weight.
        """
        if not chunks:
            raise ValueError("PolicyRetriever needs at least one chunk")
        if vector_weight < 0 or bm25_weight < 0:
            raise ValueError("weights must not be negative")
        self._chunks = list(chunks)
        self._by_id = {chunk.chunk_id: chunk for chunk in self._chunks}
        if len(self._by_id) != len(self._chunks):
            raise ValueError("chunk_id values must be unique")

        self._drop_stopwords = drop_stopwords
        self._weights = [vector_weight, bm25_weight]
        self._embedder: Embedder = embedder or FastEmbedEmbedder()
        self._bm25 = BM25Okapi([self._bm25_tokens(chunk.text) for chunk in self._chunks])

        # A unique collection name per instance, so two retrievers never share state.
        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self._collection = client.create_collection(
            name=f"policy_{uuid.uuid4().hex}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # we pass our own vectors; chroma never picks a model
        )
        self._collection.add(
            ids=[chunk.chunk_id for chunk in self._chunks],
            documents=[chunk.text for chunk in self._chunks],
            embeddings=self._embedder.embed_passages([c.text for c in self._chunks]),
        )

    def _bm25_tokens(self, text: str) -> list[str]:
        """Tokens for BM25, without stopwords when drop_stopwords is on."""
        tokens = tokenize(text)
        if self._drop_stopwords:
            return [token for token in tokens if token not in STOPWORDS]
        return tokens

    def vector_ranking(self, query: str) -> list[str]:
        """Chunk ids of the closest vector matches (up to CANDIDATES), best first."""
        _require_query(query)
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(CANDIDATES, len(self._chunks)),
        )
        return list(result["ids"][0])

    def bm25_ranking(self, query: str) -> list[str]:
        """Chunk ids of the best word matches (up to CANDIDATES), best first.

        Chunks with a score of 0 or below (no shared words) are left out.
        """
        _require_query(query)
        scores = self._bm25.get_scores(self._bm25_tokens(query))
        order = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], self._chunks[i].chunk_id))
        return [self._chunks[i].chunk_id for i in order[:CANDIDATES] if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "vector") -> list[RetrievedChunk]:
        """Return the top k chunks for a query, best first.

        mode="vector" (the default) returns the vector search order; bm25_rank is
        None and the score is 1 / (RRF_K + vector rank). mode="bm25" returns the
        word-match order only (vector_rank is None; no embedding is computed).
        mode="hybrid" merges the vector and BM25 rankings with weighted rank fusion.

        Raises ValueError for an empty or whitespace-only query, k below 1, or a
        mode other than "vector", "bm25" or "hybrid".
        """
        _require_query(query)
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}, not {mode!r}")

        if mode == "bm25":
            vector_ids = []
            bm25_ids = self.bm25_ranking(query)
            merged = rrf_merge([bm25_ids])
        elif mode == "hybrid":
            vector_ids = self.vector_ranking(query)
            bm25_ids = self.bm25_ranking(query)
            merged = rrf_merge([vector_ids, bm25_ids], weights=self._weights)
        else:
            vector_ids = self.vector_ranking(query)
            bm25_ids = []
            merged = rrf_merge([vector_ids])
        results: list[RetrievedChunk] = []
        for chunk_id, score in merged[:k]:
            chunk = self._by_id[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section=chunk.section,
                    text=chunk.text,
                    score=score,
                    vector_rank=_rank_of(vector_ids, chunk_id),
                    bm25_rank=_rank_of(bm25_ids, chunk_id),
                )
            )
        return results

"""Unit tests for the policy retriever. A fake embedder is used: no model download."""

from __future__ import annotations

import pytest

from services.agent.rag.chunker import Chunk
from services.agent.rag.retriever import PolicyRetriever, rrf_merge, tokenize

CLAIM_ID = "delivered-not-received#claim-window"
RRN_ID = "refund-timelines#rrn"


def _chunk(chunk_id: str, title: str, section: str, body: str) -> Chunk:
    """Build a Chunk the way the chunker would."""
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title=title,
        section=section,
        version="2026-11",
        text=f"{title} - {section}\n{body}",
    )


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    """Five small hand-written chunks."""
    return [
        _chunk(RRN_ID, "Refund timelines", "RRN", "An RRN is a reference number for a bank transfer."),
        _chunk(CLAIM_ID, "Delivered but not received", "Claim window",
               "A claim must be made within 7 days of delivery."),
        _chunk("double-charge#duplicate", "Charged twice", "Duplicate amount",
               "Only the duplicate amount is returned when charged twice."),
        _chunk("cod-and-rto#cod", "Cash on delivery", "COD return",
               "No payment was taken so nothing to give back."),
        _chunk("approvals-and-limits#limits", "Approvals", "Limits",
               "The automatic limit is 2000 rupees per action."),
    ]


class KeywordEmbedder:
    """Fake embedder: a vector of keyword counts plus a small constant (never all zero)."""

    KEYWORDS = ("refund", "claim", "duplicate", "cod", "limit")

    def _vector(self, text: str) -> list[float]:
        words = tokenize(text)
        return [float(words.count(keyword)) for keyword in self.KEYWORDS] + [0.1]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class RrnFarEmbedder:
    """Fake embedder that puts any text containing 'RRN' far from every query."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0] if "RRN" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


@pytest.fixture
def retriever(chunks) -> PolicyRetriever:
    """A retriever over the five chunks with the keyword fake."""
    return PolicyRetriever(chunks, embedder=KeywordEmbedder())


class TestTokenize:
    """tokenize() is a pure function."""

    def test_lowercases(self):
        assert tokenize("Refund STATUS") == ["refund", "status"]

    def test_keeps_numbers(self):
        assert tokenize("within 7 days, Rs 2000") == ["within", "7", "days", "rs", "2000"]

    def test_splits_on_punctuation(self):
        assert tokenize("OTP-verified, e.g. UPI/COD!") == ["otp", "verified", "e", "g", "upi", "cod"]

    def test_empty_text_gives_no_tokens(self):
        assert tokenize("  ?! ") == []


class TestRrfMerge:
    """rrf_merge() is a pure function."""

    def test_chunk_in_both_rankings_beats_chunk_in_one(self):
        result = rrf_merge([["a", "b"], ["b", "c"]])
        assert [chunk_id for chunk_id, _ in result] == ["b", "a", "c"]

    def test_ties_are_deterministic(self):
        assert rrf_merge([["b"], ["a"]]) == rrf_merge([["a"], ["b"]])

    def test_ties_are_ordered_by_chunk_id(self):
        result = rrf_merge([["b"], ["a"]])
        assert [chunk_id for chunk_id, _ in result] == ["a", "b"]

    def test_empty_input_gives_empty_list(self):
        assert rrf_merge([]) == []

    def test_empty_rankings_give_empty_list(self):
        assert rrf_merge([[], []]) == []

    def test_exact_scores(self):
        # By hand with k=60: a is rank 1 twice = 1/61 + 1/61 = 2/61.
        # b is rank 2 once = 1/62. c is rank 2 once = 1/62.
        result = rrf_merge([["a", "b"], ["a", "c"]])
        assert [chunk_id for chunk_id, _ in result] == ["a", "b", "c"]
        assert [score for _, score in result] == pytest.approx([2 / 61, 1 / 62, 1 / 62])

    def test_custom_k(self):
        assert rrf_merge([["a"]], k=10) == [("a", pytest.approx(1 / 11))]


class TestPolicyRetriever:
    """Search with a fake embedder over five hand-written chunks."""

    def test_returns_at_most_k_results(self, retriever):
        assert len(retriever.search("refund claim", k=3, mode="hybrid")) == 3

    def test_results_sorted_by_score_descending(self, retriever):
        results = retriever.search("claim within 7 days", k=5, mode="hybrid")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_best_match_has_rank_one_in_both_searches(self, retriever):
        top = retriever.search("claim window 7 days", mode="hybrid")[0]
        assert (top.chunk_id, top.vector_rank, top.bm25_rank) == (CLAIM_ID, 1, 1)

    def test_bm25_rank_is_none_without_a_word_match(self, retriever):
        results = retriever.search("claim window 7 days", mode="hybrid")
        assert all(r.bm25_rank is None for r in results[1:])

    def test_vector_rank_is_set_for_every_result(self, retriever):
        results = retriever.search("claim window 7 days", k=5, mode="hybrid")
        assert all(r.vector_rank is not None for r in results)

    def test_result_carries_chunk_fields(self, retriever):
        top = retriever.search("claim window 7 days", mode="hybrid")[0]
        assert (top.doc_id, top.title, top.section) == (
            "delivered-not-received",
            "Delivered but not received",
            "Claim window",
        )

    @pytest.mark.parametrize("query", ["", "   ", "\n\t"])
    def test_empty_query_raises(self, retriever, query):
        with pytest.raises(ValueError):
            retriever.search(query)

    def test_k_below_one_raises(self, retriever):
        with pytest.raises(ValueError):
            retriever.search("refund", k=0)

    def test_two_instances_do_not_interfere(self, chunks):
        first = PolicyRetriever(chunks[:2], embedder=KeywordEmbedder())
        second = PolicyRetriever(chunks[2:], embedder=KeywordEmbedder())
        first_ids = {r.chunk_id for r in first.search("refund", k=10, mode="hybrid")}
        second_ids = {r.chunk_id for r in second.search("refund", k=10, mode="hybrid")}
        assert (first_ids, second_ids) == (
            {c.chunk_id for c in chunks[:2]},
            {c.chunk_id for c in chunks[2:]},
        )

    def test_no_chunks_raises(self):
        with pytest.raises(ValueError):
            PolicyRetriever([], embedder=KeywordEmbedder())


class TestSearchModes:
    """search(mode=...): "vector" (the default), "bm25" and "hybrid"."""

    QUERY = "claim window 7 days"

    def test_vector_mode_order_matches_vector_ranking(self, retriever):
        results = retriever.search(self.QUERY, k=5, mode="vector")
        assert [r.chunk_id for r in results] == retriever.vector_ranking(self.QUERY)[:5]

    def test_vector_mode_returns_at_most_k_results(self, retriever):
        assert len(retriever.search(self.QUERY, k=2, mode="vector")) <= 2

    def test_vector_mode_has_no_bm25_rank(self, retriever):
        results = retriever.search(self.QUERY, k=5, mode="vector")
        assert all(r.bm25_rank is None for r in results)

    def test_vector_mode_sets_vector_ranks_in_order(self, retriever):
        results = retriever.search(self.QUERY, k=3, mode="vector")
        assert [r.vector_rank for r in results] == [1, 2, 3]

    def test_vector_mode_scores_are_descending(self, retriever):
        scores = [r.score for r in retriever.search(self.QUERY, k=5, mode="vector")]
        assert scores == sorted(scores, reverse=True)

    def test_default_mode_is_vector(self, retriever):
        assert retriever.search(self.QUERY) == retriever.search(self.QUERY, mode="vector")

    def test_bm25_mode_order_matches_bm25_ranking(self, retriever):
        results = retriever.search(self.QUERY, k=5, mode="bm25")
        assert [r.chunk_id for r in results] == retriever.bm25_ranking(self.QUERY)[:5]

    def test_bm25_mode_has_bm25_rank_and_no_vector_rank(self, retriever):
        results = retriever.search(self.QUERY, k=3, mode="bm25")
        assert results
        assert all(r.vector_rank is None for r in results)
        assert [r.bm25_rank for r in results] == list(range(1, len(results) + 1))

    @pytest.mark.parametrize("mode", ["HYBRID", "", "semantic"])
    def test_invalid_mode_raises(self, retriever, mode):
        with pytest.raises(ValueError):
            retriever.search(self.QUERY, mode=mode)


class TestExactWordSearch:
    """A rare exact word is found by BM25 even when the vectors do not match."""

    def test_rrn_chunk_found_by_bm25(self, chunks):
        retriever = PolicyRetriever(chunks, embedder=RrnFarEmbedder())
        top = retriever.search("RRN", mode="hybrid")[0]
        # Vectors rank this chunk last (5th); BM25 ranks it 1st, and RRF puts it on top.
        assert (top.chunk_id, top.vector_rank, top.bm25_rank) == (RRN_ID, 5, 1)

    def test_vector_mode_does_not_use_bm25(self, chunks):
        retriever = PolicyRetriever(chunks, embedder=RrnFarEmbedder())
        ids = [r.chunk_id for r in retriever.search("RRN", k=4, mode="vector")]
        assert RRN_ID not in ids  # vectors rank it 5th, so the top 4 miss it

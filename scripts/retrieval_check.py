"""Retrieval check: how well do vector, BM25 and hybrid search find the right chunk?

Run from the project root:  python -m scripts.retrieval_check [--verbose | --experiment]
Uses the real embedding model (downloaded on first run). Writes no files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from services.agent.rag.chunker import load_policy_chunks
from services.agent.rag.retriever import FastEmbedEmbedder, PolicyRetriever

EVALS_DIR = Path(__file__).resolve().parents[1] / "evals" / "retrieval"
QUERIES_PATH = EVALS_DIR / "queries.yaml"
HELDOUT_PATH = EVALS_DIR / "heldout.yaml"
TOP_K = 4  # hit@4 and the hybrid list both use the top 4

# Hybrid settings compared by --experiment: (label, PolicyRetriever options).
EXPERIMENT_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("A: baseline 1:1", {}),
    ("B: stopwords 1:1", {"drop_stopwords": True}),
    ("C: vector x2", {"vector_weight": 2.0, "bm25_weight": 1.0}),
    ("D: stopwords + vector x2", {"drop_stopwords": True, "vector_weight": 2.0, "bm25_weight": 1.0}),
]


def load_queries(path: Path = QUERIES_PATH) -> list[dict[str, Any]]:
    """Read the query file. Raises ValueError if an entry is incomplete."""
    with open(path, encoding="utf-8") as handle:
        queries = yaml.safe_load(handle)
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"{path}: expected a non-empty list of queries")
    for entry in queries:
        expected = entry.get("expected") if isinstance(entry, dict) else None
        if not (isinstance(entry, dict) and entry.get("id") and entry.get("query") and expected):
            raise ValueError(f"{path}: each entry needs id, query and a non-empty expected list: {entry!r}")
    return queries


def check_expected_exist(queries: list[dict[str, Any]], known_ids: set[str]) -> None:
    """Raise ValueError naming every expected chunk id that does not exist."""
    missing = [
        f"{entry['id']}: {chunk_id}"
        for entry in queries
        for chunk_id in entry["expected"]
        if chunk_id not in known_ids
    ]
    if missing:
        raise ValueError("expected chunk ids not found in the policy docs:\n  " + "\n  ".join(missing))


def hit_at(ranking: list[str], expected: list[str], n: int) -> bool:
    """True if any expected chunk is in the first n results."""
    return any(chunk_id in expected for chunk_id in ranking[:n])


def reciprocal_rank(ranking: list[str], expected: list[str]) -> float:
    """1 / position of the first expected chunk, or 0 if none is in the list."""
    for position, chunk_id in enumerate(ranking, start=1):
        if chunk_id in expected:
            return 1.0 / position
    return 0.0


def score_method(rankings: list[list[str]], queries: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Return (hit@1, hit@4, MRR) over all queries."""
    total = len(queries)
    hit1 = sum(hit_at(r, q["expected"], 1) for r, q in zip(rankings, queries))
    hit4 = sum(hit_at(r, q["expected"], TOP_K) for r, q in zip(rankings, queries))
    mrr = sum(reciprocal_rank(r, q["expected"]) for r, q in zip(rankings, queries))
    return hit1 / total, hit4 / total, mrr / total


def first_rank(ranking: list[str], expected: list[str]) -> int | None:
    """1-based position of the first expected chunk, or None if it is not in the list."""
    for position, chunk_id in enumerate(ranking, start=1):
        if chunk_id in expected:
            return position
    return None


def print_verbose(retriever: PolicyRetriever, queries: list[dict[str, Any]]) -> None:
    """Print, for every query, where the first expected chunk ranks in each method."""
    for q in queries:
        vector = retriever.vector_ranking(q["query"])
        bm25 = retriever.bm25_ranking(q["query"])
        hybrid = [r.chunk_id for r in retriever.search(q["query"], k=10, mode="hybrid")]
        ranks = [first_rank(r, q["expected"]) for r in (vector, bm25, hybrid)]
        v_rank, b_rank, h_rank = (str(r) if r is not None else "-" for r in ranks)
        print(f"{q['id']} | vector rank: {v_rank} | bm25 rank: {b_rank} | hybrid rank: {h_rank}")
        print(f"    vector top 3: {', '.join(vector[:3]) or '-'}")
        print(f"    bm25 top 3:   {', '.join(bm25[:3]) or '-'}")


def print_table(title: str, rows: list[tuple[str, list[list[str]]]], queries: list[dict[str, Any]]) -> None:
    """Print one metrics table: a row of hit@1, hit@4 and MRR for each (label, rankings)."""
    print(title)
    print(f"{'config':<26} {'hit@1':>6} {'hit@4':>6} {'MRR':>6}")
    for label, rankings in rows:
        hit1, hit4, mrr = score_method(rankings, queries)
        print(f"{label:<26} {hit1:>6.2f} {hit4:>6.2f} {mrr:>6.2f}")
    print()


def run_experiment() -> None:
    """Compare hybrid configs A-D (plus vector-only) on tuning and held-out queries."""
    tuning = load_queries()
    heldout = load_queries(HELDOUT_PATH)
    chunks = load_policy_chunks()
    known_ids = {chunk.chunk_id for chunk in chunks}
    check_expected_exist(tuning, known_ids)
    check_expected_exist(heldout, known_ids)

    embedder = FastEmbedEmbedder()  # one shared embedder: the model loads once
    retrievers = [
        (label, PolicyRetriever(chunks, embedder=embedder, **options))
        for label, options in EXPERIMENT_CONFIGS
    ]

    def rows_for(queries: list[dict[str, Any]]) -> list[tuple[str, list[list[str]]]]:
        # Vector search ignores stopwords and weights, so any retriever gives the same list.
        rows = [("vector-only", [retrievers[0][1].vector_ranking(q["query"]) for q in queries])]
        for label, retriever in retrievers:
            hybrid = [
                [r.chunk_id for r in retriever.search(q["query"], k=TOP_K, mode="hybrid")]
                for q in queries
            ]
            rows.append((label, hybrid))
        return rows

    tuning_rows = rows_for(tuning)
    heldout_rows = rows_for(heldout)
    print_table(f"Tuning queries ({len(tuning)})", tuning_rows, tuning)
    print_table(f"Held-out queries ({len(heldout)})", heldout_rows, heldout)

    for label, rankings in heldout_rows[1:]:  # skip vector-only: misses are for hybrid configs
        misses = [
            (q, ranking)
            for q, ranking in zip(heldout, rankings)
            if not hit_at(ranking, q["expected"], TOP_K)
        ]
        if not misses:
            print(f"{label} | no held-out misses")
        for q, ranking in misses:
            print(f"{label} | {q['id']} | top {TOP_K}: {', '.join(ranking)}")


def main(argv: list[str] | None = None) -> None:
    """Run the check and print the metrics table and the hybrid misses."""
    parser = argparse.ArgumentParser(description="Check policy retrieval quality.")
    parser.add_argument("--verbose", action="store_true", help="also print per-query ranks")
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="compare hybrid configs (stopwords, weights) on tuning and held-out queries",
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help="score the held-out queries (evals/retrieval/heldout.yaml) instead of the tuning ones",
    )
    args = parser.parse_args(argv)

    if args.experiment:
        run_experiment()
        return

    queries = load_queries(HELDOUT_PATH if args.heldout else QUERIES_PATH)
    print(f"{'Held-out' if args.heldout else 'Tuning'} queries ({len(queries)})")
    chunks = load_policy_chunks()
    check_expected_exist(queries, {chunk.chunk_id for chunk in chunks})
    retriever = PolicyRetriever(chunks)

    rankings = {
        "vector": [retriever.vector_ranking(q["query"]) for q in queries],
        "bm25": [retriever.bm25_ranking(q["query"]) for q in queries],
        "hybrid": [
            [r.chunk_id for r in retriever.search(q["query"], k=TOP_K, mode="hybrid")]
            for q in queries
        ],
    }

    print(f"{'method':<8} {'hit@1':>6} {'hit@4':>6} {'MRR':>6}")
    for method, method_rankings in rankings.items():
        hit1, hit4, mrr = score_method(method_rankings, queries)
        print(f"{method:<8} {hit1:>6.2f} {hit4:>6.2f} {mrr:>6.2f}")

    misses = [
        (q, ranking)
        for q, ranking in zip(queries, rankings["hybrid"])
        if not hit_at(ranking, q["expected"], TOP_K)
    ]
    print()
    if not misses:
        print("Hybrid hit@4 missed no queries.")
    for q, ranking in misses:
        print(f"MISS {q['id']}: {q['query']}")
        print(f"  expected: {', '.join(q['expected'])}")
        print(f"  hybrid top {TOP_K}: {', '.join(ranking)}")

    if args.verbose:
        print()
        print_verbose(retriever, queries)


if __name__ == "__main__":
    main()

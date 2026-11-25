# Policy retrieval (M3)

## What was built
The six DemoMart policy documents are split into 41 chunks, one per `##` section (long sections are split on blank lines). Each chunk starts with `<title> - <section>` so the search can match the topic.

Two searches run over the chunks:
- **Vector search:** `BAAI/bge-small-en-v1.5` embeddings (FastEmbed) stored in an in-memory ChromaDB collection with cosine distance.
- **BM25:** a word-match index (`rank-bm25`).

Reciprocal Rank Fusion (RRF) can merge the two ranked lists into one. `PolicyRetriever.search(query, k=4, mode="vector")` supports both: `mode="vector"` (the default) or `mode="hybrid"`.

## How it was tested
- 15 **tuning** queries, used to try ideas.
- 10 **held-out** queries, kept aside to check the ideas on queries they were not tuned on.

Every query was labelled by hand with the policy section(s) that should answer it. A query counts as a hit if any of its labelled sections is found.

**These sets are small and were written by the project author, not by real customers.** Treat the numbers as a sanity check, not as proof.

## Results (25 queries pooled)
| Method | Right chunk in top 4 | Right chunk ranked first |
|---|---|---|
| Vector only | 24 / 25 | 16 / 25 |
| Hybrid (vector + BM25) | 22 / 25 | 19 / 25 |
| Hybrid, stopwords removed | 22 / 25 | 16 / 25 |
| Hybrid, vector weight 2 | 22 / 25 | 17 / 25 |

## Decision
The agent uses **vector-only search by default**. The agent reads the top 4 chunks, so what matters most is that the right chunk is somewhere in those 4. Vector-only missed it once; every hybrid version missed it three times. Hybrid put the right chunk first more often (19 vs 16), but that matters less when the agent sees all 4.

**Stopword removal was rejected** because it hurt the held-out queries.

Hybrid stays available (`mode="hybrid"`) so we can try it again later.

## Honest limits
- The corpus is small: 6 documents, 41 chunks.
- The query sets are small and were written by one person.
- The gap between vector-only and hybrid in the top 4 is 2 queries. That could easily be luck.
- BM25 may matter more on a larger corpus, or with exact codes (order ids, error codes, RRNs) that meaning-based search handles badly.
- Planned: add bootstrap confidence intervals to these results (see M7b).

## How to reproduce
From the project root, with the virtual environment active:

```
python -m scripts.retrieval_check --experiment
```

The first run downloads the embedding model. The plain `python -m scripts.retrieval_check` prints a table for the 15 tuning queries, and `--verbose` adds per-query ranks. The query files are `evals/retrieval/queries.yaml` and `evals/retrieval/heldout.yaml`.

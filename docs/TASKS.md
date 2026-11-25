# ReturnPilot – Tasks

Rule: work on one task at a time. Plan first, then implement. I run tests myself and paste only failures.

## M0 – Setup and learning
- [x] Project folder, venv, Git, CLAUDE.md, .gitignore, .env.example, README
- [x] docs/BRIEF.md, TASKS.md, SPEC.md, ARCHITECTURE.md
- [x] Learning spike: one throwaway script that calls a free LLM with a tool and prints the tool call

## M1 – Commerce API and database
- [x] PostgreSQL via Docker compose
- [x] SQLAlchemy models and Alembic migration (commerce schema)
- [x] Seed data for the 5 scenarios
- [x] Read endpoints: orders, shipments, payments, refunds
- [x] Write endpoints: refunds (idempotency key), retry, reshipments, courier tickets
- [x] API key check and admin reset

## M2 – Action Gateway (no LLM yet)
- [x] policy_config.yaml with limits
- [x] Rules: ownership, limits, refund cap, COD unpaid, duplicate charge, not-received window, retry rules, idempotency
- [x] Unit tests for every rule

## M3 – Policy RAG
- [x] Write policy documents
- [x] Chunking, FastEmbed embeddings, ChromaDB, BM25, rank fusion
- [x] Retrieval check on about 15 queries

## M4 – Agent (read-only)
- [ ] LLM provider factory (Groq, Gemini, Ollama) with retries and rate limiting
  - [x] M4-2 Part 1: Groq wrapper, rate limit, retries, call caps, LLM call records (Groq only; Gemini and Ollama not done)
- [x] Read-only tools (M4-1: six tools with the ownership gate)
- [ ] LangGraph: understand, clarify, investigate, retrieve policy, decide
- [ ] CLI chat to test

## M5 – Actions and safety
- [ ] Action tools through the Gateway
  - Note: write tools must run the ownership gate before POST /refunds/{id}/retry (the Commerce endpoint has no ownership check).
- [ ] Approval requests, audit log, idempotency
- [ ] Input guard and promise check
- [ ] Agent API endpoints

## M6 – Frontend
- [ ] React customer chat
- [ ] Ops approval console

## M7 – Evaluation
- [ ] Scenario format and about 41 scenarios
- [ ] Runner, graders, metrics, repeated runs
- [ ] Langfuse tracing
- [ ] Provider comparison and results page

## M7b – Injection and abuse detector (fine-tuned) — PLANNED, nothing here is built
Planned after M7. Details in SPEC section 11.
- [ ] a. Choose public prompt-injection datasets and check each licence; add our own examples from ReturnPilot's injection scenarios (including fake courier notes); never use real customer data
- [ ] b. Build 4 detectors on the same split: keyword rules, TF-IDF + logistic regression, a fine-tuned small transformer (PyTorch + Hugging Face, LoRA if needed, free GPU notebook), and an LLM judge via Groq
- [ ] c. Training discipline: fixed random seeds, a saved config file, a few settings tried, a train / validation / untouched test split; choose the decision threshold on the validation set by weighing missed attacks against wrongly blocked normal customers; report final numbers once on the test set
- [ ] d. Error analysis: list the attacks each detector misses and the normal messages it wrongly blocks, and what they have in common
- [ ] e. Statistical honesty: report bootstrap confidence intervals for the detector metrics and repeat runs with different seeds (mean and spread); also add confidence intervals to the existing retrieval results (25 tuning + 10 held-out queries)
- [ ] f. Efficiency: shrink the fine-tuned model (8-bit and/or ONNX) and measure latency (p50/p95) and memory on CPU against the full model
- [ ] g. Fundamentals notebook: notebooks/ml_basics_from_scratch.ipynb that builds logistic regression (and, if time allows, a tiny attention layer) from scratch in NumPy, to show understanding beyond library calls
- [ ] h. Write-up: docs/DETECTOR.md and a README results section: setup, baselines, results table, failures, honest limits, including if the simple baseline wins
- [ ] i. Plug in only the detector that wins on the measured trade-off, and only as an extra signal

## M8 – Ship
- [ ] Dockerise everything
- [ ] Choose a free deployment option and deploy
- [ ] README with measured results, architecture image, demo video

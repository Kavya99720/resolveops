# ReturnPilot – Tasks

Rule: work on one task at a time. Plan first, then implement. I run tests myself and paste only failures.

## M0 – Setup and learning
- [x] Project folder, venv, Git, CLAUDE.md, .gitignore, .env.example, README
- [x] docs/BRIEF.md, TASKS.md, SPEC.md, ARCHITECTURE.md
- [x] Learning spike: one throwaway script that calls a free LLM with a tool and prints the tool call

## M1 – Commerce API and database
- [ ] PostgreSQL via Docker compose
- [ ] SQLAlchemy models and Alembic migration (commerce schema)
- [ ] Seed data for the 5 scenarios
- [ ] Read endpoints: orders, shipments, payments, refunds
- [ ] Write endpoints: refunds (idempotency key), retry, reshipments, courier tickets
- [ ] API key check and admin reset

## M2 – Action Gateway (no LLM yet)
- [ ] policy_config.yaml with limits
- [ ] Rules: ownership, limits, refund cap, COD unpaid, duplicate charge, not-received window, retry rules, idempotency
- [ ] Unit tests for every rule

## M3 – Policy RAG
- [ ] Write policy documents
- [ ] Chunking, FastEmbed embeddings, ChromaDB, BM25, rank fusion
- [ ] Retrieval check on about 15 queries

## M4 – Agent (read-only)
- [ ] LLM provider factory (Groq, Gemini, Ollama) with retries and rate limiting
- [ ] Read-only tools
- [ ] LangGraph: understand, clarify, investigate, retrieve policy, decide
- [ ] CLI chat to test

## M5 – Actions and safety
- [ ] Action tools through the Gateway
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

## M8 – Ship
- [ ] Dockerise everything
- [ ] Choose a free deployment option and deploy
- [ ] README with measured results, architecture image, demo video

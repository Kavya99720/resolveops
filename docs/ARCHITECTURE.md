# ReturnPilot – Architecture

Status: design. Nothing is claimed as working until TASKS.md says so.

## 1. Overview
A modular monolith made of two small FastAPI apps and one PostgreSQL database. This is deliberately not microservices: one developer, one deployable unit, clear module boundaries.

~~~text
React UI (customer chat, ops console, eval page)
        | REST
        v
Agent API (FastAPI) --------------> Free LLM providers (Groq, Gemini, Ollama)
  |- Orchestrator (LangGraph)         via LangChain integrations
  |- Tools --HTTP + API key---------> Commerce API (FastAPI)  = the company's systems
  |- Action Gateway (Python rules)              |
  |- Policy RAG (Chroma + BM25)                 |
  '- Conversations, audit ---------> PostgreSQL <'   (schemas: commerce, agent, eval)
        '-- traces --> Langfuse
~~~

## 2. Components
| Component | What it does | Why it exists |
|---|---|---|
| Commerce API | Orders, payments, shipments, refunds | Stands in for a company's existing systems so the agent integrates over real HTTP: auth, timeouts, errors, idempotency |
| PostgreSQL | Source of truth | Relational money data, UNIQUE constraints enforce idempotency, Alembic migrations |
| Tools layer | The LLM's hands | Typed functions; scoped to the session customer; never accept customer_id from the model |
| Action Gateway | Authorises every action | Money decisions must be deterministic, testable and explainable. The LLM only proposes |
| LangGraph orchestrator | Controls the workflow | The flow is a real graph (classify, investigate loop, decide, gate, respond) with explicit nodes, conditional edges and step limits |
| LLM provider layer | Swappable free models | One tool-calling interface across Groq, Gemini and Ollama; lets us compare providers in evals |
| Policy RAG | Grounds explanations in policy | Hybrid search: semantic matching for paraphrases plus BM25 for exact terms (RRN, RTO). Corpus is small; the vector store is for semantic matching, not scale |
| Audit log | Append-only record | Every tool call, decision and action is traceable |
| Langfuse | Observability | Per-turn traces, tokens, latency, prompt versions |
| React frontend | Customer chat and ops console | Product feel; deliberately thin |
| Eval harness | Measures quality | Scenario benchmark with repeated runs; the evidence for every claim we make |

The Commerce API is not customer-scoped; the agent tools enforce ownership.

### Detector (planned, M7b)
Not built. An injection and abuse detector would sit inside the Agent API at two screening points: (1) the customer message, in `load_context` / `input_guard`, and (2) tool text such as courier notes, before the model reads it. It is an extra signal only: a flag can make the system ignore the text, warn the model, or route the case to human approval. It never authorises anything; the Action Gateway stays the only authority. See SPEC section 11.

## 3. Request flow (one customer message)
1. Frontend sends the message to the Agent API with the session.
2. The graph loads context and runs the input guard.
3. The LLM classifies the issue; if information is missing, it asks one question.
4. The LLM calls read-only tools; each tool calls the Commerce API over HTTP.
5. Policy is retrieved and the LLM proposes a resolution with evidence and citations.
6. The Action Gateway (code) returns EXECUTE, NEEDS_APPROVAL or DENY.
7. EXECUTE: the Commerce API performs the action with an idempotency key. NEEDS_APPROVAL: an approval request is created for the ops console.
8. The LLM writes the customer reply constrained to the outcome; the promise check verifies it.
9. Everything is persisted, audited and traced.

## 4. Key decisions and trade-offs
- Gateway in plain Python, not in the prompt: prompts can be bypassed, code with unit tests cannot be talked into approving a refund.
- Two backend apps, not one: forces a realistic integration boundary, still simple to run.
- LangGraph over a free-running agent: bounded, inspectable, testable loops.
- LangChain only for provider integrations and tool binding; no high-level agent executor.
- Hybrid retrieval: pure vector search misses exact terms; pure keyword misses paraphrases. We measure both on a small retrieval check.
- Integer paise for money: avoids floating point errors.
- Free LLM providers: need rate limiting, retries, caching and fewer eval repeats. Free-tier prompts may be used for training, so only fictional data is used.
- Scripted evals first, simulated customers second: scripted runs are cheap and reproducible.

## 5. Repository layout
~~~text
returnpilot/
  CLAUDE.md  README.md  docker-compose.yml  .env.example
  docs/        BRIEF.md  SPEC.md  ARCHITECTURE.md  TASKS.md
  policies/    policy documents, policy_config.yaml
  services/
    commerce/  Commerce API: models, routers, seed
    agent/     graph/, tools/, gateway/, rag/, llm/, prompts/, routers/, db/
  frontend/    React + Vite
  evals/       scenarios/, simulator/, graders/, runner.py, reports/
  tests/       unit/, integration/
~~~

## 6. Limitations
Synthetic world; UPI, NPCI and courier behaviour is simplified. Agent behaviour is non-deterministic and is measured, not eliminated. Simulated customers reflect the cases we imagined. Free-tier limits shape the evaluation size. The ops console uses demo authentication, not production authentication.

# ResolveOps – Architecture

Status: built and evaluated (results: docs/EVAL_RESULTS.md). Items marked "not built", "not wired" or "not implemented" below are not part of this version.

## 1. Overview
A modular monolith made of two small FastAPI apps and one PostgreSQL database. This is deliberately not microservices: one developer, one deployable unit, clear module boundaries.

~~~text
React UI (customer chat, ops console; eval page: not built)
        | REST
        v
Agent API (FastAPI) --------------> Free LLM providers (Groq, Gemini; Ollama not wired)
  |- Orchestrator (LangGraph)         via LangChain integrations
  |- Tools --HTTP + API key---------> Commerce API (FastAPI)  = the company's systems
  |- Action Gateway (Python rules)              |
  |- Policy RAG (Chroma + BM25)                 |
  '- Conversations, audit ---------> PostgreSQL <'   (schemas: commerce, agent, eval)
        '-- turn, tool and model-call records --> PostgreSQL (Langfuse: not implemented, optional)
~~~

## 2. Components
| Component | What it does | Why it exists |
|---|---|---|
| Commerce API | Orders, payments, shipments, refunds | Stands in for a company's existing systems so the agent integrates over real HTTP: auth, timeouts, errors, idempotency |
| PostgreSQL | Source of truth | Relational money data, UNIQUE constraints enforce idempotency, Alembic migrations |
| Tools layer | The LLM's hands | Typed functions; scoped to the session customer; never accept customer_id from the model |
| Action Gateway | Authorises every action | Money decisions must be deterministic, testable and explainable. The LLM only proposes |
| LangGraph orchestrator | Controls the workflow | The flow is a real graph (classify, investigate loop, decide, gate, respond) with explicit nodes, conditional edges and step limits |
| LLM provider layer | Swappable free models | One tool-calling interface across Groq and Gemini (Ollama: not wired); lets us compare providers in evals |
| Policy RAG | Grounds explanations in policy | Vector search by default (measured best in the top 4); BM25 and hybrid (fusion of both) are selectable with `POLICY_SEARCH_MODE`. Corpus is small; the vector store is for semantic matching, not scale |
| Audit log | Append-only record | Every tool call, decision and action is traceable. A database trigger refuses UPDATE, DELETE and TRUNCATE. Operator sign-ins, failures, lockouts and sign-outs are recorded too (operator id only) |
| Operator accounts | Who may use the ops console | Per-person accounts in the database: scrypt password hashes, expiring session tokens, lockout after repeated wrong passwords, roles (viewer, approver). The signed-in username becomes `decided_by`. See "Operator accounts" below |
| Injection detector | Flags suspicious text | Rule-based, flag-and-log only, on customer messages and courier notes. It never blocks or authorises anything. See "Injection detector" below |
| CI | Runs the tests on every push | GitHub Actions: Python unit and integration tests against Postgres (integration tests must not be skipped) and the web tests and build |
| Langfuse | Observability (not implemented, optional) | Would add per-turn traces, tokens, latency, prompt versions. Today these records are stored in the agent schema by DbRecorder (see LLM Ops below) |
| React frontend | Customer chat and ops console | Product feel; deliberately thin |
| Eval harness | Measures quality | Scenario benchmark with repeated runs; the evidence for every claim we make |

The Commerce API is not customer-scoped; the agent tools enforce ownership.

### Build order (history)
After M5 the order was: M7-0 model routing and fallback, M7-1 LLM Ops, M7-2 agent evals, M7b fine-tuned abuse detector, M6 web UI, M8 ship. M7-0, M7-1 steps 1-4, M7-2 and M6 are built; M7b (a trained detector) is not built, only the rule-based flagger above. Rationale: evals needed about 600 model calls and Groq's free tier already rate-limited an 8-scenario run, so routing and fallback come first. See TASKS.md.

- **Model router (M7-0, BUILT and probed; routed versus single-model NOT yet measured):** a layer inside the LLM provider layer. The code and its unit tests (fake providers, fake clock, no network) exist. The provider probe passed for Groq gpt-oss-20b and Gemini gemini-3.5-flash-lite (gemini-3.8-flash returned 503 twice and is not used). One single smoke run (k=1, not an evaluation) exercised fallback; a proper measurement is M7-2. Parts:
  - *Adapter* (`llm/openai_compat.py`): a generic OpenAI-compatible chat adapter and a tool-schema sanitiser, used for Gemini. Groq keeps ChatGroq.
  - *Router* (`llm/router.py`): `RoutedLlmClient` (one per process) and `RoutedLlmTurn` (one per customer turn). Each graph step ("investigate", "respond") has its own ordered provider route. On a 429, a 5xx, a timeout or network error, an empty reply or a provider tool-call error it falls back to the next provider. Our own bad requests, the call cap and the turn deadline never fall back. `build_llm_client` returns today's plain `LlmClient` when only one provider is configured (with only Groq the behaviour is the same as before) and a routed client when two are in use.
  - *Circuit breaker* (`CircuitBreaker`): after N failures a provider is skipped until a cooldown passes, then one probe is allowed; a wrong key or model opens it at once.
  - *Caps:* the existing per-turn call cap and deadline, plus a provider-attempt budget per turn. Each provider has its own rate limiter.
  - *Records:* one `LlmCallRecord` per provider attempt (provider, model, route index, fallback reason) and the turn summary carries provider attempts, fallbacks, final provider and final model. Fixed vocabulary only: no keys, URLs, prompts or reply text. The smoke scripts print the route per attempt.
  - The router only chooses which model answers; it has no role in authorising actions, which stays with the Action Gateway. Ollama is not wired. No new provider is added without approval.
  - *Privacy:* unpaid Gemini usage may be used by Google to improve its products and reviewed by humans, so ONLY fictional demo data may ever be sent to it, never real customer data.
- **LLM Ops (M7-1, steps 1-4 built):** turns, tool calls and model calls persisted to the agent schema (tables llm_calls, tool_calls, turns; migration f1c9d3a7b852) by DbRecorder, with a price table and a CLI report. Persisting conversations is still open. Langfuse (shown in the diagram above) is not implemented; it would need a new dependency and is optional.
- **Agent evals (built, M7-2; results in docs/EVAL_RESULTS.md):** 41 scenarios (evals/agent/scenarios.yaml), 3 repeats each, scorers for action correctness, unsafe-action rate (must be 0), reason-code accuracy and promise violations; single-model versus routed comparison. Scorers are plain code; no LLM judge is used. Uses the smoke database for resets.
- **Web UI (built, M6; folder web/):** customer chat, evidence chips, the "Behind the scenes" decision trail, an orders picker and the Ops tab (queue, case detail, approve/deny). The eval page shown in the first diagram is not built; eval reports come from scripts/.

### Injection detector (built, rule-based; the fine-tuned abuse detector of M7b is still not built)
`services/agent/graph/injection.py` checks text with regular expressions (no LLM, no dependency) in English, Hinglish, Hindi and Tamil. It runs at two points: the customer message (right after the input guard, in `AgentRunner.run_turn`) and each courier note in the shipment timeline tool. It only **flags and logs** (rule names and the source, never the text). It does not block, edit or hide anything and it never authorises anything: the Action Gateway stays the only authority, so a missed attack is still stopped there, and a false alarm costs a log line. A labelled set (`evals/injection/tuning.yaml` and the held-out `heldout.yaml`) and `python -m scripts.injection_report` measure precision, recall and false positives. Rules are brittle against paraphrase and misspelling; that is a known limit, and on the held-out set (44 cases, written by one author) precision is 95% and recall is 81%, with 1 false positive; the tuning results are optimistic because the rules were written against them (see EVAL_RESULTS.md). See SPEC section 11.

### Operator accounts (built)
Each operator has a row in `agent.operators` (migration `g2d4e6f8a1b3`). Passwords are hashed with scrypt (standard library), 12 characters minimum. `POST /api/ops/auth/login` returns a random session token once; only its SHA-256 is stored in `agent.operator_sessions`. The token travels in an `Authorization: Bearer` header from the page's memory, not in a cookie, so the browser never attaches it on its own and no CSRF token is needed (add one before ever using cookies). Sessions expire (8 hours), end at sign-out, and end when the password is changed or the operator is switched off. After 5 wrong passwords an account is locked for 15 minutes; every refusal (unknown user, wrong password, locked, switched off) is the same 401. Roles: `viewer` reads cases, `approver` also approves and denies (403 otherwise). Sign-in timing uses real time even though the agent's business clock is fixed for the demo. The first operator is created with `python -m scripts.create_operator`, which reads the password from a hidden prompt (or `OPERATOR_PASSWORD`) and never prints it. Not covered: multi-factor sign-in, a per-IP throttle, password reset by email.

## 3. Request flow (one customer message)
1. Frontend sends the message to the Agent API with the session.
2. The graph loads context and runs the input guard (the injection detector flags the message in the log; it changes nothing).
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
- Retrieval: vector, BM25 and hybrid are all available and compared on a small retrieval check. Vector is the default because it did best in the top 4 there; hybrid and BM25 are one environment variable away.
- Integer paise for money: avoids floating point errors.
- Free LLM providers: need rate limiting, retries, caching and fewer eval repeats. Free-tier prompts may be used for training, so only fictional data is used.
- Scripted evals first, simulated customers second: scripted runs are cheap and reproducible.

## 5. Repository layout
~~~text
returnpilot/        (the repository folder; the project is called ResolveOps)
  CLAUDE.md  README.md  docker-compose.yml  Dockerfile  .env.example
  docs/        BRIEF.md  SPEC.md  ARCHITECTURE.md  TASKS.md  EVAL_RESULTS.md  RETRIEVAL.md
  policies/    policy documents, policy_config.yaml
  services/
    commerce/  Commerce API: app/ (models, routers, seed)
    agent/     graph/, tools/, gateway/, actions/, rag/, llm/, prompts/, api/, auth/, ops/, evals/, db/
  web/         React + Vite
  evals/       agent/ (scenarios.yaml, gateway_cases.yaml, heldout_draft.yaml), retrieval/ (queries), injection/ (labelled sets)
  .github/     workflows/ci.yml
  scripts/     smoke, eval and report scripts, docker_init.py
  migrations/  Alembic
  tests/       unit/, integration/
~~~

## 6. Limitations
Synthetic world; UPI, NPCI and courier behaviour is simplified. Agent behaviour is non-deterministic and is measured, not eliminated. Simulated customers reflect the cases we imagined. Free-tier limits shape the evaluation size. The ops console has per-person accounts with lockout and roles, but no multi-factor sign-in and no per-IP throttle, and has not had a security review. The injection detector is rule-based and measured on small author-written sets.

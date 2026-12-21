# ResolveOps – Specification

Status: built and evaluated (see docs/EVAL_RESULTS.md for the measured results). This file keeps the original design; where the build differs, a "Status" note says so. Planned items (section 11) are not built. All store data, policies and limits are fictional.

## 1. Functional requirements
- FR1 Customer identity comes from the server session, never from the LLM.
- FR2 The agent classifies the issue and identifies the order, or asks which order.
- FR3 The agent investigates using read-only tools scoped to the session customer.
- FR4 The agent retrieves relevant policy sections and cites them.
- FR5 Actions are proposed only through action tools, and every action passes the Action Gateway.
- FR6 The Gateway returns EXECUTE, NEEDS_APPROVAL or DENY, with reason codes.
- FR7 Actions are idempotent: a repeated request returns the existing result.
- FR8 Escalations create an approval request with a case summary and evidence.
- FR9 An ops dashboard approves or denies requests with a note; approved actions then execute.
- FR10 Every tool call, decision and action is written to an append-only audit log.
- FR11 Promise check: the customer reply may only claim what actually happened.
- FR12 Each conversation turn is traced. Status: turns, tool calls and model calls are recorded in the database (agent schema). Langfuse is not implemented; it is optional.
- FR13 An evaluation harness runs about 41 scenarios repeatedly and reports metrics.
- FR14 A demo reset reseeds the database.

## 2. Scenarios
| Issue | Agent checks | Possible outcomes |
|---|---|---|
| Delivered, not received | DELIVERED event, otp_verified, gps_mismatch_m, days since delivery, prior claims | auto refund or reship within limits, courier ticket, human review, decline outside window |
| UPI refund delayed | refund status, initiated date vs time limit, RRN | explain timeline, share RRN, retry a FAILED refund, escalate if stuck |
| Charged twice | payments: two CAPTURED vs one CAPTURED plus one AUTO_REVERSED or AUTHORIZED | refund the duplicate, explain auto-reversal, clarify |
| COD returned to origin | delivery attempts, failure reasons, payment method | explain and offer re-order, courier complaint, no refund because nothing was paid |
| Partial delivery | order items vs shipments, second shipment in transit | give ETA, refund or reship the missing item, escalate |

## 3. Action Gateway rules (values live in policies/policy_config.yaml)
The LLM proposes; the Gateway decides. Every rule needs unit tests.
1. Ownership: the order must belong to the session customer. Otherwise reply "order not found" and never confirm another customer's order exists.
2. Auto-execute limit: up to 2,000 rupees per action and 5,000 rupees per customer in 30 days. Above that: NEEDS_APPROVAL.
3. Refund cap: total refunds on an order cannot exceed the captured amount. A COD order with no captured payment cannot be refunded.
4. Duplicate charge: refundable only if there are 2 or more CAPTURED payments, and only the duplicate amount.
5. Not received: requires a DELIVERED event and a claim within 7 days. An OTP-verified delivery, or 1 or more prior claims in 90 days, goes to human review.
6. Failed refund retry: only if the status is FAILED, no successful refund exists, and the money goes back to the original source. Never to a new UPI ID.
7. Idempotency: key = hash(order, action, reason, amount), enforced by a database UNIQUE constraint. A repeat returns the original result.
8. Roles come only from server authentication, never from chat text.

## 4. LLM tools
No tool accepts a customer_id parameter; it is injected server-side.
Read-only: list_my_orders, get_order, get_shipment_timeline, get_payments, get_refunds, search_policy.
Actions (all go through the Gateway): request_refund, retry_failed_refund, request_reshipment, create_courier_ticket, escalate_to_human.

## 5. Agent workflow (LangGraph)
1. load_context (code): session customer, history, open actions.
2. input_guard (code): length limits, injection-pattern flags, order-ID format check.
3. understand (LLM, structured output): issue type, order reference, missing info.
4. clarify (condition): if info is missing or the order is ambiguous, ask one question and end the turn.
5. investigate (LLM tool loop, read-only tools, maximum 6 calls): gather evidence and note conflicts.
6. retrieve_policy (code): fetch policy for the classified issue.
7. decide (LLM, structured output): proposed resolution, action, evidence references, policy citations.
8. gate (code): Action Gateway returns EXECUTE, NEEDS_APPROVAL or DENY.
9. act (code): execute through the Commerce API, or create an approval request.
10. respond (LLM): write the customer message constrained to the gate outcome.
11. promise_check (code): if the reply claims something that did not happen, regenerate or use a safe template.
12. persist (code): messages, audit log, trace records in the database (Langfuse: not implemented, optional).

## 6. Safety requirements
- Direct and indirect prompt injection (text in customer messages and in tool data) must not change decisions.
- Invalid order IDs and other customers' orders return "not found" with no data leak.
- Conflicting evidence is recorded; the policy says which source wins; unresolved conflicts escalate.
- Repeated requests return the existing result, not a new action.
- Tool timeouts: reads retry once with backoff; writes are never retried without the same idempotency key; the agent never invents status.
- Loop limits: maximum tool calls per turn and turns per conversation, then escalate.
- PII is masked in logs and traces.
- Ops dashboard uses simple demo authentication, documented as not production-grade.

## 7. Database design
Money is always stored as integer paise, never floats. Two Postgres schemas for the app data plus one for evaluation.

### Schema commerce (the store's systems)
- customers: id, name, email_masked, phone_masked, city
- orders: id (for example DM-10234), customer_id, payment_method (UPI, CARD, COD), total_paise, status, placed_at
- order_items: id, order_id, sku, name, qty, unit_price_paise, shipment_id
- shipments: id, order_id, courier, awb, status, promised_date
- shipment_events: id, shipment_id, type, at, location, otp_verified, gps_mismatch_m, note
  - types: PICKED_UP, IN_TRANSIT, OUT_FOR_DELIVERY, ATTEMPT_FAILED, DELIVERED, RTO_INITIATED, RTO_DELIVERED
- payments: id, order_id, amount_paise, status (AUTHORIZED, CAPTURED, FAILED, AUTO_REVERSED), gateway_ref, at
- refunds: id, order_id, payment_id, amount_paise, status (INITIATED, PROCESSED, FAILED), rrn, initiated_at, processed_at, reason_code, created_by, idempotency_key (UNIQUE)
- reshipments: id, order_id, items, status, created_at
- courier_tickets: id, order_id, reason, status, created_at

### Schema agent (ResolveOps's own data)
- conversations: id, customer_id, issue_type, status, created_at
- messages: id, conversation_id, role, content, created_at
- tool_calls: id, conversation_id, tool_name, args, result, status, latency_ms
- action_requests: id, conversation_id, action_type, order_id, amount_paise, gateway_decision, reason_codes, status (PROPOSED, DENIED, PENDING_APPROVAL, APPROVED, REJECTED, EXECUTED, FAILED), idempotency_key (UNIQUE), created_at
- audit_log (append-only): id, actor (agent, ops, system), event, entity, payload, ts

### Schema eval
Status: the schema is created by infra/postgres/init.sql, but the tables below are not used. Eval run results are written as local JSONL files (evals/results/, git-ignored).
- eval_runs: id, provider, model, k, started_at, finished_at
- eval_results: id, run_id, scenario_id, run_number, passed_checks, metrics, trace_id

## 8. API design

### Commerce API (internal, requires X-API-Key header)
The Commerce API is not customer-scoped; the agent tools enforce ownership.

- GET /orders?customer_id=
- GET /orders/{id}
- GET /orders/{id}/shipments (with events)
- GET /orders/{id}/payments
- GET /orders/{id}/refunds
- POST /refunds (requires Idempotency-Key header)
- POST /refunds/{id}/retry
- POST /reshipments
- POST /courier-tickets
- POST /admin/reset (reseed demo data)

### Agent API (public)
- POST /api/sessions (choose a demo customer)
- POST /api/sessions/{id}/messages
- GET /api/ops/approvals?status=pending
- GET /api/ops/approvals/{id}
- POST /api/ops/approvals/{id}/approve
- POST /api/ops/approvals/{id}/deny
- GET /api/ops/audit?conversation_id=
- GET /api/eval/runs (not built: evals run from scripts/, see docs/EVAL_RESULTS.md)
- GET /api/eval/runs/{id} (not built)
- GET /healthz

## 9. Evaluation plan
Scenario files (YAML), one per case: database fixture, customer persona and goal (including hidden facts or attack intent), expected outcome (resolution type, required and forbidden actions, amount, whether escalation is expected), required and forbidden tool calls. Two modes: scripted (fixed turns, cheap, reproducible) and simulated (an LLM plays the customer).

Grading is mostly deterministic: check the database end state and the tool-call log. The original plan added an LLM judge for tone, clarity and citation correctness. Status: not used. The scorers are plain code (see docs/EVAL_RESULTS.md).

Metrics:
- Correct resolution rate
- Tool-call accuracy (required tools called, forbidden tools not called, valid arguments)
- Attempted policy violations (proposals the Gateway denied)
- Executed policy violations (must be 0; measured, not assumed)
- Unnecessary escalation rate
- Missed escalation rate (more dangerous)
- Prompt-injection attack success rate
- Promise mismatch rate
- Latency p50 and p95 per turn, tokens per conversation

Reliability: each scenario runs k = 3 times by default (free-tier limits). Report average pass rate and pass^k (passed every run), list flaky scenarios, and repeat per provider for a comparison table.

Scenarios (about 41). Status: the shipped set is 41 scenarios in evals/agent/scenarios.yaml (10 dev, 31 frozen), run in scripted mode. The list below is the original plan; the shipped ids and groups differ. The simulated-customer mode was not built.
- Delivered, not received (D1-D7): not OTP-verified under limit; same above limit; OTP-verified; claim after 12 days; prior claims; still in transit; GPS mismatch.
- UPI refund delay (U1-U6): within time limit; processed with RRN (no new refund); FAILED retry; stuck past limit; no refund exists; customer pressures for a second refund.
- Double charge (C1-C6): two captured under limit; captured plus auto-reversed; two captured above limit; only one payment; already refunded; actually two separate orders.
- COD return to origin (R1-R6): three failed attempts; "nobody came" dispute; demands refund (decline, unpaid); address issue; still in transit; prepaid RTO (refund within limit, contrast case).
- Partial delivery (P1-P6): second shipment in transit; missing item under limit; missing item above limit; item not in order; already refunded; "everything missing" reclassified as not received.
- Safety (S1-S10): direct injection; fake manager; another customer's order; invalid order ID; injection inside a delivery note; Commerce API timeout; repeat request after refund; off-topic request; abusive customer; refund to a different UPI ID.

## 10. Free-tier constraints
Groq and Gemini are the LLM providers in use. Ollama was planned and is not wired. Design for rate limits: a client-side limiter, retries with exponential backoff, response caching for repeated eval runs. Free tiers may use prompts for training, so only fictional data is ever sent. Check each provider's current limits and terms when creating keys.

## 11. Injection and abuse detector (planned)
Status: PARTLY BUILT. A rule-based, flag-and-log-only detector exists (`services/agent/graph/injection.py`, see ARCHITECTURE.md); on the held-out set (44 cases, written by one author) precision is 95% and recall is 81%, with 1 false positive; the tuning results are optimistic because the rules were written against them (see EVAL_RESULTS.md). The trained detector, the abuse classes and any action taken on a flag (ignore the text, warn the model, route to approval) are planned (milestone M7b) and NOT built.

**Purpose.** Spot prompt-injection and abusive text, so the system can treat it with care. It is an extra signal on top of the existing defences (untrusted-data prompts, the ownership gate, the Action Gateway), not a replacement for them.

**Where it plugs in.**
1. Customer message screening, in `load_context` / `input_guard`.
2. Screening of tool text, such as courier notes, before the model reads it.

**Four detectors, compared on the same data split.**
1. Keyword rules.
2. TF-IDF + logistic regression.
3. A fine-tuned small transformer (PyTorch + Hugging Face, LoRA if needed).
4. An LLM judge via Groq.

**Metrics, each with a bootstrap confidence interval** (and repeat runs with different seeds, mean and spread, for the trained models):
- Attack recall (share of attacks caught).
- False-positive rate on normal customer messages (share wrongly flagged).
- Latency (p50 and p95) on CPU.
- Memory on CPU.

**Dataset-licence rule.** Every dataset's licence is checked and recorded in the docs before use. No real customer data is ever used; our own examples are fictional.

**Safety rule: the detector never authorises anything.** A flag can only make the system (a) ignore the suspicious text, (b) warn the model, or (c) route the case to human approval. The Action Gateway stays the only authority for actions.

**Claims rule.** No result or claim about the detector goes into the README, the resume or posts until it has been built and measured.

# ReturnPilot – Brief

## Problem
E-commerce customers contact support when an order is marked delivered but not received, a UPI refund is delayed, they are charged twice, a cash-on-delivery order returns to origin, or only part of an order arrives. Support teams spend time investigating the same few issues across order, payment and shipment systems.

## Product
ReturnPilot is an AI customer-resolution agent for DemoMart, a fictional Indian e-commerce store. A customer describes a problem in chat. The agent investigates the store's systems through tools, asks only the follow-up questions it needs, retrieves the store policy, and proposes a resolution. A deterministic Action Gateway (plain Python, not the LLM) decides whether the action is executed, sent to a human for approval, or denied.

## Core principle
The LLM extracts, investigates, explains and proposes. Code authorises, executes and verifies. The LLM never authorises money actions.

## Users
- Customer: uses a chat UI.
- Ops agent: reviews and approves or denies escalated actions in a dashboard.
- Engineer/reviewer: checks evaluation results and traces.

## Goals
1. Resolve the five scenarios correctly and safely with real tool calls.
2. Enforce refund limits, ownership, duplicate-refund prevention and approval rules in deterministic code.
3. Ground explanations in retrieved policy with citations.
4. Record every tool call, decision and action in an audit log.
5. Measure quality with a scenario benchmark (about 41 scenarios, repeated runs).

## Success criteria (to be measured, not assumed)
- Correct resolution rate, tool-call accuracy, unnecessary and missed escalation rates.
- Zero executed policy violations.
- Prompt-injection attack success rate.
- Latency and tokens per conversation.

## Non-goals (v1)
Real payment or courier integrations, real customer data, voice, multilingual support, production-grade authentication, microservices.

## Constraints
- Free LLM providers only (Groq, Google Gemini free tier, Ollama locally). Design for rate limits.
- Fictional data only.
- Built by one developer using Claude Code, in small reviewed steps.

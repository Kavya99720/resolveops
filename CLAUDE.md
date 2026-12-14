# ReturnPilot – instructions for Claude Code

## Project
AI customer-resolution agent for a fictional Indian e-commerce store (DemoMart). The agent investigates orders, payments and shipments through tools, retrieves store policy (RAG), and proposes actions. A deterministic Action Gateway (plain Python) authorises every money action. Detailed docs will live in docs/ (BRIEF.md, SPEC.md, ARCHITECTURE.md, TASKS.md).

## Stack
Python 3.13, FastAPI, Pydantic, PostgreSQL + SQLAlchemy + Alembic, LangGraph + LangChain (free LLMs only: Groq, Gemini, Ollama), ChromaDB + BM25, FastEmbed, Langfuse, React + Vite, Docker. OS: Windows, PowerShell.

## Hard rules
- The LLM never authorises money actions. Gateway code decides.
- Money is always integer paise.
- Tools never accept customer_id from the LLM; it comes from the server session.
- Never read, print or commit .env.
- No new dependencies without asking me first.
- Fictional data only.
- Never add Co-Authored-By, Claude-Session or any other attribution trailer or AI-credit line to commit messages or pull request text.
- Never commit unless I ask. I commit and run the tests myself.

## How we work
- I am learning. Keep tasks small. Show a plan first and wait for my approval.
- Do NOT run tests, servers or docker unless I explicitly ask. I run them and paste only failures.
- When I paste a failure, fix only that. Do not touch unrelated files.
- Do not explore the whole repo. Read only the files I mention.
- After each task: list files changed, explain in simple words, then stop.
- Never claim something works unless I confirmed it ran.

## Commands (I run these myself)
- Activate env: .venv\Scripts\Activate.ps1
- Tests: pytest -q --tb=short

## Code style
Type hints, small functions, docstrings on public functions, ruff formatting.

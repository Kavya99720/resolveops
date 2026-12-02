"""Check that each configured LLM provider accepts one real propose_action tool call (M7-0 task 5).

    python -m scripts.provider_probe

Run it from the project root with the virtual environment active. It reads the same settings as
the app (services/agent/settings.py) and sends exactly ONE request per configured provider,
through our own provider layer: ChatGroq for Groq, the OpenAICompatChat adapter (with the tool
schema sanitiser) for Gemini. No router, no fallback, no retries, a 30 second timeout.

The prompt is fictional. PRIVACY: unpaid Gemini usage may be used by Google to improve its
products, so never change this prompt to contain real customer data.

One line per provider, nothing else:

    groq   openai/gpt-oss-20b  PASS  812 ms
    gemini gemini-model        FAIL  143 ms  ProviderHttpError status=400
    gemini -                   SKIP  no key

PASS means: the reply held a tool call named propose_action, its arguments were a JSON object,
and ProposeActionArgs accepted them. Exit code 0 if no provider FAILed, otherwise 1.

It NEVER prints keys, headers, URLs, request or response bodies, model text or exception
messages: only the provider name, the model name, the verdict, the time and, for a FAIL, the
exception class name and the HTTP status code when there is one.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from services.agent.llm.groq_client import ChatModel, tool_schemas
from services.agent.llm.router import _llm_settings, default_model_factory
from services.agent.settings import (
    PROVIDER_NAMES,
    LlmSettings,
    ProviderSpec,
    RouteSettings,
    load_route_settings,
)
from services.agent.tools.read_tools import TOOL_SPECS, ProposeActionArgs

PROBE_PROMPT = "Customer says order DM-20001 arrived damaged, please propose a refund"  # fictional
PROBE_TIMEOUT_S = 30.0
TOOL_NAME = "propose_action"

ModelFactory = Callable[[ProviderSpec, LlmSettings], ChatModel]


@dataclass(frozen=True)
class ProbeResult:
    """The outcome for one provider. Only fixed, non-secret fields."""

    provider: str
    model: str
    verdict: str  # PASS | FAIL | SKIP
    elapsed_ms: int = 0
    error_class: str | None = None  # a class name, never a message
    status_code: int | None = None
    note: str | None = None  # SKIP only: a fixed reason


def _status_code(error: BaseException) -> int | None:
    """The HTTP status of an error if it has one (SDK errors and our ProviderHttpError do)."""
    code = getattr(error, "status_code", None)
    if code is None:
        code = getattr(getattr(error, "response", None), "status_code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _check_reply(message: Any) -> str | None:
    """None when the reply is a valid propose_action call; otherwise a fixed class-like label."""
    calls = [c for c in getattr(message, "tool_calls", None) or [] if c.get("name") == TOOL_NAME]
    if not calls:
        invalid = [c for c in getattr(message, "invalid_tool_calls", None) or [] if c.get("name") == TOOL_NAME]
        return "InvalidToolCallArguments" if invalid else "NoToolCall"
    args = calls[0].get("args")
    if not isinstance(args, dict):
        return "InvalidToolCallArguments"
    try:
        ProposeActionArgs.model_validate(args)
    except Exception as error:  # noqa: BLE001 - only the class name is kept (pydantic ValidationError)
        return type(error).__name__
    return None


def probe_provider(spec: ProviderSpec, make_model: ModelFactory = default_model_factory) -> ProbeResult:
    """Send ONE request to one provider. Never raises for a provider problem; never keeps any text."""
    settings = dataclasses.replace(_llm_settings(spec), request_timeout_s=PROBE_TIMEOUT_S, max_retries=0)
    schemas = tool_schemas([s for s in TOOL_SPECS if s[0] == TOOL_NAME])
    started = time.perf_counter()
    try:
        bound = make_model(spec, settings).bind_tools(schemas)  # the adapter sanitises for Gemini
        message = bound.invoke([HumanMessage(content=PROBE_PROMPT)])
    except Exception as error:  # noqa: BLE001 - class name and status only, never the message
        elapsed = int((time.perf_counter() - started) * 1000)
        return ProbeResult(spec.name, spec.model, "FAIL", elapsed, type(error).__name__, _status_code(error))
    elapsed = int((time.perf_counter() - started) * 1000)
    problem = _check_reply(message)
    if problem is not None:
        return ProbeResult(spec.name, spec.model, "FAIL", elapsed, problem)
    return ProbeResult(spec.name, spec.model, "PASS", elapsed)


def format_line(result: ProbeResult) -> str:
    """One output line. Fixed fields only."""
    if result.verdict == "SKIP":
        return f"{result.provider} - SKIP {result.note}"
    line = f"{result.provider} {result.model} {result.verdict} {result.elapsed_ms} ms"
    if result.verdict == "FAIL":
        line += f" {result.error_class}"
        if result.status_code is not None:
            line += f" status={result.status_code}"
    return line


def run_probe(
    route_settings: RouteSettings,
    make_model: ModelFactory = default_model_factory,
    out: Callable[[str], None] = print,
) -> int:
    """Probe every provider once, in a fixed order. Returns the exit code (1 if any FAILed)."""
    configured = {spec.name: spec for spec in route_settings.providers}
    failed = False
    for name in PROVIDER_NAMES:
        spec = configured.get(name)
        if spec is None:
            result = ProbeResult(name, "-", "SKIP", note="no key")
        else:
            result = probe_provider(spec, make_model)
        failed = failed or result.verdict == "FAIL"
        out(format_line(result))
    return 1 if failed else 0


def main() -> int:
    """Load the settings the app uses and probe each configured provider."""
    try:
        route_settings = load_route_settings()
    except Exception as error:  # noqa: BLE001 - the class name only
        print(f"SETUP FAILED: {type(error).__name__}")
        return 1
    return run_probe(route_settings)


if __name__ == "__main__":
    sys.exit(main())

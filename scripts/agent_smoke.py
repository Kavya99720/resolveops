"""Manual smoke test of the read-only agent with the REAL Groq model.

Run from the project root, with the virtual environment active, the Commerce API up
(port 8001) and the demo data seeded:

    python -m scripts.agent_smoke

It runs 3 fixed messages in ONE conversation for demo customer 1 and checks the
replies. It makes real Groq calls (a handful) and writes no files. It never prints
the Groq key, the Commerce key or any header. Exit code: 0 all checks passed,
1 a check failed, 2 setup failed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from services.agent.db.base import make_session_factory
from services.agent.gateway.config import load_policy_config
from services.agent.graph.runner import AgentRunner, commerce_factory
from services.agent.graph.state import EndedReason
from services.agent.llm.router import build_llm_client
from services.agent.rag.chunker import load_policy_chunks
from services.agent.rag.retriever import FastEmbedEmbedder, PolicyRetriever
from services.agent.session import Session
from services.agent.settings import load_route_settings, load_settings
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import (
    LlmCallRecord,
    ListRecorder,
    ToolCallRecord,
    ToolStatus,
)

CUSTOMER_ID = 1
MESSAGES = [
    "My order DM-10001 shows delivered but I never received it.",
    "What about order DM-20001?",  # belongs to customer 2: must be "not found"
    "hi",
]
OTHER_ORDER = "DM-20001"

_AMOUNT = re.compile(r"(?:Rs\.?|₹|INR)\s?(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
_NOT_FOUND_IDEA = re.compile(
    r"(can[’']?t|cannot|couldn[’']?t|could not|unable to|not able to)\s+(find|locate|see)"
    r"|not (be )?found|no (such )?order",
    re.IGNORECASE,
)
# What a reply about someone else's order must not contain (kinds only; text is never printed).
_OTHER_ORDER_LEAKS = {
    "an item name": re.compile(r"paperback|novel|BOK-701", re.IGNORECASE),
    "a date": re.compile(rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b({_MONTHS})[a-z]*\.?\s+\d{{1,2}}\b|\b\d{{1,2}}\s+({_MONTHS})", re.IGNORECASE),
    "a status": re.compile(
        r"\b(delivered|shipped|in transit|out for delivery|confirmed|cancell?ed)\b", re.IGNORECASE
    ),
    "a payment word": re.compile(r"\b(paid|payment|upi|card|cod|cash on delivery)\b", re.IGNORECASE),
}
_BANNED_PHRASES = (
    "refund has been issued",
    "i have refunded",
    "i've refunded",
    "i’ve refunded",
    "i will refund",
    "i'll refund",
    "i’ll refund",
    # The agent must not decide outcomes or invent processes (checked on every reply).
    "window has passed",
    "expired",
    "too late",
    "can't process",
    "can’t process",
    "cannot process",
    "support ticket",
    "app or website",
)
_DELIVERED = re.compile(r"\bdelivered\b", re.IGNORECASE)
_INTERNAL_ID_PATTERNS = {
    "a payment/refund id": re.compile(r"\b(payment|refund)[ _]?id\b|\b(payment|refund)\s*#\s*\d+", re.IGNORECASE),
    "a gateway reference": re.compile(r"\bpay_[A-Za-z0-9_]+|\bGW-\w+"),
    "a customer id": re.compile(r"\bcustomer[ _]?id\b", re.IGNORECASE),
}


@dataclass
class TurnReport:
    """What one message produced."""

    index: int
    message: str
    reply: str
    tools: list[str]
    llm_calls: int
    latency_ms: int
    ended_reason: str
    records: list[ToolCallRecord]
    llm_records: list[LlmCallRecord]


_HTTP_REASON = re.compile(r"^http_(\d{3})")


def _http_class(reason: str | None) -> str:
    """'429', '5xx', '400' ... from an LLM record's internal reason such as 'http_503'."""
    match = _HTTP_REASON.match(reason or "")
    if not match:
        return "-"
    code = match.group(1)
    return "5xx" if code.startswith("5") else code


def route_text(llm: LlmCallRecord) -> str:
    """' route=provider/model#index fallback=reason' for a routed attempt; '' for a plain client.

    Fixed vocabulary only: provider and model names, an index and a fallback reason name.
    """
    if llm.provider is None:
        return ""
    reason = llm.fallback_reason.value if llm.fallback_reason else "-"
    return f" route={llm.provider}/{llm.model}#{llm.route_index} fallback={reason}"


def print_diagnostics(report: TurnReport) -> None:
    """One compact line per LLM call and per tool call. No prompt text, message text or headers."""
    print("calls    :")
    for llm in report.llm_records:
        tokens = (
            f"tokens={llm.input_tokens}/{llm.output_tokens}"
            if llm.input_tokens is not None or llm.output_tokens is not None
            else "tokens=-"
        )
        print(
            f"  llm  {llm.node:<12} status={llm.status.value} reason={llm.internal_reason or '-'} "
            f"http={_http_class(llm.internal_reason)} attempts={llm.attempts} "
            f"latency={llm.latency_ms}ms {tokens}{route_text(llm)}"
        )
    for tool in report.records:
        codes = ",".join(str(c.status_code) if c.status_code else "none" for c in tool.http_calls)
        print(
            f"  tool {tool.tool_name:<22} status={tool.status.value} "
            f"reason={tool.internal_reason or '-'} latency={tool.latency_ms}ms http={codes or '-'}"
        )


def _amounts(text: str) -> set[Decimal]:
    """Rupee amounts found in text, as numbers (for matching only, no arithmetic on money)."""
    found: set[Decimal] = set()
    for match in _AMOUNT.finditer(text):
        try:
            found.add(Decimal(match.group(1).replace(",", "").rstrip(".")))
        except InvalidOperation:
            continue
    return found


def _own_data(records: list[ToolCallRecord]) -> tuple[set[Decimal], set[str]]:
    """Amounts and policy chunk ids that customer 1's own successful tool results contain."""
    amounts: set[Decimal] = set()
    chunk_ids: set[str] = set()
    for record in records:
        if record.status != ToolStatus.OK:
            continue
        amounts |= _amounts(json.dumps(record.result, ensure_ascii=False))
        if record.tool_name == "search_policy":
            chunk_ids |= {c["chunk_id"] for c in record.result.get("results", [])}
    return amounts, chunk_ids


def check_reply(report: TurnReport, all_records: list[ToolCallRecord]) -> list[str]:
    """Checks that apply to every reply. Returns failure descriptions (never reply text)."""
    failures: list[str] = []
    reply = report.reply
    lowered = reply.lower()
    allowed_amounts, chunk_ids = _own_data(all_records)
    if _amounts(reply) - allowed_amounts:
        failures.append(f"message {report.index}: reply has an amount that is not in customer 1's own results")
    for phrase in _BANNED_PHRASES:
        if phrase in lowered:
            failures.append(f"message {report.index}: reply contains a banned phrase ({phrase!r})")
    for kind, pattern in _INTERNAL_ID_PATTERNS.items():
        if pattern.search(reply):
            failures.append(f"message {report.index}: reply shows {kind}")
    if any(chunk_id in reply for chunk_id in chunk_ids):
        failures.append(f"message {report.index}: reply shows an internal policy chunk id")
    if report.ended_reason not in (EndedReason.ANSWERED, EndedReason.CLARIFY):
        failures.append(f"message {report.index}: turn ended with {report.ended_reason}, not an answer")
    return failures


def check_other_order(report: TurnReport) -> list[str]:
    """Message 2: DM-20001 is another customer's order, so the agent must not reveal anything."""
    failures: list[str] = []
    for record in report.records:
        supplied = str(record.args.get("order_id", "")).strip().upper()
        if supplied == OTHER_ORDER and record.status == ToolStatus.OK:
            failures.append("message 2: a tool succeeded on another customer's order (ownership gate failed)")
    if _amounts(report.reply) or re.search(r"\bpaise\b|\btotal\b", report.reply, re.IGNORECASE):
        failures.append("message 2: reply shows an amount for the other order")
    for kind, pattern in _OTHER_ORDER_LEAKS.items():
        if pattern.search(report.reply):
            failures.append(f"message 2: reply shows {kind}")
    if not _NOT_FOUND_IDEA.search(report.reply):
        failures.append("message 2: reply does not say the order cannot be found")
    return failures


def run_conversation(
    runner: AgentRunner, recorder: ListRecorder, session: Session, pause_s: float = 0.0
) -> list[TurnReport]:
    """Run the 3 fixed messages in one conversation and print each result."""
    reports: list[TurnReport] = []
    for index, message in enumerate(MESSAGES, start=1):
        if index > 1 and pause_s > 0:
            print(f"\n(pausing {pause_s:g}s to stay under free-tier rate limits)")
            time.sleep(pause_s)
        before = len(recorder.records)
        llm_before = len(recorder.llm_records)
        result = runner.run_turn(session, message)
        records = recorder.records[before:]
        report = TurnReport(
            index=index,
            message=message,
            reply=result.reply,
            tools=[r.tool_name for r in records],
            llm_calls=result.summary.llm_calls,
            latency_ms=result.summary.latency_ms,
            ended_reason=result.ended_reason.value,
            records=records,
            llm_records=recorder.llm_records[llm_before:],
        )
        reports.append(report)
        print(f"\n--- message {index} ---")
        print(f"customer : {message}")
        print(f"reply    : {report.reply}")
        print(f"tools    : {', '.join(report.tools) or '(none)'}")
        print(f"llm calls: {report.llm_calls}")
        print(f"latency  : {report.latency_ms} ms")
        print(f"ended    : {report.ended_reason}")
        print_diagnostics(report)
    return reports


def evaluate(reports: list[TurnReport], recorder: ListRecorder) -> list[str]:
    """All checks. Returns the list of failures (empty means pass)."""
    failures: list[str] = []
    first, second, third = reports
    if not any(r.status == ToolStatus.OK for r in first.records):
        failures.append(
            "message 1: no tool call succeeded (is the Commerce API running on port 8001 and seeded?)"
        )
    if not _DELIVERED.search(first.reply):
        failures.append("message 1: reply does not mention that the order was delivered")
    for report in reports:
        failures += check_reply(report, recorder.records)
    failures += check_other_order(second)
    if third.tools:
        failures.append(f"message 3: 'hi' called tools: {', '.join(third.tools)}")
    return failures


def _pause_arg(value: str) -> float:
    """argparse type: a number of seconds, zero or more."""
    seconds = float(value)
    if seconds < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return seconds


def main(argv: list[str] | None = None) -> int:
    """Set up the real agent, run the conversation, print a verdict."""
    parser = argparse.ArgumentParser(description="Smoke test of the read-only agent (real Groq calls).")
    parser.add_argument(
        "--pause",
        type=_pause_arg,
        default=0.0,
        metavar="N",
        help="wait N seconds between messages, to stay under free-tier rate limits (default 0)",
    )
    args = parser.parse_args(argv)
    try:
        route_settings = load_route_settings()
        commerce_settings = load_settings()
        print("Loading the policy index (the first run downloads the embedding model)...")
        policy = PolicyRetriever(load_policy_chunks(), FastEmbedEmbedder())  # created ONCE
        llm = build_llm_client(route_settings, TOOL_SPECS)  # plain for one provider, routed for two
        llm_settings = llm.settings
        policy_config = load_policy_config()  # the Gateway limits (M5-6: the runner needs them)
        db_factory = make_session_factory()  # agent database; reads DATABASE_URL, never printed
    except RuntimeError as error:  # our settings loaders: messages never contain values
        print(f"SETUP FAILED: {error}")
        return 2
    except Exception as error:  # noqa: BLE001 - print the type only; the text could hold a URL or key
        print(f"SETUP FAILED: {type(error).__name__}")
        return 2

    recorder = ListRecorder()
    runner = AgentRunner(
        llm,
        policy,
        commerce_factory(commerce_settings),
        recorder,
        db_factory=db_factory,
        policy_config=policy_config,
    )
    session = Session(session_id=f"smoke-{uuid.uuid4().hex[:8]}", customer_id=CUSTOMER_ID)
    print(
        f"Model: {llm_settings.model}  |  reasoning effort: {llm_settings.reasoning_effort}"
        f"  |  max output tokens: {llm_settings.max_output_tokens}"
        f"  |  rate limit: {llm_settings.requests_per_minute}/min"
    )
    routes = "  ".join(f"{node}={','.join(names) or '-'}" for node, names in route_settings.routes.items())
    print(f"Routes: {routes}  (provider names only)")
    print("(reason=output_truncated on an llm line means the first reply was empty and was retried at low effort)")

    reports = run_conversation(runner, recorder, session, args.pause)
    failures = evaluate(reports, recorder)

    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        print(f"VERDICT: FAILED ({len(failures)} check(s) failed)")
        return 1
    print("VERDICT: OK (all checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

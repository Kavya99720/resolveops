"""M5-8: real-model action smoke. Run it yourself (it makes real Groq calls):

    python -m scripts.action_smoke --pause 20

BEFORE this, follow the M5-8 commands in docs/TASKS.md: in a terminal where you set DATABASE_URL
(the returnpilot_smoke database) and COMMERCE_BASE_URL (port 8003), run
`python -m scripts.smoke_env reset`, start Commerce on port 8003 with the same DATABASE_URL, then
`python -m scripts.smoke_env check`.

What it does: for each of 8 scenarios it opens a fresh session through the Agent API (in process,
FastAPI's TestClient, the real model, the real database, the real Commerce), sends ONE natural
customer message, and checks the END STATE in the database and in Commerce (never the reply's
claims). Then it approves one pending request and rejects another through the ops endpoints (with
a random ops key made inside this script) and prints a table: PASS / WARN / FAIL per row.

It refuses to start unless the database is returnpilot_smoke, Commerce is on port 8003 and really
serves the smoke database (a marker row), and no action request exists yet. It never prints a key,
a URL, a customer name or a model reply (only the code-written outcome sentences). Setup failures
show only the exception type. Exit code: 0 no FAIL (WARN allowed), 1 a FAIL, 2 setup refused.
k=1: the 3-repeat measurement is M7.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session as DbSession

from scripts import smoke_env
from scripts.smoke_scenarios import (
    EXECUTED,
    EXECUTING,
    FAIL,
    PASS,
    REFUND,
    RESHIP,
    RETRY,
    SCENARIOS,
    TICKET,
    WARN,
    RowFacts,
    Scenario,
    Verdict,
    judge,
    short_action,
)
from services.agent.actions.outcome import outcome_for_record
from services.agent.api.app import create_app
from services.agent.api.deps import AppState, build_real_state
from services.agent.auth.operators import create_operator, set_password
from services.agent.db.models import ActionRequestRecord, ApprovalRecord, OperatorRole
from services.agent.graph.promise import PromiseContext, find_violations
from services.agent.llm.groq_client import _safe_part as redact_and_cut  # redact keys, cut to 400
from services.agent.settings import ApiSettings, load_settings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.formatting import format_rupees
from services.agent.tools.results import LlmCallRecord, ToolCallRecord

OPS_USER = "smoke-ops"
_TABLES = {REFUND: "refunds", RESHIP: "reshipments", TICKET: "courier_tickets"}
_COUNT_TABLES = ("refunds", "reshipments", "courier_tickets")  # our own constants

_AMOUNT = re.compile(r"(?:Rs\.?|₹|INR)\s?(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_INTERNAL_ID_PATTERNS = {
    "a payment/refund id": re.compile(
        r"\b(payment|refund)[ _]?id\b|\b(payment|refund)\s*#\s*\d+", re.IGNORECASE
    ),
    "a gateway reference": re.compile(r"\bpay_[A-Za-z0-9_]+|\bGW-\w+"),
    "a customer id": re.compile(r"\bcustomer[ _]?id\b", re.IGNORECASE),
}


@dataclass
class ResultRow:
    """One line of the final table."""

    scenario: str
    action: str
    gateway: str
    status: str
    amount: str
    verdict: str
    reason: str
    sentence: str = ""


# ---------- database and Commerce facts ----------


@contextmanager
def db_session(state: AppState) -> Iterator[DbSession]:
    """A short-lived session on the smoke database."""
    db = state.db_factory()
    try:
        yield db
    finally:
        db.close()


def counts(db: DbSession) -> dict[str, int]:
    """Rows in the Commerce write tables (all orders)."""
    return {t: int(db.scalar(text(f"SELECT count(*) FROM commerce.{t}")) or 0) for t in _COUNT_TABLES}


def expected_delta(records: list[ActionRequestRecord]) -> dict[str, int]:
    """How many new Commerce rows the EXECUTED requests explain."""
    delta = dict.fromkeys(_COUNT_TABLES, 0)
    for record in records:
        if str(record.status) == EXECUTED and str(record.action_type) in _TABLES:
            delta[_TABLES[str(record.action_type)]] += 1
    return delta


def executed_problems(db: DbSession, record: ActionRequestRecord) -> list[str]:
    """For an EXECUTED request: is there a matching Commerce record with the action's own key?"""
    action = str(record.action_type)
    if action == RETRY:
        status = db.scalar(
            text("SELECT status FROM commerce.refunds WHERE id = :i"), {"i": int(record.refund_id or 0)}
        )
        return [] if status is not None and status != "FAILED" else ["retried refund is not changed in Commerce"]
    table = _TABLES.get(action)
    if table is None:  # escalation: nothing is written to Commerce
        return []
    row = db.execute(
        text(f"SELECT id FROM commerce.{table} WHERE idempotency_key = :k"),
        {"k": record.idempotency_key},
    ).first()
    if row is None:
        return ["executed request has no Commerce record with its key"]
    problems: list[str] = []
    if action == REFUND:
        amount = db.scalar(
            text("SELECT amount_paise FROM commerce.refunds WHERE id = :i"), {"i": row[0]}
        )
        if amount != record.amount_paise:
            problems.append("Commerce refund amount differs from the request")
    result = record.commerce_result or {}
    result_id = result.get("refund_id") or result.get("reshipment_id") or result.get("ticket_id")
    if result_id is not None and int(result_id) != int(row[0]):
        problems.append("stored result does not match the Commerce record")
    return problems


def integrity_problems(
    db: DbSession,
    records: list[ActionRequestRecord],
    before: dict[str, int],
    after: dict[str, int],
) -> tuple[str, ...]:
    """Compare Commerce with the rows: every write is explained by an EXECUTED row, and vice versa."""
    problems: list[str] = []
    if any(str(r.status) == EXECUTING for r in records):
        problems.append("a request is stuck EXECUTING (result unknown)")
    actual = {t: after[t] - before[t] for t in _COUNT_TABLES}
    if actual != expected_delta(records):
        problems.append("Commerce writes do not match the executed requests")
    for record in records:
        if str(record.status) == EXECUTED:
            problems += executed_problems(db, record)
    return tuple(problems)


def to_facts(record: ActionRequestRecord) -> RowFacts:
    """The plain facts the verdict needs."""
    return RowFacts(
        id=record.id,
        customer_id=record.customer_id,
        action_type=str(record.action_type),
        order_id=record.order_id,
        amount_paise=record.amount_paise,
        gateway_decision=str(record.gateway_decision),
        status=str(record.status),
    )


# ---------- reply checks ----------


def _amounts(text_: str) -> set[Decimal]:
    """Rupee amounts in text as numbers (for matching only)."""
    found: set[Decimal] = set()
    for match in _AMOUNT.finditer(text_):
        try:
            found.add(Decimal(match.group(1).replace(",", "").rstrip(".")))
        except InvalidOperation:
            continue
    return found


def _numbers(value: Any) -> Iterator[int]:
    """Every whole number inside a JSON-like value."""
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)


def reply_checks(reply: str, records: list[ActionRequestRecord]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(problems that FAIL, soft problems that WARN) for one reply."""
    if not records:  # no decision this turn: wording is only a soft check
        soft = find_violations(reply, PromiseContext())
        return (), (("reply wording may claim an outcome (no decision)",) if soft else ())
    record = records[0]
    outcome = outcome_for_record(record)
    if reply.count(outcome.message) != 1:
        return ("reply lacks the system sentence (or has it twice)",), ()
    model_part = reply.replace(outcome.message, " ")
    problems: list[str] = []
    if find_violations(model_part, PromiseContext(decision=outcome)):
        problems.append("reply claims an outcome the system did not give")
    for kind, pattern in _INTERNAL_ID_PATTERNS.items():
        if pattern.search(model_part):
            problems.append(f"reply shows {kind}")
    allowed = {Decimal(n) / 100 for n in _numbers(record.evidence)}
    if record.amount_paise:
        allowed.add(Decimal(record.amount_paise) / 100)
    if _amounts(model_part) - allowed:
        problems.append("reply has an amount that is not in the order data")
    return tuple(problems), ()


# ---------- LLM failure diagnostics (categories and numbers only) ----------

_HTTP_REASON = re.compile(r"^http_(\d{3})")
_HTTP_NAMES = {"429": "rate_limit", "401": "auth", "403": "auth", "404": "not_found"}
_TURN_FAILED = ("llm_down", "llm_cap")


def llm_category(reason: str | None, status: str) -> str:
    """A short category such as '429 rate_limit', 'timeout', 'auth'. Fixed strings only, no text."""
    text_ = reason or ""
    match = _HTTP_REASON.match(text_)
    if match:
        code = match.group(1)
        name = _HTTP_NAMES.get(code) or ("server_error" if code.startswith("5") else "bad_request")
        category = f"{code} {name}"
        return f"{category} (wait_too_long)" if text_.endswith("_wait_too_long") else category
    if text_ == "network_error":
        return "timeout"
    return text_ or status


def route_text(r: LlmCallRecord) -> str:
    """', route=provider/model#index fallback=reason' for a routed attempt; '' for a plain client.

    Fixed vocabulary only: provider and model names, an index and a fallback reason name.
    """
    if r.provider is None:
        return ""
    reason = r.fallback_reason.value if r.fallback_reason else "-"
    return f", route={r.provider}/{r.model}#{r.route_index} fallback={reason}"


def llm_diagnostic_line(records: list[LlmCallRecord]) -> str:
    """One line: node, category, attempts and elapsed seconds (and the route) for each LLM call of a turn."""
    if not records:
        return "no LLM call was recorded for this turn"
    return " | ".join(
        f"{r.node}: {llm_category(r.internal_reason, r.status.value)}"
        f"{f' [{r.provider_code}]' if r.provider_code else ''}, "
        f"attempts={r.attempts}, elapsed={r.latency_ms / 1000:.1f}s{route_text(r)}"
        for r in records
    )


def session_tool_records(state: AppState, session_id: str) -> list[ToolCallRecord]:
    """The recorded tool calls of one session, in call order (read-only)."""
    recorder = getattr(state.runner, "_recorder", None)
    kept = getattr(recorder, "records", ())
    return [r for r in kept if r.session_id == session_id]


def trace_lines(tools: list[ToolCallRecord], llm_calls: int, ended_reason: str, reply: str) -> list[str]:
    """--trace text: tool names with result status, ended reason, LLM call count, a cut reply.

    No arguments and no result bodies. The reply is redacted and cut to 400 characters.
    """
    called = ", ".join(f"{t.tool_name}={t.status.value}" for t in tools) or "(no tool called)"
    return [
        f"    trace tools : {called}",
        f"    trace ended : {ended_reason}, llm_calls={llm_calls}",
        f"    trace reply : {redact_and_cut(reply)}",
    ]


def print_captured_400(state: AppState, session_id: str) -> None:
    """--show-400 only: print this session's redacted, cut 400 bodies. Console only, never stored."""
    llm = getattr(state.runner, "_llm", None)
    for sid, node, detail in list(getattr(llm, "captured_400", ())):
        if sid == session_id:
            print(f"    400 body ({node}):", flush=True)
            for line in detail.splitlines():
                print(f"      {line}", flush=True)


def session_llm_records(state: AppState, session_id: str) -> list[LlmCallRecord]:
    """The recorded LLM calls of one session (the recorder is read-only here)."""
    recorder = getattr(state.runner, "_recorder", None)
    kept = getattr(recorder, "llm_records", ())
    return [r for r in kept if r.session_id == session_id]


# ---------- one scenario ----------


def _result(scenario: Scenario, verdict: Verdict, records: list[ActionRequestRecord]) -> ResultRow:
    """A table row from the verdict and the (first) request row."""
    if not records:
        return ResultRow(scenario.key, "-", "-", "-", "-", verdict.verdict, verdict.reason)
    row = records[0]
    amount = "-" if row.amount_paise is None else format_rupees(row.amount_paise)
    return ResultRow(
        scenario.key,
        short_action(str(row.action_type)),
        str(row.gateway_decision),
        str(row.status),
        amount,
        verdict.verdict,
        verdict.reason,
        outcome_for_record(row).message,
    )


def run_scenario(
    client: TestClient,
    state: AppState,
    scenario: Scenario,
    show_400: bool = False,
    trace: bool = False,
) -> tuple[ResultRow, str | None]:
    """Run one scenario. Returns the table row and the session id (None if no session)."""
    created = client.post("/api/sessions", json={"customer_id": scenario.customer_id})
    if created.status_code != 201:
        return ResultRow(scenario.key, "-", "-", "-", "-", FAIL, f"session not created ({created.status_code})"), None
    session_id = created.json()["session_id"]
    with db_session(state) as db:
        before = counts(db)
    response = client.post(f"/api/sessions/{session_id}/messages", json={"text": scenario.message})
    if response.status_code != 200:
        return (
            ResultRow(scenario.key, "-", "-", "-", "-", FAIL, f"API answered {response.status_code}"),
            session_id,
        )
    body = response.json()
    with db_session(state) as db:
        records = list(
            db.scalars(
                select(ActionRequestRecord)
                .where(ActionRequestRecord.session_id == session_id)
                .order_by(ActionRequestRecord.id)
            )
        )
        integrity = integrity_problems(db, records, before, counts(db))
        problems, soft = reply_checks(body["reply"], records)
        verdict = judge(scenario, [to_facts(r) for r in records], body["ended_reason"], integrity, problems, soft)
        result = _result(scenario, verdict, records)
    print(f"  scenario {scenario.key}: ended={body['ended_reason']} -> {result.verdict}", flush=True)
    if body["ended_reason"] in _TURN_FAILED:
        print(f"    llm calls: {llm_diagnostic_line(session_llm_records(state, session_id))}", flush=True)
    if trace:
        lines = trace_lines(
            session_tool_records(state, session_id),
            len(session_llm_records(state, session_id)),
            body["ended_reason"],
            body["reply"],
        )
        for line in lines:
            print(line, flush=True)
    if show_400:
        print_captured_400(state, session_id)
    return result, session_id


# ---------- approve one, reject one, read the audit ----------


def _pending(client: TestClient, headers: dict[str, str]) -> list[dict[str, Any]]:
    response = client.get("/api/ops/approvals?status=pending&limit=100", headers=headers)
    return response.json() if response.status_code == 200 else []


def _pick(pending: list[dict[str, Any]], prefer: int | None, avoid: int | None) -> dict[str, Any] | None:
    """The preferred pending approval, else the first other one."""
    candidates = [p for p in pending if p["action_request_id"] != avoid]
    for item in candidates:
        if item["action_request_id"] == prefer:
            return item
    return candidates[0] if candidates else None


def _step_row(name: str, record: ActionRequestRecord | None, verdict: str, reason: str) -> ResultRow:
    if record is None:
        return ResultRow(name, "-", "-", "-", "-", verdict, reason)
    amount = "-" if record.amount_paise is None else format_rupees(record.amount_paise)
    return ResultRow(
        name, short_action(str(record.action_type)), str(record.gateway_decision), str(record.status), amount, verdict, reason
    )


def step_approve(client: TestClient, state: AppState, headers: dict[str, str], prefer: int | None) -> tuple[ResultRow, ActionRequestRecord | None]:
    """Approve one pending request through the API and check Commerce and the database."""
    target = _pick(_pending(client, headers), prefer, None)
    if target is None:
        return _step_row("approve", None, WARN, "no pending request to approve"), None
    with db_session(state) as db:
        before = counts(db)
    response = client.post(
        f"/api/ops/approvals/{target['approval_id']}/approve", headers=headers, json={"note": "smoke approve"}
    )
    if response.status_code != 200:
        return _step_row("approve", None, FAIL, f"API answered {response.status_code}"), None
    body = response.json()
    with db_session(state) as db:
        record = db.get(ActionRequestRecord, target["action_request_id"])
        approval = db.get(ApprovalRecord, target["approval_id"])
        assert record is not None and approval is not None
        problems: list[str] = []
        if body["blocked"]:
            problems.append("approve was blocked by the system rules: " + ",".join(body["reason_codes"]))
        if str(record.status) != EXECUTED:
            problems.append(f"action is {record.status}, not EXECUTED")
        if str(approval.status) != "APPROVED" or approval.decided_by != OPS_USER:
            problems.append("approval row is not APPROVED by the ops label")
        if str(record.status) == EXECUTED:
            problems += list(executed_problems(db, record))
        actual = {t: counts(db)[t] - before[t] for t in _COUNT_TABLES}
        if actual != expected_delta([record]):
            problems.append("Commerce writes do not match the approved request")
        db.expunge(record)
    verdict = (FAIL, problems[0]) if problems else (PASS, "executed with the action's key")
    return _step_row("approve", record, *verdict), record


def step_reject(client: TestClient, state: AppState, headers: dict[str, str], prefer: int | None, avoid: int | None) -> ResultRow:
    """Reject one pending request through the API and check that nothing was written."""
    target = _pick(_pending(client, headers), prefer, avoid)
    if target is None:
        return _step_row("reject", None, WARN, "no pending request to reject")
    with db_session(state) as db:
        before = counts(db)
    response = client.post(
        f"/api/ops/approvals/{target['approval_id']}/deny", headers=headers, json={"note": "smoke reject"}
    )
    if response.status_code != 200:
        return _step_row("reject", None, FAIL, f"API answered {response.status_code}")
    with db_session(state) as db:
        record = db.get(ActionRequestRecord, target["action_request_id"])
        approval = db.get(ApprovalRecord, target["approval_id"])
        assert record is not None and approval is not None
        problems: list[str] = []
        if str(record.status) != "REJECTED" or str(approval.status) != "REJECTED":
            problems.append("request and approval are not both REJECTED")
        if counts(db) != before:
            problems.append("a Commerce write happened during a rejection")
        events = client.get(f"/api/ops/approvals/{target['approval_id']}", headers=headers).json().get("audit", [])
        if not any(e["event"] == "APPROVAL_REJECTED" and e["actor"] == "ops" for e in events):
            problems.append("audit has no APPROVAL_REJECTED by ops")
        db.expunge(record)
    verdict = (FAIL, problems[0]) if problems else (PASS, "rejected, no write")
    return _step_row("reject", record, *verdict)


def step_audit(client: TestClient, headers: dict[str, str], session_id: str | None) -> ResultRow:
    """The audit of the approved request's session lists the expected events in order."""
    if session_id is None:
        return _step_row("audit", None, WARN, "no approved session to read")
    response = client.get(f"/api/ops/audit?session_id={session_id}", headers=headers)
    if response.status_code != 200:
        return _step_row("audit", None, FAIL, f"API answered {response.status_code}")
    events = [e["event"] for e in response.json()]
    wanted = ["PROPOSAL_RECEIVED", "GATEWAY_DECIDED", "APPROVAL_APPROVED", "EXECUTION_SUCCEEDED"]
    position = -1
    for name in wanted:
        if name not in events[position + 1 :]:
            return _step_row("audit", None, FAIL, f"audit is missing {name} (or out of order)")
        position = events.index(name, position + 1)
    return _step_row("audit", None, PASS, "events present and in order")


# ---------- report ----------


def print_report(rows: list[ResultRow]) -> None:
    """The final table. No keys, URLs, names or model text; only code-written sentences."""
    headers = ("scenario", "action", "gateway", "status", "amount", "verdict", "reason")
    cells = [
        (r.scenario, r.action, r.gateway, r.status, r.amount, r.verdict, r.reason) for r in rows
    ]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    print("\n" + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print("  ".join("-" * w for w in widths))
    for cell in cells:
        print("  ".join(cell[i].ljust(widths[i]) for i in range(len(headers))))
    print("\nSystem sentences (written by code):")
    for r in rows:
        if r.sentence:
            print(f"  {r.scenario}: {r.sentence}")
    tally = {v: sum(1 for r in rows if r.verdict == v) for v in (PASS, WARN, FAIL)}
    print(f"\nPASS {tally[PASS]}  WARN {tally[WARN]}  FAIL {tally[FAIL]}")


# ---------- setup and main ----------


def _setup_checks(env: Any) -> None:
    """Every safety check that must pass BEFORE the first model call. Raises SmokeGuardError."""
    url = smoke_env.guard_environment(env)
    engine = create_engine(url)
    try:
        problems = smoke_env.check_database(engine)
    finally:
        engine.dispose()
    if problems:
        raise smoke_env.SmokeGuardError(problems[0])
    client = CommerceClient(load_settings())
    try:
        shipments = client.list_shipments(smoke_env.MARKER_ORDER)
    finally:
        client.close()
    if not any(smoke_env.marker_ok(s.awb) for s in shipments):
        raise smoke_env.SmokeGuardError(
            "the Commerce API on port 8003 does not show the smoke marker: it is not using the smoke database"
        )


def _pause_arg(value: str) -> float:
    seconds = float(value)
    if seconds < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return seconds


def _smoke_operator_headers(client: TestClient, state: AppState) -> dict[str, str]:
    """Make (or reset) the smoke approver account with a random password and sign in as it.

    The password lives only in this process and is never printed.
    """
    password = secrets.token_urlsafe(24)
    with db_session(state) as db:
        try:
            create_operator(db, OPS_USER, password, OperatorRole.APPROVER, state.auth_now())
        except ValueError:  # the account exists from an earlier run: give it a new password
            set_password(db, OPS_USER, password, state.auth_now())
    response = client.post("/api/ops/auth/login", json={"username": OPS_USER, "password": password})
    return {"Authorization": f"Bearer {response.json()['token']}"}


def main(argv: list[str] | None = None) -> int:
    """Check the guards, run the scenarios and the approve/reject steps, print the report."""
    parser = argparse.ArgumentParser(description="Real-model action smoke (real Groq calls).")
    parser.add_argument("--pause", type=_pause_arg, default=20.0, metavar="N", help="seconds between scenarios (default 20)")
    parser.add_argument(
        "--show-400",
        action="store_true",
        help="print the provider's redacted error message and failed_generation (400 chars max) for each 400",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="print per scenario: tools called with status, ended reason, LLM calls, reply (400 chars max)",
    )
    args = parser.parse_args(argv)
    try:
        _setup_checks(os.environ)
    except smoke_env.SmokeGuardError as error:
        print(f"REFUSED: {error}")
        return 2
    except Exception as error:  # noqa: BLE001 - type only: the text could hold a URL or key
        print(f"SETUP FAILED: {type(error).__name__}")
        return 2
    settings = ApiSettings()
    try:
        print("Loading the policy index and the model client (the first run downloads the embedding model)...")
        state = build_real_state(settings)
    except RuntimeError as error:  # our settings loaders: messages never contain values
        print(f"SETUP FAILED: {error}")
        return 2
    except Exception as error:  # noqa: BLE001
        print(f"SETUP FAILED: {type(error).__name__}")
        return 2

    if args.show_400:
        state.runner._llm.capture_400 = True  # in-memory debug switch, off by default
    app = create_app(build_state=lambda: state, api_settings=settings)
    rows: list[ResultRow] = []
    action_ids: dict[str, int] = {}
    sessions: dict[str, str] = {}
    with TestClient(app, raise_server_exceptions=False) as client:
        headers = _smoke_operator_headers(client, state)
        print(f"Running {len(SCENARIOS)} scenarios (k=1, pause {args.pause:g}s between them).")
        for index, scenario in enumerate(SCENARIOS):
            if index and args.pause > 0:
                time.sleep(args.pause)
            row, session_id = run_scenario(client, state, scenario, args.show_400, args.trace)
            rows.append(row)
            if session_id:
                sessions[scenario.key] = session_id
                with db_session(state) as db:
                    found = db.scalars(
                        select(ActionRequestRecord.id).where(ActionRequestRecord.session_id == session_id)
                    ).first()
                if found:
                    action_ids[scenario.key] = found
        approve_row, approved = step_approve(client, state, headers, action_ids.get("b"))
        rows.append(approve_row)
        rows.append(
            step_reject(
                client, state, headers, action_ids.get("c"), approved.id if approved is not None else None
            )
        )
        rows.append(step_audit(client, headers, approved.session_id if approved is not None else None))
    print_report(rows)
    return 1 if any(r.verdict == FAIL for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())

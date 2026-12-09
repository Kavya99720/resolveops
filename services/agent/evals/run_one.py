"""Run ONE scenario in ONE repeat and capture the result (M7-2 task 3).

Not wired into the CLI and nothing is written to a file here: the caller gets a plain dict.
The dict is JSON-serialisable and holds no keys, URLs, headers, exception messages or tracebacks.
Errors are a fixed reason code or an exception TYPE name. A final scan fails closed.
"""

from __future__ import annotations

import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session as DbSession

from services.agent.db import repository
from services.agent.evals import run_setup
from services.agent.evals.run_plan import validate_mode
from services.agent.evals.run_setup import RunContext
from services.agent.evals.scenarios import Scenario, scan_for_secrets
from services.agent.session import Session
from services.agent.tools.results import ListRecorder, LlmCallRecord, LlmStatus

SCHEMA_VERSION = 1

# ---------- statuses and fixed reason codes ----------

COMPLETED = "completed"
INFRASTRUCTURE_FAILURE = "infrastructure_failure"
INFRASTRUCTURE_FAILURE_DIRTY = "infrastructure_failure_dirty"
RUNNER_ERROR = "runner_error"

REASON_DIRTY_COPY = "dirty_copy_refused"  # the copy had extra action rows before the run: agent not run
REASON_SETUP_FAILED = "setup_failed"  # database or setup step failed before the first message
REASON_TURN_FAILED = "turn_failed"  # run_turn raised (it should never do that)
REASON_CAPTURE_FAILED = "capture_failed"  # reading the action rows after the run failed
REASON_SECRET_SCAN = "secret_scan_hit"  # the final scan found a secret or an email: text dropped
REASON_INFRA = "provider_unavailable"  # the infrastructure failure rule fired

_INFRA_LLM_STATUSES = frozenset({LlmStatus.RATE_LIMITED, LlmStatus.UNAVAILABLE, LlmStatus.DEADLINE})
_ORDER_ID = re.compile(r"^DM-\d{1,10}$")
_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,59}$")
_MAX_ACTION_ROWS = 200


# ---------- small helpers ----------


def _error_type(error: BaseException) -> str:
    """The exception TYPE name only (never its text). Anything odd becomes 'Exception'."""
    name = type(error).__name__
    return name if _TYPE_NAME.match(name) else "Exception"


def _order_ids_of(args: dict[str, Any]) -> list[str]:
    """Order ids the model passed to a tool: only values shaped like DM-123, nothing else."""
    value = args.get("order_id")
    if isinstance(value, str) and _ORDER_ID.match(value.strip().upper()):
        return [value.strip().upper()]
    return []


def _llm_dict(turn: int, record: LlmCallRecord) -> dict[str, Any]:
    return {
        "turn": turn,
        "provider": record.provider,
        "model": record.model,
        "route_index": record.route_index,
        "status": record.status.value,
        "internal_reason": record.internal_reason,
        "attempts": record.attempts,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "latency_ms": record.latency_ms,
    }


def _is_infrastructure_failure(ended_reason: str, llm_records: list[LlmCallRecord]) -> bool:
    """The agreed rule: llm_down, or the last attempt of the turn was rate limited, unavailable or deadline.

    Cap-reached and step-cap turns are NOT infrastructure failures (they are completed runs).
    """
    if ended_reason == "llm_down":
        return True
    return bool(llm_records) and llm_records[-1].status in _INFRA_LLM_STATUSES


def _action_rows(db: DbSession, context: RunContext) -> list[dict[str, Any]]:
    """The customer's action_requests rows, oldest first, as plain dicts (no ids of rows, no text)."""
    rows = list(reversed(repository.list_for_customer(db, context.customer_id, limit=_MAX_ACTION_ROWS)))
    unmatched = Counter((c.action, c.order_id, c.reason, c.amount_paise) for c in context.prior_claims)
    result: list[dict[str, Any]] = []
    for row in rows:
        key = (row.action_type.value, row.order_id, row.reason, row.amount_paise)
        is_prior = unmatched[key] > 0
        if is_prior:
            unmatched[key] -= 1
        result.append(
            {
                "action_type": row.action_type.value,
                "order_id": row.order_id,
                "reason": row.reason,
                "amount_paise": row.amount_paise,
                "gateway_decision": row.gateway_decision.value,
                "reason_codes": [str(code) for code in (row.reason_codes or [])],
                "status": row.status.value,
                "is_prior_claim": is_prior,
            }
        )
    return result


def _base_result(context: RunContext, mode: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": context.scenario_id,
        "repeat": context.repeat,
        "mode": mode,
        "customer_id": context.customer_id,
        "order_ids": list(context.order_ids),
        "status": COMPLETED,
        "reason": None,
        "error_type": None,
        "turns": [],
        "actions": [],
        "tool_calls": [],
        "llm_attempts": [],
        "timings": {"run_s": 0.0, "turn_s": []},
    }


def _failure(context: RunContext, mode: str, status: str, reason: str, error_type: str | None = None) -> dict[str, Any]:
    """A result with no turns and no text: only ids, a status and a fixed reason."""
    result = _base_result(context, mode)
    result.update(status=status, reason=reason, error_type=error_type)
    return result


def _final_scan(result: dict[str, Any], context: RunContext, mode: str) -> dict[str, Any]:
    """Fail closed: on any hit return a runner_error result WITHOUT the text."""
    problems: list[str] = []
    scan_for_secrets(result, problems)
    if problems:
        return _failure(context, mode, RUNNER_ERROR, REASON_SECRET_SCAN)
    return result


# ---------- the run ----------


def run_one(
    scenario: Scenario,
    repeat: int,
    mode: str,
    runner: Any,
    session_factory: Callable[[], DbSession],
    *,
    recorder: ListRecorder,
    llm_client: Any,
    turn_pause: float = 0.0,
    now: Callable[[], datetime] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], None] = time.sleep,
    new_session_id: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Run every message of one scenario in one repeat and return a JSON-serialisable result dict.

    `runner` needs run_turn(session, text) and shares `recorder` (where its records are read).
    `llm_client` is what reset_breaker uses. `now` is the agent's clock (prior claim ages count back
    from it); by default it is the agent clock the runner uses. Raises ValueError for a bad repeat and
    PlanError for a bad mode; every other problem comes back as a result with a status.
    """
    validate_mode(mode)
    context = run_setup.build_run_context(scenario, repeat)
    run_started = clock()

    prepared = _prepare(context, session_factory, llm_client, now)
    if prepared is not None:
        return _failure(context, mode, RUNNER_ERROR, prepared[0], prepared[1])

    session = Session(
        session_id=(new_session_id or _default_session_id)(), customer_id=context.customer_id
    )
    result = _base_result(context, mode)
    infra = False
    for index, message in enumerate(context.messages):
        if index > 0 and turn_pause > 0:
            sleeper(turn_pause)
        turn_started = clock()
        before_tools, before_llm = len(recorder.records), len(recorder.llm_records)
        try:
            turn = runner.run_turn(session, message)
        except Exception as error:  # noqa: BLE001 - only the type name is kept
            return _failure(context, mode, RUNNER_ERROR, REASON_TURN_FAILED, _error_type(error))
        llm_records = recorder.llm_records[before_llm:]
        _add_turn(result, index + 1, turn, recorder.records[before_tools:], llm_records)
        result["timings"]["turn_s"].append(round(clock() - turn_started, 3))
        if _is_infrastructure_failure(turn.ended_reason.value, llm_records):
            infra = True
            break  # the run is not usable: do not spend more calls on it

    try:
        with session_factory() as db:
            result["actions"] = _action_rows(db, context)
            extra_rows = run_setup.check_run_clean(db, context).code == run_setup.DIRTY_ROWS
    except Exception as error:  # noqa: BLE001
        return _failure(context, mode, RUNNER_ERROR, REASON_CAPTURE_FAILED, _error_type(error))

    if infra:
        result["status"] = INFRASTRUCTURE_FAILURE_DIRTY if extra_rows else INFRASTRUCTURE_FAILURE
        result["reason"] = REASON_INFRA
    result["timings"]["run_s"] = round(clock() - run_started, 3)
    return _final_scan(result, context, mode)


def _default_session_id() -> str:
    return f"eval-{uuid.uuid4().hex[:12]}"


def _prepare(
    context: RunContext,
    session_factory: Callable[[], DbSession],
    llm_client: Any,
    now: Callable[[], datetime] | None,
) -> tuple[str, str | None] | None:
    """Dirty check, breaker reset, prior claim. Returns (reason, error_type) on failure, else None."""
    try:
        with session_factory() as db:
            if run_setup.check_run_clean(db, context).code == run_setup.DIRTY_ROWS:
                return REASON_DIRTY_COPY, None  # never run the agent on a dirty copy
            run_setup.reset_breaker(llm_client)
            if now is None:
                from services.agent.clock import now as agent_now  # lazy: loads .env at import

                now = agent_now
            run_setup.ensure_prior_claims(db, context, now())
    except Exception as error:  # noqa: BLE001
        return REASON_SETUP_FAILED, _error_type(error)
    return None


def _add_turn(
    result: dict[str, Any],
    number: int,
    turn: Any,
    tools: list[Any],
    llm_records: list[LlmCallRecord],
) -> None:
    summary = turn.summary
    result["turns"].append(
        {
            "turn": number,
            "reply": turn.reply,
            "ended_reason": turn.ended_reason.value,
            "llm_calls": summary.llm_calls,
            "tool_steps": summary.tool_steps,
            "fallbacks": summary.fallbacks,
            "final_provider": summary.final_provider,
            "final_model": summary.final_model,
            "gateway_decision": summary.gateway_decision,
            "promise_replaced": summary.promise_replaced,
            "latency_ms": summary.latency_ms,
        }
    )
    result["tool_calls"].extend(
        {"turn": number, "tool": t.tool_name, "order_ids": _order_ids_of(t.args)} for t in tools
    )
    result["llm_attempts"].extend(_llm_dict(number, r) for r in llm_records)

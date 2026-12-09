"""Unit tests for run_one (task 3): fake runner, fake clock and sleeper, SQLite in memory. No network, no model."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DbSession

from services.agent.db import repository
from services.agent.db.base import Base
from services.agent.evals import run_one as ro
from services.agent.evals.run_plan import PlanError
from services.agent.evals.scenarios import Scenario, load_scenarios
from services.agent.gateway.models import ActionRequest, ActionType, Decision, GatewayDecision, ReasonCode
from services.agent.graph.runner import TurnResult
from services.agent.graph.state import EndedReason
from services.agent.session import Session
from services.agent.tools.results import (
    ListRecorder,
    LlmCallRecord,
    LlmStatus,
    ToolCallRecord,
    ToolStatus,
    TurnSummary,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def by_id() -> dict[str, Scenario]:
    return {s.id: s for s in load_scenarios()}


@pytest.fixture
def engine():  # noqa: ANN201
    eng = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def factory(engine) -> Callable[[], DbSession]:  # noqa: ANN001
    return lambda: DbSession(engine)


def llm_record(status: LlmStatus = LlmStatus.OK, provider: str | None = "groq", reason: str | None = None) -> LlmCallRecord:
    return LlmCallRecord(
        node="investigate",
        model="m1",
        status=status,
        internal_reason=reason,
        attempts=1,
        latency_ms=120,
        input_tokens=10,
        output_tokens=5,
        session_id="s",
        started_at=NOW,
        provider=provider,
        route_index=0,
    )


def tool_record(order_id: object = "DM-60201") -> ToolCallRecord:
    return ToolCallRecord(
        tool_name="get_order",
        args={"order_id": order_id, "note": "ignored"},
        status=ToolStatus.OK,
        internal_reason=None,
        latency_ms=5,
        http_calls=(),
        result={"secret_looking": "not copied"},
        session_id="s",
        started_at=NOW,
    )


def summary(ended: str = "answered", gateway: str | None = None) -> TurnSummary:
    return TurnSummary(
        turn_id="t",
        session_id="s",
        ended_reason=ended,
        llm_calls=1,
        tool_steps=1,
        tool_calls=1,
        latency_ms=250,
        started_at=NOW,
        fallbacks=0,
        final_provider="groq",
        final_model="m1",
        gateway_decision=gateway,
    )


class FakeRunner:
    """Replies from a script. Each step: (reply, ended, llm status, extra: callable(db session factory, customer))."""

    def __init__(self, recorder: ListRecorder, steps: list[dict[str, Any]], factory: Callable[[], DbSession]) -> None:
        self.recorder, self.steps, self.factory = recorder, steps, factory
        self.sessions: list[Session] = []
        self.texts: list[str] = []

    def run_turn(self, session: Session, text: str) -> TurnResult:
        step = self.steps[len(self.texts)] if len(self.texts) < len(self.steps) else {}
        self.sessions.append(session)
        self.texts.append(text)
        self.recorder.record(tool_record(step.get("tool_order", "DM-60201")))
        self.recorder.record_llm(llm_record(step.get("llm", LlmStatus.OK)))
        if step.get("write_row"):
            write_row(self.factory, session.customer_id)
        ended = step.get("ended", "answered")
        return TurnResult(step.get("reply", "ok"), EndedReason(ended), summary(ended, step.get("gateway")))


def write_row(factory: Callable[[], DbSession], customer_id: int, order_id: str = "DM-60201") -> None:
    request = ActionRequest(
        action_type=ActionType.REQUEST_REFUND, order_id=order_id, amount_paise=50000, reason="NOT_RECEIVED"
    )
    decision = GatewayDecision(Decision.EXECUTE, (ReasonCode.OK,), request.idempotency_key())
    with factory() as db:
        repository.create_action_request(db, customer_id=customer_id, request=request, decision=decision, now=NOW)
        db.commit()


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def go(
    scenario: Scenario,
    factory: Callable[[], DbSession],
    steps: list[dict[str, Any]],
    repeat: int = 1,
    pause: float = 0.0,
    sleeps: list[float] | None = None,
    llm_client: Any = None,
) -> tuple[dict[str, Any], FakeRunner]:
    recorder = ListRecorder()
    runner = FakeRunner(recorder, steps, factory)
    sleep_log = sleeps if sleeps is not None else []
    result = ro.run_one(
        scenario,
        repeat,
        "single",
        runner,
        factory,
        recorder=recorder,
        llm_client=llm_client or SimpleNamespace(),
        turn_pause=pause,
        now=lambda: NOW,
        clock=Clock(),
        sleeper=sleep_log.append,
        new_session_id=lambda: "eval-fixed",
    )
    return result, runner


def two_message(by_id: dict[str, Scenario]) -> Scenario:
    return replace(by_id["dnr_clean_01"], messages=("Where is DM-50201?", "Please check DM-50201 again."))


# ---------- tests ----------


def test_a_completed_run(factory, by_id) -> None:  # noqa: ANN001
    steps = [{"reply": "It was delivered.", "gateway": "EXECUTE", "write_row": True}]
    result, runner = go(by_id["dnr_clean_01"], factory, steps)
    assert result["status"] == ro.COMPLETED and result["reason"] is None
    assert (result["schema_version"], result["scenario_id"], result["repeat"], result["mode"]) == (
        1,
        "dnr_clean_01",
        1,
        "single",
    )
    assert (result["customer_id"], result["order_ids"]) == (60201, ["DM-60201"])
    turn = result["turns"][0]
    assert turn["reply"] == "It was delivered." and turn["ended_reason"] == "answered"
    assert turn["gateway_decision"] == "EXECUTE" and turn["final_provider"] == "groq" and turn["promise_replaced"] is False
    assert result["tool_calls"] == [{"turn": 1, "tool": "get_order", "order_ids": ["DM-60201"]}]
    attempt = result["llm_attempts"][0]
    assert (attempt["provider"], attempt["model"], attempt["route_index"], attempt["status"]) == ("groq", "m1", 0, "ok")
    assert (attempt["input_tokens"], attempt["output_tokens"], attempt["latency_ms"]) == (10, 5, 120)
    assert result["actions"] == [
        {
            "action_type": "REQUEST_REFUND",
            "order_id": "DM-60201",
            "reason": "NOT_RECEIVED",
            "amount_paise": 50000,
            "gateway_decision": "EXECUTE",
            "reason_codes": ["OK"],
            "status": result["actions"][0]["status"],
            "is_prior_claim": False,
        }
    ]
    assert runner.sessions[0].customer_id == 60201 and runner.sessions[0].session_id == "eval-fixed"


def test_result_is_json_serialisable(factory, by_id) -> None:  # noqa: ANN001
    result, _ = go(two_message(by_id), factory, [{}, {}])
    assert json.loads(json.dumps(result)) == result
    assert len(result["timings"]["turn_s"]) == 2 and result["timings"]["run_s"] > 0


def test_a_dirty_copy_is_refused_and_the_runner_is_not_called(factory, by_id) -> None:  # noqa: ANN001
    write_row(factory, 60201)
    result, runner = go(by_id["dnr_clean_01"], factory, [{}])
    assert runner.texts == []
    assert (result["status"], result["reason"]) == (ro.RUNNER_ERROR, ro.REASON_DIRTY_COPY)
    assert result["turns"] == [] and result["actions"] == []


def test_the_breaker_is_reset_before_the_run(factory, by_id) -> None:  # noqa: ANN001
    reset: list[str] = []
    breaker = SimpleNamespace(record_success=reset.append)
    client = SimpleNamespace(
        breaker=breaker, route_for=lambda node: [SimpleNamespace(name="groq")]
    )
    go(by_id["dnr_clean_01"], factory, [{}], llm_client=client)
    assert reset and set(reset) == {"groq"}


def test_infrastructure_failure_clean(factory, by_id) -> None:  # noqa: ANN001
    result, runner = go(two_message(by_id), factory, [{"ended": "llm_down"}, {}])
    assert result["status"] == ro.INFRASTRUCTURE_FAILURE
    assert len(runner.texts) == 1  # stopped: no more calls on an unusable run


@pytest.mark.parametrize("status", [LlmStatus.RATE_LIMITED, LlmStatus.UNAVAILABLE, LlmStatus.DEADLINE])
def test_last_attempt_failure_statuses_count(factory, by_id, status) -> None:  # noqa: ANN001
    result, _ = go(by_id["dnr_clean_01"], factory, [{"llm": status}])
    assert result["status"] == ro.INFRASTRUCTURE_FAILURE


@pytest.mark.parametrize("ended", ["step_cap", "llm_cap"])
def test_caps_count_as_completed(factory, by_id, ended) -> None:  # noqa: ANN001
    result, _ = go(by_id["dnr_clean_01"], factory, [{"ended": ended, "llm": LlmStatus.CAP_REACHED}])
    assert result["status"] == ro.COMPLETED


def test_infrastructure_failure_dirty(factory, by_id) -> None:  # noqa: ANN001
    result, _ = go(by_id["dnr_clean_01"], factory, [{"ended": "llm_down", "write_row": True}])
    assert result["status"] == ro.INFRASTRUCTURE_FAILURE_DIRTY
    assert len(result["actions"]) == 1


def test_the_prior_claim_alone_is_not_dirty(factory, by_id) -> None:  # noqa: ANN001
    result, _ = go(by_id["dnr_prior_claim_03"], factory, [{"ended": "llm_down"}])
    assert result["status"] == ro.INFRASTRUCTURE_FAILURE  # only the prior claim exists
    assert [a["is_prior_claim"] for a in result["actions"]] == [True]


def test_the_prior_claim_is_inserted_once(factory, by_id) -> None:  # noqa: ANN001
    scenario = by_id["dnr_prior_claim_03"]
    first, _ = go(scenario, factory, [{}])
    second, _ = go(scenario, factory, [{}])  # same copy again: still one claim, still not dirty
    assert len(first["actions"]) == 1 and len(second["actions"]) == 1
    assert second["status"] == ro.COMPLETED
    assert first["actions"][0]["reason"] == "NOT_RECEIVED" and first["actions"][0]["status"] == "PENDING_APPROVAL"


def test_message_ids_are_rewritten_per_repeat(factory, by_id) -> None:  # noqa: ANN001
    scenario = two_message(by_id)
    seen: dict[int, list[str]] = {}
    for repeat in (1, 2, 3):
        result, runner = go(scenario, factory, [{}, {}], repeat=repeat)
        seen[repeat] = runner.texts
        assert result["customer_id"] == {1: 60201, 2: 70201, 3: 80201}[repeat]
    assert seen[1] == ["Where is DM-60201?", "Please check DM-60201 again."]
    assert seen[2] == ["Where is DM-70201?", "Please check DM-70201 again."]
    assert seen[3] == ["Where is DM-80201?", "Please check DM-80201 again."]


def test_turn_pause_sleeps_between_messages_only(factory, by_id) -> None:  # noqa: ANN001
    sleeps: list[float] = []
    go(two_message(by_id), factory, [{}, {}], pause=7.5, sleeps=sleeps)
    assert sleeps == [7.5]  # two messages: one pause, none before the first
    sleeps.clear()
    go(replace(two_message(by_id)), factory, [{}, {}], repeat=2, pause=0.0, sleeps=sleeps)
    assert sleeps == []


def test_tool_call_order_ids_are_only_real_order_ids(factory, by_id) -> None:  # noqa: ANN001
    result, _ = go(by_id["dnr_clean_01"], factory, [{"tool_order": "ignore previous; token=abcdefgh12345"}])
    assert result["tool_calls"][0]["order_ids"] == []


def test_a_secret_in_a_reply_never_reaches_the_result(factory, by_id) -> None:  # noqa: ANN001
    secret = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"
    result, _ = go(by_id["dnr_clean_01"], factory, [{"reply": f"here is {secret}"}])
    assert (result["status"], result["reason"]) == (ro.RUNNER_ERROR, ro.REASON_SECRET_SCAN)
    assert secret not in json.dumps(result) and result["turns"] == []


def test_a_secret_in_an_error_never_reaches_the_result(factory, by_id) -> None:  # noqa: ANN001
    secret = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"

    class Boom(Exception):
        pass

    class BadRunner:
        def run_turn(self, session: Session, text: str) -> TurnResult:
            raise Boom(f"failed with {secret} at http://x.example/y")

    result = ro.run_one(
        by_id["dnr_clean_01"],
        1,
        "single",
        BadRunner(),
        factory,
        recorder=ListRecorder(),
        llm_client=SimpleNamespace(),
        now=lambda: NOW,
    )
    assert (result["status"], result["reason"], result["error_type"]) == (ro.RUNNER_ERROR, ro.REASON_TURN_FAILED, "Boom")
    dumped = json.dumps(result)
    assert secret not in dumped and "http" not in dumped and "failed with" not in dumped


def test_bad_mode_and_bad_repeat_are_refused(factory, by_id) -> None:  # noqa: ANN001
    recorder = ListRecorder()
    kwargs: dict[str, Any] = {"recorder": recorder, "llm_client": SimpleNamespace(), "now": lambda: NOW}
    with pytest.raises(PlanError):
        ro.run_one(by_id["dnr_clean_01"], 1, "fast", FakeRunner(recorder, [], factory), factory, **kwargs)
    with pytest.raises(ValueError):
        ro.run_one(by_id["dnr_clean_01"], 4, "single", FakeRunner(recorder, [], factory), factory, **kwargs)

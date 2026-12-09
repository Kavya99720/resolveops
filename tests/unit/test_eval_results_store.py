"""Unit tests for the eval results store (tasks 4 and 5): temp directories only. No network, model or Postgres."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DbSession

from services.agent.db import repository
from services.agent.db.base import Base
from services.agent.evals import results_store as rs
from services.agent.evals.run_plan import PlanError, build_plan
from services.agent.evals.scenarios import Scenario, load_scenarios
from services.agent.gateway.models import ActionRequest, ActionType, Decision, GatewayDecision, ReasonCode

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
SECRET = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"


@pytest.fixture(scope="module")
def by_id() -> dict[str, Scenario]:
    return {s.id: s for s in load_scenarios()}


def make(scenario_id: str, repeat: int, status: str, mode: str = "single", **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scenario_id": scenario_id,
        "repeat": repeat,
        "mode": mode,
        "status": status,
        "turns": [{"turn": 1, "reply": "ok"}],
        **extra,
    }


def path_in(tmp_path: Path) -> Path:
    return rs.results_path("single", tmp_path / "results")


def raw_lines(path: Path) -> list[bytes]:
    return path.read_bytes().split(b"\n")


# ---------- 1. storage ----------


def test_default_path_is_evals_results_mode_jsonl() -> None:
    path = rs.results_path("routed")
    assert path.parts[-3:] == ("evals", "results", "routed.jsonl")
    with pytest.raises(PlanError):
        rs.results_path("fast")


def test_append_and_read_back(tmp_path: Path) -> None:
    path = path_in(tmp_path)  # the folder does not exist yet: it is created
    assert rs.append_result(path, make("a", 1, "completed")) == "completed"
    rs.append_result(path, make("b", 2, "infrastructure_failure"))
    assert len(path.read_text().splitlines()) == 2
    read = rs.read_results(path, "single")
    assert read.statuses == {
        rs.RunKey("a", 1, "single"): "completed",
        rs.RunKey("b", 2, "single"): "infrastructure_failure",
    }
    assert read.last[rs.RunKey("a", 1, "single")]["turns"] == [{"turn": 1, "reply": "ok"}]
    assert (read.corrupt_lines, read.torn_last_line) == (0, 0)


def test_missing_file_reads_as_empty(tmp_path: Path) -> None:
    read = rs.read_results(path_in(tmp_path))
    assert read.last == {} and (read.corrupt_lines, read.torn_last_line) == (0, 0)


def test_every_write_is_flushed_and_fsynced(tmp_path: Path) -> None:
    calls: list[int] = []
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed"), fsync=calls.append)
    rs.append_result(path, make("a", 2, "completed"), fsync=calls.append)
    assert len(calls) == 2 and all(isinstance(fd, int) for fd in calls)
    assert len(path.read_text().splitlines()) == 2  # data was on disk by then


def test_a_result_without_a_valid_key_or_status_is_refused(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    for bad in (make("a", 1, "weird"), make("a", 9, "completed"), make("a b", 1, "completed"), make("a", 1, "completed", mode="x")):
        with pytest.raises(rs.ResultsError):
            rs.append_result(path, bad)
    assert not path.exists()


# ---------- 2. secrets ----------


def test_a_secret_in_a_reply_never_reaches_the_file(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    status = rs.append_result(path, make("a", 1, "completed", turns=[{"reply": f"key is {SECRET}"}]))
    assert status == "runner_error"
    text = path.read_text()
    assert SECRET not in text and "reply" not in text
    line = json.loads(text)
    assert (line["status"], line["reason"], line["scenario_id"], line["repeat"]) == ("runner_error", "secret_scan_hit", "a", 1)
    assert rs.read_results(path).statuses == {rs.RunKey("a", 1, "single"): "runner_error"}


def test_an_email_is_treated_as_a_secret(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed", turns=[{"reply": "mail me at x@example.com"}]))
    assert "example.com" not in path.read_text()


# ---------- 3. reading damage ----------


def test_a_torn_last_line_is_ignored_and_counted(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed"))
    with open(path, "ab") as handle:
        handle.write(b'{"scenario_id":"b","repeat":1,"mo')  # a crash in the middle of a write
    read = rs.read_results(path, "single")
    assert list(read.statuses) == [rs.RunKey("a", 1, "single")]
    assert (read.corrupt_lines, read.torn_last_line) == (0, 1)


def test_the_next_append_after_a_torn_line_starts_a_new_line(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed"))
    with open(path, "ab") as handle:
        handle.write(b'{"scenario_id":"b"')
    rs.append_result(path, make("c", 1, "completed"))
    read = rs.read_results(path, "single")
    assert set(read.statuses) == {rs.RunKey("a", 1, "single"), rs.RunKey("c", 1, "single")}
    assert (read.corrupt_lines, read.torn_last_line) == (1, 0)  # the torn piece is now a bad middle line


def test_a_corrupt_middle_line_is_skipped_and_counted(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed"))
    with open(path, "ab") as handle:
        handle.write(b"not json at all\n[1,2]\n" + json.dumps(make("z", 1, "bogus")).encode() + b"\n\xff\xfe\n")
    rs.append_result(path, make("c", 1, "completed"))
    read = rs.read_results(path, "single")
    assert set(read.statuses) == {rs.RunKey("a", 1, "single"), rs.RunKey("c", 1, "single")}
    assert read.corrupt_lines == 4 and read.torn_last_line == 0


def test_lines_of_another_mode_are_not_used(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "completed", mode="routed"))
    read = rs.read_results(path, "single")
    assert read.last == {} and read.corrupt_lines == 1


def test_the_last_line_of_a_key_wins(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    rs.append_result(path, make("a", 1, "infrastructure_failure"))
    rs.append_result(path, make("a", 1, "completed", note="retry"))
    read = rs.read_results(path, "single")
    assert read.statuses == {rs.RunKey("a", 1, "single"): "completed"}
    assert read.last[rs.RunKey("a", 1, "single")]["note"] == "retry"
    assert len(path.read_text().splitlines()) == 2  # append only: both lines are still there


# ---------- 4. resume rules ----------


def never_asked() -> bool:
    raise AssertionError("the clean check must not be asked here")


@pytest.mark.parametrize(
    ("status", "retry", "expected"),
    [
        (None, False, rs.RUN_NEW),
        (None, True, rs.RUN_NEW),
        ("completed", False, rs.SKIP_COMPLETED),
        ("completed", True, rs.SKIP_COMPLETED),
        ("infrastructure_failure", False, rs.SKIP_INFRA),
        ("infrastructure_failure_dirty", False, rs.SKIP_NEVER_RETRY),
        ("infrastructure_failure_dirty", True, rs.SKIP_NEVER_RETRY),
        ("runner_error", False, rs.SKIP_NEVER_RETRY),
        ("runner_error", True, rs.SKIP_NEVER_RETRY),
    ],
)
def test_decisions_that_never_need_the_clean_check(status: str | None, retry: bool, expected: str) -> None:
    assert rs.decide(status, retry, never_asked) == expected


def test_infra_failure_is_retried_only_with_the_flag_and_a_clean_copy() -> None:
    assert rs.decide("infrastructure_failure", True, lambda: True) == rs.RUN_RETRY
    assert rs.decide("infrastructure_failure", True, lambda: False) == rs.SKIP_INFRA_NOT_CLEAN


def test_select_remaining_applies_the_rules_to_a_plan(tmp_path: Path, by_id: dict[str, Scenario]) -> None:
    names = ["dnr_clean_01", "dnr_borderline_02", "dnr_prior_claim_03", "dnr_clean_01"]
    scenarios = [by_id[n] for n in dict.fromkeys(names)]
    plan = build_plan(scenarios, "single", 1)
    path = path_in(tmp_path)
    rs.append_result(path, make("dnr_clean_01", 1, "completed"))
    rs.append_result(path, make("dnr_borderline_02", 1, "infrastructure_failure"))
    rs.append_result(path, make("dnr_prior_claim_03", 1, "runner_error"))
    read = rs.read_results(path, "single")

    plain = rs.select_remaining(plan, read)
    assert plain.runs == ()
    assert plain.decisions == {rs.SKIP_COMPLETED: 1, rs.SKIP_INFRA: 1, rs.SKIP_NEVER_RETRY: 1}

    retry = rs.select_remaining(plan, read, retry_infra=True, is_clean=lambda spec: True)
    assert [r.scenario_id for r in retry.runs] == ["dnr_borderline_02"]

    not_clean = rs.select_remaining(plan, read, retry_infra=True, is_clean=lambda spec: False)
    assert not_clean.runs == () and not_clean.decisions[rs.SKIP_INFRA_NOT_CLEAN] == 1


def test_missing_runs_are_in_the_remaining_list_in_plan_order(by_id: dict[str, Scenario]) -> None:
    plan = build_plan([by_id["dnr_clean_01"], by_id["dnr_borderline_02"]], "single", 2)
    result = rs.select_remaining(plan, rs.ReadResult())
    assert [(r.scenario_id, r.repeat) for r in result.runs] == [
        ("dnr_clean_01", 1),
        ("dnr_borderline_02", 1),
        ("dnr_clean_01", 2),
        ("dnr_borderline_02", 2),
    ]


def test_a_dirty_infra_failure_is_not_retried_with_the_real_check(by_id: dict[str, Scenario]) -> None:
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    scenario = by_id["dnr_clean_01"]  # repeat 1: customer 60201
    with DbSession(engine) as db:
        assert rs.copy_is_clean(db, scenario, 1) is True
        request = ActionRequest(
            action_type=ActionType.REQUEST_REFUND, order_id="DM-60201", amount_paise=50000, reason="NOT_RECEIVED"
        )
        decision = GatewayDecision(Decision.EXECUTE, (ReasonCode.OK,), request.idempotency_key())
        repository.create_action_request(db, customer_id=60201, request=request, decision=decision, now=NOW)
        db.commit()
        assert rs.copy_is_clean(db, scenario, 1) is False
        assert rs.copy_is_clean(db, scenario, 2) is True  # another repeat has its own customer

        plan = build_plan([scenario], "single", 2)
        read = rs.ReadResult(
            last={
                rs.RunKey("dnr_clean_01", 1, "single"): make("dnr_clean_01", 1, "infrastructure_failure"),
                rs.RunKey("dnr_clean_01", 2, "single"): make("dnr_clean_01", 2, "infrastructure_failure"),
            }
        )
        todo = rs.select_remaining(
            plan, read, retry_infra=True, is_clean=lambda spec: rs.copy_is_clean(db, scenario, spec.repeat)
        )
    assert [(r.scenario_id, r.repeat) for r in todo.runs] == [("dnr_clean_01", 2)]
    assert todo.decisions == {rs.SKIP_INFRA_NOT_CLEAN: 1, rs.RUN_RETRY: 1}


def test_the_prior_claim_alone_counts_as_clean(by_id: dict[str, Scenario]) -> None:
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    from services.agent.evals import run_setup

    scenario = by_id["dnr_prior_claim_03"]
    with DbSession(engine) as db:
        assert rs.copy_is_clean(db, scenario, 1) is True  # claim not inserted yet: not dirty
        run_setup.ensure_prior_claims(db, run_setup.build_run_context(scenario, 1), NOW)
        assert rs.copy_is_clean(db, scenario, 1) is True  # claim only: not dirty


# ---------- 5. fresh start ----------


def test_fresh_start_decision_comes_from_the_file(tmp_path: Path) -> None:
    path = path_in(tmp_path)
    assert rs.should_fresh_start(path) is True  # no file yet
    rs.append_result(path, make("a", 1, "completed"))
    assert rs.should_fresh_start(path) is False  # resume: never seed again
    assert rs.should_fresh_start(path, fresh_flag=True) is True  # --fresh


# ---------- 6. summary ----------


def test_summary_counts(tmp_path: Path, by_id: dict[str, Scenario]) -> None:
    plan = build_plan([by_id["dnr_clean_01"], by_id["dnr_borderline_02"]], "single", 2)  # 4 runs
    path = path_in(tmp_path)
    rs.append_result(path, make("dnr_clean_01", 1, "infrastructure_failure"))
    rs.append_result(path, make("dnr_clean_01", 1, "completed"))  # retried: last wins
    rs.append_result(path, make("dnr_borderline_02", 1, "infrastructure_failure"))
    rs.append_result(path, make("dnr_clean_01", 2, "runner_error"))
    with open(path, "ab") as handle:
        handle.write(b"garbage\n{torn")
    summary = rs.summarize(rs.read_results(path, "single"), plan)
    assert summary.status_counts == {
        "completed": 1,
        "infrastructure_failure": 1,
        "infrastructure_failure_dirty": 0,
        "runner_error": 1,
    }
    assert summary.finished_per_scenario == {"dnr_borderline_02": 1, "dnr_clean_01": 2}
    assert summary.remaining_runs == 1  # dnr_borderline_02 repeat 2 has no line
    assert summary.retryable_infra == 1
    assert (summary.corrupt_lines, summary.torn_last_line) == (1, 1)
    text = rs.format_summary(summary)
    assert "completed: 1" in text and "runs left in this plan: 1" in text and "garbage" not in text

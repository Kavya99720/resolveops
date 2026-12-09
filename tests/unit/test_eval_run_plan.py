"""Unit tests for the eval run plan and the eval_run CLI (task 1). No database, no network, no model."""

from __future__ import annotations

import socket

import pytest

from scripts import eval_run
from services.agent.evals.run_plan import (
    DEFAULT_MAX_CALLS,
    HIGH_CALLS_PER_TURN,
    LOW_CALLS_PER_TURN,
    Pacing,
    PlanError,
    build_plan,
    format_plan,
    mode_routes,
    select_scenarios,
    validate_k,
)
from services.agent.evals.scenarios import Scenario, load_scenarios


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return load_scenarios()


def _ids(chosen: list[Scenario]) -> list[str]:
    return [s.id for s in chosen]


# ---------- selection ----------


def test_split_counts_match_the_file(scenarios: list[Scenario]) -> None:
    assert len(select_scenarios(scenarios, "all")) == 41
    assert len(select_scenarios(scenarios, "dev")) == 10
    assert len(select_scenarios(scenarios, "frozen")) == 31


def test_only_picks_named_scenarios_in_file_order(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "all", ["delayed_refund_clean_01", "dnr_clean_01"])
    assert _ids(chosen) == ["dnr_clean_01", "delayed_refund_clean_01"]  # file order, not the order given


def test_only_repeated_id_is_counted_once(scenarios: list[Scenario]) -> None:
    assert _ids(select_scenarios(scenarios, "all", ["dnr_clean_01", "dnr_clean_01"])) == ["dnr_clean_01"]


def test_unknown_only_id_is_refused(scenarios: list[Scenario]) -> None:
    with pytest.raises(PlanError, match="unknown scenario id"):
        select_scenarios(scenarios, "all", ["no_such_scenario"])


def test_only_id_from_another_split_is_refused(scenarios: list[Scenario]) -> None:
    """A frozen scenario can never slip into a dev run."""
    with pytest.raises(PlanError, match="not in split 'dev'"):
        select_scenarios(scenarios, "dev", ["double_charge_clean_01"])


def test_unknown_split_is_refused(scenarios: list[Scenario]) -> None:
    with pytest.raises(PlanError, match="split must be one of"):
        select_scenarios(scenarios, "everything")


# ---------- k and mode ----------


@pytest.mark.parametrize("k", [1, 2, 3])
def test_valid_k(k: int) -> None:
    assert validate_k(k) == k


@pytest.mark.parametrize("k", [0, 4, -1, 1.5, "2", True, None])
def test_invalid_k(k: object) -> None:
    with pytest.raises(PlanError, match="k must be"):
        validate_k(k)


def test_mode_routes_single_has_no_fallback() -> None:
    routes = mode_routes("single")
    assert set(routes) == {"investigate", "respond"}
    assert all(names == ("groq",) for names in routes.values())


def test_mode_routes_routed_is_groq_then_gemini() -> None:
    assert all(names == ("groq", "gemini") for names in mode_routes("routed").values())


def test_unknown_mode_is_refused(scenarios: list[Scenario]) -> None:
    with pytest.raises(PlanError, match="mode must be"):
        mode_routes("fast")
    with pytest.raises(PlanError, match="mode must be"):
        build_plan(scenarios, "fast", 1)


# ---------- the plan ----------


def test_plan_runs_are_repeat_by_repeat(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "dev")
    plan = build_plan(chosen, "single", 3)
    assert len(plan.runs) == 30
    assert [r.repeat for r in plan.runs] == [1] * 10 + [2] * 10 + [3] * 10
    assert [r.scenario_id for r in plan.runs[:10]] == _ids(chosen)


def test_plan_counts_turns_from_the_messages(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "all", ["cod_rto_pushback_02", "dnr_clean_01"])
    plan = build_plan(chosen, "routed", 2)
    assert plan.turns == 2 * (3 + 1)
    assert plan.scenario_count == 2


def test_estimate_arithmetic(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "dev")
    plan = build_plan(chosen, "single", 1, Pacing(calls_per_turn=4, tokens_per_call=2000))
    turns = sum(len(s.messages) for s in chosen)
    assert plan.turns == turns
    assert plan.calls_typical == turns * 4
    assert plan.tokens_typical == turns * 4 * 2000
    assert plan.calls(LOW_CALLS_PER_TURN) == turns * 3
    assert plan.calls(HIGH_CALLS_PER_TURN) == turns * 8


def test_pause_seconds_uses_both_pauses(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "all", ["cod_rto_pushback_02", "dnr_clean_01"])  # 3 + 1 messages
    plan = build_plan(chosen, "single", 1, Pacing(run_pause_s=30, turn_pause_s=5))
    assert plan.pause_seconds == 1 * 30 + 2 * 5  # 1 gap between runs, 2 gaps between messages


def test_runs_within_budget(scenarios: list[Scenario]) -> None:
    chosen = select_scenarios(scenarios, "all", ["dnr_clean_01", "delayed_refund_clean_01"])  # 1 message each
    plan = build_plan(chosen, "single", 3, Pacing(max_calls=10, calls_per_turn=4))
    assert len(plan.runs) == 6
    assert plan.runs_within_budget == 2  # 4 + 4 = 8 fits, 12 does not


def test_default_budget_is_100_calls() -> None:
    assert Pacing().max_calls == DEFAULT_MAX_CALLS == 100


@pytest.mark.parametrize(
    "bad",
    [
        {"run_pause_s": -1},
        {"turn_pause_s": -0.5},
        {"max_infra_failures": 0},
        {"max_calls": 0},
        {"calls_per_turn": 0},
        {"tokens_per_call": 0},
    ],
)
def test_bad_pacing_is_refused(bad: dict[str, float]) -> None:
    with pytest.raises(PlanError):
        Pacing(**bad)


def test_format_plan_shows_the_key_numbers(scenarios: list[Scenario]) -> None:
    plan = build_plan(select_scenarios(scenarios, "dev"), "routed", 1)
    text = format_plan(plan)
    assert "mode: routed" in text and "groq, gemini" in text
    assert "runs: 10" in text
    assert f"model calls: about {plan.calls_typical}" in text
    assert "no database, no network, no model call was made" in text


def test_format_plan_warns_when_over_budget(scenarios: list[Scenario]) -> None:
    plan = build_plan(select_scenarios(scenarios, "all"), "single", 3)
    assert "above the budget" in format_plan(plan)


# ---------- the CLI ----------


@pytest.fixture
def no_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any socket connection or database engine would fail the test."""

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("the dry-run touched the network or the database")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr("sqlalchemy.create_engine", boom)


_CLEARED_VARIABLES = (
    "DATABASE_URL",
    "COMMERCE_BASE_URL",
    "USE_REAL_CLOCK",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "COMMERCE_API_KEY",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _CLEARED_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def real_run_fails(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Replace the real-run function: a test that reaches it by mistake fails instead of touching services."""
    calls: list[object] = []

    def fake(*args: object, **_kwargs: object) -> int:
        calls.append(args)
        raise AssertionError("the real run must not start in this test")

    monkeypatch.setattr(eval_run, "_real_run", fake)
    return calls


def test_dry_run_prints_the_plan_without_any_io(
    no_io: None, clean_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code = eval_run.main(["--mode", "single", "--split", "dev", "--k", "2", "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "runs: 20" in out
    assert "would REFUSE" in out  # no smoke URL in this terminal, and that is only reported


def test_dry_run_reports_guards_ok_with_a_smoke_environment(
    no_io: None, clean_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/returnpilot_smoke")
    monkeypatch.setenv("COMMERCE_BASE_URL", "http://localhost:8003")
    assert eval_run.main(["--mode", "routed", "--only", "dnr_clean_01", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "environment guards (read from this terminal only): OK" in out
    assert "pw" not in out and "5432" not in out  # nothing from the URL is printed


def test_dry_run_flags_change_the_estimate(
    no_io: None, clean_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_run.main(
        ["--mode", "single", "--only", "dnr_clean_01", "--calls-per-turn", "6", "--tokens-per-call", "3000", "--dry-run"]
    )
    out = capsys.readouterr().out
    assert "model calls: about 6" in out
    assert "input tokens: about 18000" in out


def test_real_run_refuses_without_the_smoke_environment(
    no_io: None, clean_env: None, real_run_fails: list[object], capsys: pytest.CaptureFixture[str]
) -> None:
    """No database URL, Commerce URL or provider key: a guard refuses with exit 1, one fixed line."""
    assert eval_run.main(["--mode", "single"]) == 1
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("REFUSED: ")
    # The guard's fixed text only: no database URL, user, password, key or file path.
    for forbidden in ("postgresql", "@", "gsk_", "AIza", ".env", "\\", "returnpilot_smoke"):
        assert forbidden not in out
    assert real_run_fails == []  # the real run never started


def test_real_run_refuses_a_wrong_database_name(
    no_io: None,
    clean_env: None,
    real_run_fails: list[object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/returnpilot")
    monkeypatch.setenv("COMMERCE_BASE_URL", "http://localhost:8003")
    assert eval_run.main(["--mode", "single"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and "pw" not in out and "5432" not in out
    assert real_run_fails == []


def test_main_calls_the_real_run_function_for_a_real_run(
    no_io: None, clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guards pass with a smoke-looking environment (nothing is connected); _real_run is a fake."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/returnpilot_smoke")
    monkeypatch.setenv("COMMERCE_BASE_URL", "http://localhost:8003")
    seen: list[tuple[object, ...]] = []

    def fake(*args: object, **_kwargs: object) -> int:
        seen.append(args)
        return 7

    monkeypatch.setattr(eval_run, "_real_run", fake)
    assert eval_run.main(["--mode", "single", "--only", "dnr_clean_01"]) == 7  # its exit code is passed on
    assert len(seen) == 1
    args, plan, by_id = seen[0]
    assert args.mode == "single" and plan.mode == "single"  # type: ignore[attr-defined]
    assert list(by_id) == ["dnr_clean_01"]  # type: ignore[call-overload]


def test_main_does_not_call_the_real_run_function_for_a_dry_run(
    no_io: None, clean_env: None, real_run_fails: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/returnpilot_smoke")
    monkeypatch.setenv("COMMERCE_BASE_URL", "http://localhost:8003")
    assert eval_run.main(["--mode", "single", "--only", "dnr_clean_01", "--dry-run"]) == 0
    assert real_run_fails == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--mode", "single", "--k", "4", "--dry-run"],
        ["--mode", "single", "--k", "0", "--dry-run"],
        ["--mode", "single", "--only", "nope", "--dry-run"],
        ["--mode", "single", "--split", "dev", "--only", "double_charge_clean_01", "--dry-run"],
    ],
)
def test_bad_options_exit_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert eval_run.main(argv) == 2
    assert "ERROR" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        [],  # --mode is required
        ["--mode", "fast"],
        ["--mode", "single", "--split", "all2"],
        ["--mode", "single", "--pause", "-1"],
        ["--mode", "single", "--max-calls", "0"],
    ],
)
def test_argparse_rejects_bad_flags(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        eval_run.main(argv)
    assert info.value.code == 2

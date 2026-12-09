"""Unit tests for the eval run loop (tasks 6 and 7): fakes only, fake sleeper. No network, model or Postgres."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from scripts import eval_run
from services.agent.evals import results_store as rs
from services.agent.evals import run_loop as rl
from services.agent.evals.run_plan import Pacing, RunPlan, RunSpec, build_plan
from services.agent.evals.scenarios import load_scenarios
from services.agent.settings import ProviderSpec, RouteSettings

SECRET = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"
INFRA = "infrastructure_failure"


def result_for(spec: RunSpec, status: str = "completed", calls: int = 2, provider: str = "groq") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scenario_id": spec.scenario_id,
        "repeat": spec.repeat,
        "mode": "single",
        "status": status,
        "turns": [{"final_provider": provider}],
        "llm_attempts": [{"turn": 1}] * calls,
        "timings": {"run_s": 1.5},
    }


def make_plan(count: int = 2, **pacing: Any) -> RunPlan:
    scenarios = load_scenarios()[:count]
    return build_plan(scenarios, "single", 1, Pacing(run_pause_s=pacing.pop("run_pause_s", 30.0), **pacing))


class Script:
    """A fake execute: statuses in order, and a record of what ran."""

    def __init__(self, statuses: list[str], calls: int = 2) -> None:
        self.statuses, self.calls, self.ran = list(statuses), calls, []

    def __call__(self, spec: RunSpec) -> dict[str, Any]:
        self.ran.append(spec)
        status = self.statuses[len(self.ran) - 1] if len(self.ran) <= len(self.statuses) else "completed"
        return result_for(spec, status, self.calls)


def drive(plan: RunPlan, execute: Any, backoff: rl.Backoff | None = None) -> tuple[rl.LoopOutcome, list[float], list[str], list[str]]:
    sleeps: list[float] = []
    lines: list[str] = []
    stored: list[str] = []

    def store(result: dict[str, Any]) -> str:
        stored.append(result["status"])
        return str(result["status"])

    outcome = rl.run_loop(
        plan.runs,
        execute=execute,
        store=store,
        pacing=plan.pacing,
        backoff=backoff or rl.Backoff(),
        sleeper=sleeps.append,
        emit=lines.append,
    )
    return outcome, sleeps, lines, stored


# ---------- 1. modes ----------


def route_settings() -> RouteSettings:
    specs = (ProviderSpec("groq", "m1", "k1", requests_per_minute=20), ProviderSpec("gemini", "m2", "k2", requests_per_minute=10))
    # routes as the environment might have set them: they must be ignored
    return RouteSettings(providers=specs, routes={"investigate": ("gemini",), "respond": ("gemini", "groq")})


def test_single_mode_has_only_groq_routes() -> None:
    settings = route_settings()
    single = rl.mode_settings(settings, "single")
    assert single.routes == {"investigate": ("groq",), "respond": ("groq",)}
    assert settings.routes["investigate"] == ("gemini",)  # the original is not changed


def test_routed_mode_has_both_in_order() -> None:
    routed = rl.mode_settings(route_settings(), "routed")
    assert routed.routes == {"investigate": ("groq", "gemini"), "respond": ("groq", "gemini")}


def test_a_bad_mode_is_refused() -> None:
    with pytest.raises(ValueError):
        rl.mode_settings(route_settings(), "fast")


def test_rpm_overrides_change_only_what_is_given() -> None:
    both = rl.apply_rpm_overrides(route_settings(), groq_rpm=5, gemini_rpm=3)
    assert {p.name: p.requests_per_minute for p in both.providers} == {"groq": 5, "gemini": 3}
    only_groq = rl.apply_rpm_overrides(route_settings(), groq_rpm=7)
    assert {p.name: p.requests_per_minute for p in only_groq.providers} == {"groq": 7, "gemini": 10}
    assert {p.requests_per_minute for p in rl.apply_rpm_overrides(route_settings()).providers} == {20, 10}
    with pytest.raises(ValueError):
        rl.apply_rpm_overrides(route_settings(), groq_rpm=0)


# ---------- 2. pacing ----------


def test_backoff_sequence_and_cap() -> None:
    backoff = rl.Backoff()
    assert [backoff.seconds(n) for n in range(0, 7)] == [0.0, 60.0, 120.0, 240.0, 300.0, 300.0, 300.0]
    assert rl.Backoff(1.0, 5.0).seconds(4) == 5.0
    with pytest.raises(ValueError):
        rl.Backoff(10.0, 5.0)


def test_sleeps_use_backoff_after_a_failure_and_reset_after_a_success() -> None:
    plan = make_plan(2, max_infra_failures=9)
    plan = build_plan(load_scenarios()[:5], "single", 1, plan.pacing)  # 5 runs
    script = Script([INFRA, INFRA, "completed", INFRA, "completed"])
    outcome, sleeps, _, _ = drive(plan, script)
    assert outcome.stop == rl.FINISHED and outcome.runs_done == 5
    # after run 1: 60, run 2: 120, run 3 (success): the plain pause 30, run 4: back to 60, no sleep after the last run
    assert sleeps == [60.0, 120.0, 30.0, 60.0]


def test_the_plain_pause_comes_from_the_pacing_object() -> None:
    plan = build_plan(load_scenarios()[:3], "single", 1, Pacing(run_pause_s=7.0))
    _, sleeps, _, _ = drive(plan, Script([]))
    assert sleeps == [7.0, 7.0]


def test_a_zero_pause_does_not_sleep() -> None:
    plan = build_plan(load_scenarios()[:3], "single", 1, Pacing(run_pause_s=0.0))
    assert drive(plan, Script([]))[1] == []


def test_stop_after_n_infrastructure_failures_in_a_row() -> None:
    plan = build_plan(load_scenarios()[:5], "single", 1, Pacing(max_infra_failures=3))
    script = Script([INFRA] * 5)
    outcome, sleeps, _, stored = drive(plan, script)
    assert (outcome.stop, outcome.runs_done, outcome.infra_failures_in_a_row) == (rl.STOP_INFRA, 3, 3)
    assert len(script.ran) == 3 and len(stored) == 3  # the third line was written before stopping
    assert sleeps == [60.0, 120.0]  # no wait after the run that stopped the loop
    assert rl.exit_code_for(outcome.stop) == 3


def test_a_success_in_between_resets_the_stop_counter() -> None:
    plan = build_plan(load_scenarios()[:5], "single", 1, Pacing(max_infra_failures=3))
    outcome, _, _, _ = drive(plan, Script([INFRA, INFRA, "completed", INFRA, INFRA]))
    assert outcome.stop == rl.FINISHED and outcome.infra_failures_in_a_row == 2


def test_dirty_infrastructure_failures_count_too() -> None:
    plan = build_plan(load_scenarios()[:4], "single", 1, Pacing(max_infra_failures=2))
    outcome, _, _, _ = drive(plan, Script(["infrastructure_failure_dirty", INFRA]))
    assert outcome.stop == rl.STOP_INFRA


def test_call_budget_stops_cleanly_before_the_next_run() -> None:
    plan = build_plan(load_scenarios()[:6], "single", 1, Pacing(max_calls=10))
    script = Script([], calls=4)  # 4 calls per run: 4, 8, 12
    outcome, _, _, stored = drive(plan, script)
    assert (outcome.stop, outcome.runs_done, outcome.calls_used) == (rl.STOP_BUDGET, 3, 12)
    assert len(stored) == 3 and rl.exit_code_for(outcome.stop) == 3


def test_reaching_the_budget_on_the_last_run_is_still_finished() -> None:
    plan = build_plan(load_scenarios()[:2], "single", 1, Pacing(max_calls=8))
    outcome, _, _, _ = drive(plan, Script([], calls=4))
    assert outcome.stop == rl.FINISHED and outcome.calls_used == 8


def test_calls_are_counted_from_the_real_llm_attempts() -> None:
    plan = build_plan(load_scenarios()[:2], "single", 1, Pacing(max_calls=100))
    outcome, _, _, _ = drive(plan, Script([], calls=0))
    assert outcome.calls_used == 0


def test_ctrl_c_stops_the_loop_and_keeps_the_written_lines() -> None:
    plan = build_plan(load_scenarios()[:4], "single", 1, Pacing())
    count = {"n": 0}

    def execute(spec: RunSpec) -> dict[str, Any]:
        count["n"] += 1
        if count["n"] == 2:
            raise KeyboardInterrupt
        return result_for(spec)

    outcome, _, _, stored = drive(plan, execute)
    assert (outcome.stop, outcome.runs_done) == (rl.INTERRUPTED, 1)
    assert stored == ["completed"]  # the cut-off run wrote nothing
    assert rl.exit_code_for(outcome.stop) == 130


def test_ctrl_c_during_a_pause_is_handled_too() -> None:
    plan = build_plan(load_scenarios()[:3], "single", 1, Pacing())

    def sleeper(seconds: float) -> None:
        raise KeyboardInterrupt

    outcome = rl.run_loop(
        plan.runs, execute=Script([]), store=lambda r: r["status"], pacing=plan.pacing,
        backoff=rl.Backoff(), sleeper=sleeper, emit=lambda line: None,
    )
    assert (outcome.stop, outcome.runs_done) == (rl.INTERRUPTED, 1)


# ---------- progress lines ----------


def test_progress_line_has_only_the_agreed_fields() -> None:
    spec = RunSpec("dnr_clean_01", 2, 1)
    line = rl.format_progress(result_for(spec), "completed", 3, 11, 25)
    assert line == "dnr_clean_01 r2 completed | provider groq | calls 2 | 1.5s | total runs 3, calls 11/25"


def test_progress_line_never_shows_a_url_or_a_secret() -> None:
    spec = RunSpec("dnr_clean_01", 1, 1)
    bad = result_for(spec, provider=SECRET)
    bad["scenario_id"] = "http://evil.example/x?key=" + SECRET
    line = rl.format_progress(bad, "completed", 1, 2, 25)
    assert SECRET not in line and "http" not in line and "://" not in line
    url_provider = rl.format_progress(result_for(spec, provider="https://x.example"), "completed", 1, 2, 25)
    assert "x.example" not in url_provider


def test_progress_line_with_no_turns_shows_a_dash() -> None:
    spec = RunSpec("dnr_clean_01", 1, 1)
    empty = result_for(spec, "runner_error")
    empty["turns"] = []
    assert "provider -" in rl.format_progress(empty, "runner_error", 1, 0, 25)


# ---------- orchestrate: fresh start, resume, retry-infra, exit codes ----------


class Harness:
    """Fakes for orchestrate; results go to a real temp file through the real store."""

    def __init__(self, tmp_path: Path, plan: RunPlan, statuses: list[str] | None = None) -> None:
        self.path = rs.results_path("single", tmp_path / "results")
        self.plan = plan
        self.script = Script(statuses or [])
        self.seed_calls = 0
        self.lines: list[str] = []
        self.sleeps: list[float] = []
        self.clean: set[int] = set()  # repeats whose copy is clean (by spec.scenario_id order index)
        self.clean_for: dict[str, bool] = {}

    def apply_seed(self) -> dict[str, int]:
        self.seed_calls += 1
        return {"orders": 5}

    def go(self, retry_infra: bool = False, fresh: bool = False, execute: Any = None) -> int:
        return rl.orchestrate(
            self.plan,
            self.path,
            retry_infra=retry_infra,
            fresh=fresh,
            apply_seed=self.apply_seed,
            is_clean=lambda spec: self.clean_for.get(spec.scenario_id, True),
            execute=execute or self.script,
            resume=lambda retry: "python -m scripts.eval_run --mode single" + (" --retry-infra" if retry else ""),
            sleeper=self.sleeps.append,
            emit=self.lines.append,
        )


def test_fresh_start_seeds_once_and_resume_never(tmp_path: Path) -> None:
    h = Harness(tmp_path, build_plan(load_scenarios()[:2], "single", 1, Pacing()))
    assert h.go() == 0
    assert h.seed_calls == 1  # no results file: fresh start
    assert h.go() == 0
    assert h.go() == 0
    assert h.seed_calls == 1  # the file exists now: resume never seeds
    assert h.go(fresh=True) == 0
    assert h.seed_calls == 2  # only --fresh seeds again


def test_a_finished_key_is_skipped_on_resume(tmp_path: Path) -> None:
    h = Harness(tmp_path, build_plan(load_scenarios()[:3], "single", 1, Pacing()))
    h.go()
    assert len(h.script.ran) == 3
    h.go()
    assert len(h.script.ran) == 3  # nothing ran again
    assert len(h.path.read_text().splitlines()) == 3


def test_resume_after_a_stop_runs_only_what_is_left(tmp_path: Path) -> None:
    plan = build_plan(load_scenarios()[:4], "single", 1, Pacing(max_calls=4))
    h = Harness(tmp_path, plan)  # 2 calls per run: 2 runs fit, then the budget stops it
    assert h.go() == 3
    assert [r.scenario_id for r in h.script.ran] == [s.id for s in load_scenarios()[:2]]
    assert any(line.startswith("to resume: ") for line in h.lines)
    h2 = Harness(tmp_path, plan)  # same file, a new invocation
    h2.go()
    assert [r.scenario_id for r in h2.script.ran] == [s.id for s in load_scenarios()[2:4]]
    assert h2.seed_calls == 0


def test_retry_infra_retries_only_clean_copies(tmp_path: Path) -> None:
    scenarios = load_scenarios()[:3]
    plan = build_plan(scenarios, "single", 1, Pacing(max_infra_failures=9))
    h = Harness(tmp_path, plan, [INFRA, INFRA, "infrastructure_failure_dirty"])
    h.go()
    assert len(h.script.ran) == 3

    h.clean_for = {scenarios[0].id: True, scenarios[1].id: False, scenarios[2].id: True}
    h.script = Script([])
    h.go()  # without --retry-infra: nothing runs
    assert h.script.ran == []

    h.go(retry_infra=True)
    assert [r.scenario_id for r in h.script.ran] == [scenarios[0].id]  # clean one only; dirty status never
    last = rs.read_results(h.path, "single").statuses
    assert last[rs.RunKey(scenarios[0].id, 1, "single")] == "completed"  # the new line won
    assert last[rs.RunKey(scenarios[1].id, 1, "single")] == INFRA  # stays a failure
    assert last[rs.RunKey(scenarios[2].id, 1, "single")] == "infrastructure_failure_dirty"
    assert len(h.path.read_text().splitlines()) == 4  # the retry appended a new line


def test_exit_codes(tmp_path: Path) -> None:
    done = Harness(tmp_path / "a", build_plan(load_scenarios()[:2], "single", 1, Pacing()))
    assert done.go() == 0

    infra = Harness(tmp_path / "b", build_plan(load_scenarios()[:5], "single", 1, Pacing(max_infra_failures=2)), [INFRA] * 5)
    assert infra.go() == 3

    budget = Harness(tmp_path / "c", build_plan(load_scenarios()[:5], "single", 1, Pacing(max_calls=2)))
    assert budget.go() == 3

    calls = {"n": 0}

    def interrupt(spec: RunSpec) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return result_for(spec)

    stop = Harness(tmp_path / "d", build_plan(load_scenarios()[:4], "single", 1, Pacing()))
    assert stop.go(execute=interrupt) == 130
    assert any("interrupted" in line for line in stop.lines)  # the summary is still printed
    assert len(stop.path.read_text().splitlines()) == 1


def test_a_seed_failure_is_refused_with_the_type_only(tmp_path: Path) -> None:
    h = Harness(tmp_path, build_plan(load_scenarios()[:2], "single", 1, Pacing()))

    class SeedBoom(Exception):
        pass

    def boom() -> dict[str, int]:
        raise SeedBoom(f"postgresql://user:{SECRET}@localhost/x")

    h.apply_seed = boom  # type: ignore[method-assign]
    assert h.go() == 1
    text = "\n".join(h.lines)
    assert "SeedBoom" in text and SECRET not in text and "postgresql" not in text and h.script.ran == []


def test_console_output_has_no_secret_or_url(tmp_path: Path) -> None:
    h = Harness(tmp_path, build_plan(load_scenarios()[:2], "single", 1, Pacing()), [INFRA, "completed"])

    def execute(spec: RunSpec) -> dict[str, Any]:
        out = h.script(spec)
        out["turns"][0]["reply"] = "hello"  # reply text is stored in the file but never printed
        return out

    h.go(execute=execute)
    text = "\n".join(h.lines)
    assert "http" not in text and SECRET not in text and "hello" not in text


def test_a_secret_in_a_result_reaches_neither_the_file_nor_the_console(tmp_path: Path) -> None:
    h = Harness(tmp_path, build_plan(load_scenarios()[:1], "single", 1, Pacing()))

    def execute(spec: RunSpec) -> dict[str, Any]:
        out = result_for(spec)
        out["turns"][0]["reply"] = f"here: {SECRET}"
        return out

    h.go(execute=execute)
    assert SECRET not in h.path.read_text() and SECRET not in "\n".join(h.lines)
    assert json.loads(h.path.read_text())["status"] == "runner_error"


# ---------- the command line ----------


def parse(*extra: str) -> Namespace:
    return eval_run.build_parser().parse_args(["--mode", "single", *extra])


def test_resume_command_is_exact_and_safe() -> None:
    args = parse("--only", "dnr_clean_01", "--only", "other_order_tracking_02", "--max-calls", "25", "--groq-rpm", "5")
    assert rl.resume_command(args) == (
        "python -m scripts.eval_run --mode single --k 1 --split dev"
        " --only dnr_clean_01 --only other_order_tracking_02"
        " --pause 30 --turn-pause 5 --max-infra-failures 3 --max-calls 25"
        " --backoff-start 60 --backoff-cap 300 --groq-rpm 5"
    )
    assert rl.resume_command(args, retry_infra=True).endswith(" --retry-infra")


def test_new_flags_have_defaults_from_the_pacing_numbers() -> None:
    args = parse()
    assert (args.backoff_start, args.backoff_cap, args.groq_rpm, args.gemini_rpm, args.fresh) == (60.0, 300.0, None, None, False)


def test_dry_run_still_needs_no_services(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("a dry run must not start the real run")

    monkeypatch.setattr(eval_run, "_real_run", fail)
    assert eval_run.main(["--mode", "single", "--dry-run", "--only", "dnr_clean_01"]) == 0
    assert "dry-run: no database, no network, no model call was made." in capsys.readouterr().out

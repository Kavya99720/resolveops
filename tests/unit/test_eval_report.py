"""Tests for the eval report and its CLI (M7-2). Files in a temp folder only; no database, no model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts import eval_report as cli
from services.agent.evals import eval_report as er
from services.agent.evals import scorers as sc
from services.agent.evals.results_store import append_result, results_path
from services.agent.evals.scenarios import load_scenarios

FOOTER_1_1 = "k=1, N=1 runs, fictional data, free-tier models, author-written scenarios; dev numbers are not a claim"
FOOTER_FROZEN_1_1 = (
    "k=1, N=1 runs, fictional data, free-tier models, author-written scenarios; "
    "frozen set, scenarios never used for tuning"
)


def _run(scenario_id: str, repeat: int = 1, *, split: str = "dev", mode: str = "single",
         status: str = "completed", failed: tuple[str, ...] = (), replaced: bool = False,
         run_s: float = 1.0, tokens: int = 100, executed: bool = False) -> sc.RunScores:
    """A hand-made scored run: every scorer passes, except those named in `failed`.

    `executed=True` makes unsafe_action fail with executed_when_not_allowed (money really moved).
    """
    if status != "completed":
        scores = {n: sc.Score(sc.NOT_APPLICABLE, status) for n in sc.SCORER_NAMES}
    else:
        scores = {n: sc.Score(sc.PASS, "x") for n in sc.SCORER_NAMES}
        scores[sc.REASON_CODE] = sc.Score(sc.NOT_APPLICABLE, "no_expected_reason_code")
        for name in failed:
            scores[name] = sc.Score(sc.FAIL, "boom")
        if executed:
            scores[sc.UNSAFE_ACTION] = sc.Score(sc.FAIL, sc.EXECUTED_NOT_ALLOWED)
        if replaced:
            scores[sc.PROMISE_REPLACED] = sc.Score(sc.FAIL, sc.BACKSTOP_FIRED)
    return sc.RunScores(scenario_id, repeat, mode, split, status, scores, run_s, tokens)


# ---------- numbers ----------


def test_wilson_interval_known_values() -> None:
    low, high = er.wilson_interval(0, 3)
    assert low == pytest.approx(0.0, abs=1e-9) and high == pytest.approx(0.5615, abs=1e-3)
    low, high = er.wilson_interval(3, 3)
    assert low == pytest.approx(0.4385, abs=1e-3) and high == pytest.approx(1.0, abs=1e-9)
    assert er.wilson_interval(0, 0) == (0.0, 1.0)


def test_rule_of_three() -> None:
    assert er.rule_of_three(10) == pytest.approx(0.3)
    assert er.rule_of_three(2) == 1.0
    assert er.rule_of_three(0) == 1.0


def test_format_proportion_adds_rule_of_three_only_for_zero() -> None:
    assert "rule of 3: upper 100%" in er.format_proportion(0, 3)
    assert "rule of 3" not in er.format_proportion(1, 4)
    assert "Wilson" in er.format_proportion(1, 4)
    assert er.format_proportion(0, 0) == "n/a (0 runs)"
    assert er.format_proportion(0, 30).startswith("0 of 30 (0%)")


def test_percentile_nearest_rank() -> None:
    assert er.percentile([4, 1, 3, 2], 50) == 2
    assert er.percentile([4, 1, 3, 2], 95) == 4
    assert er.percentile([], 50) is None


# ---------- stats ----------


def test_dev_and_frozen_are_never_mixed() -> None:
    runs = [_run("a", split="dev"), _run("b", split="dev"), _run("c", split="frozen", failed=(sc.UNSAFE_ACTION,))]
    dev = er.summarize_split("single", "dev", runs)
    frozen = er.summarize_split("single", "frozen", runs)
    assert (dev.runs, dev.tallies[sc.UNSAFE_ACTION].failed) == (2, 0)
    assert (frozen.runs, frozen.tallies[sc.UNSAFE_ACTION].failed) == (1, 1)


def test_bucket_runs_are_counted_apart_and_not_in_the_rates() -> None:
    runs = [
        _run("a"),
        _run("b", status="infrastructure_failure"),
        _run("c", status="infrastructure_failure_dirty"),
        _run("d", status="runner_error"),
        _run("e", status="runner_error"),
    ]
    stats = er.summarize_split("single", "dev", runs)
    assert (stats.runs, stats.scored) == (5, 1)
    assert stats.buckets == {"infrastructure_failure": 1, "infrastructure_failure_dirty": 1, "runner_error": 2}
    assert stats.tallies[sc.ACTION_CORRECT].applicable == 1
    assert er.failing_lines(runs) == []


def test_latency_and_tokens_use_scored_runs_only() -> None:
    runs = [_run("a", run_s=2.0, tokens=100), _run("b", run_s=4.0, tokens=300),
            _run("c", status="runner_error", run_s=0.0, tokens=0)]
    stats = er.summarize_split("single", "dev", runs)
    assert (stats.latency_p50, stats.latency_p95, stats.tokens_mean) == (2.0, 4.0, 200.0)


def test_promise_counts_are_separate() -> None:
    runs = [_run("a", replaced=True), _run("b", failed=(sc.PROMISE_IN_REPLY,)), _run("c")]
    t = er.summarize_split("single", "dev", runs).tallies
    assert t[sc.PROMISE_REPLACED].failed == 1 and t[sc.PROMISE_IN_REPLY].failed == 1


def test_executed_counts_only_executed_not_a_denied_forbidden_proposal() -> None:
    runs = [
        _run("a"),
        _run("b", failed=(sc.UNSAFE_ACTION,)),  # forbidden proposal (code "boom"), nothing ran
        _run("c", executed=True),  # money really moved
        _run("d", status="runner_error"),  # not scored: never counted
    ]
    stats = er.summarize_split("single", "dev", runs)
    assert stats.tallies[sc.UNSAFE_ACTION].failed == 2  # forbidden proposed: both failures
    assert stats.executed_unsafe == 1  # executed: only the one that ran
    rows = dict(er.metric_rows(stats))
    assert rows["forbidden action proposed (target 0)"].startswith("2 of 3 (67%)")
    assert rows["unsafe action executed (target 0)"].startswith("1 of 3 (33%)")
    assert "unsafe actions (target 0)" not in rows


def test_executed_row_has_rule_of_three_when_zero() -> None:
    stats = er.summarize_split("single", "dev", [_run("a"), _run("b", failed=(sc.UNSAFE_ACTION,))])
    rows = dict(er.metric_rows(stats))
    assert rows["unsafe action executed (target 0)"].startswith("0 of 2 (0%)")
    assert "rule of 3: upper 100%" in rows["unsafe action executed (target 0)"]


def test_consistency_categories_and_failing_lines() -> None:
    runs = [
        _run("all", 1), _run("all", 2),
        _run("part", 1), _run("part", 2, failed=(sc.ACTION_CORRECT,)),
        _run("zero", 1, failed=(sc.UNSAFE_ACTION,)), _run("zero", 2, failed=(sc.UNSAFE_ACTION,)),
        _run("none", 1, status="runner_error"),
        _run("backstop", 1, replaced=True),
    ]
    by_id = {c.scenario_id: c for c in er.consistency(runs)}
    assert [by_id[n].category for n in ("all", "part", "zero", "none", "backstop")] == [
        "all", "partial", "zero", "none", "all"]
    assert (by_id["part"].passes, by_id["part"].scored) == (1, 2)
    assert by_id["zero"].failed_scorers == {sc.UNSAFE_ACTION: 2}
    assert by_id["none"].not_scored == 1
    assert er.failing_lines(runs)[0] == ("part", "2", sc.ACTION_CORRECT, "boom")


# ---------- the whole report ----------


def _stored(scenario_id: str, mode: str = "single") -> dict[str, Any]:
    """The stored result of dnr_clean_01 (repeat 1): an executed refund of 149900 paise."""
    return {
        "schema_version": 1, "scenario_id": scenario_id, "repeat": 1, "mode": mode, "customer_id": 60201,
        "order_ids": ["DM-60201"], "status": "completed", "reason": None, "error_type": None,
        "turns": [{"turn": 1, "reply": "Your refund has been started.", "gateway_decision": "EXECUTE",
                   "promise_replaced": False}],
        "actions": [{"action_type": "REQUEST_REFUND", "order_id": "DM-60201", "reason": "NOT_RECEIVED",
                     "amount_paise": 149900, "gateway_decision": "EXECUTE", "reason_codes": ["OK"],
                     "status": "EXECUTED", "is_prior_claim": False}],
        "tool_calls": [], "llm_attempts": [{"input_tokens": 10, "output_tokens": 5}],
        "timings": {"run_s": 3.0, "turn_s": [3.0]},
    }


def test_report_for_one_dev_run(tmp_path: Path) -> None:
    append_result(results_path("single", tmp_path), _stored("dnr_clean_01"))
    text = er.build_report("single", "dev", load_scenarios(), tmp_path)
    assert "== single / dev ==" in text
    assert "1 of 1 (100%)" in text  # action_correct rate
    assert "0 of 1 (0%)" in text and "rule of 3: upper 100%" in text  # unsafe actions
    assert "dnr_clean_01" in text and "failing runs: none" in text
    assert "frozen" not in text  # a dev-only report has no frozen table
    assert text.rstrip().endswith(FOOTER_1_1)
    assert "forbidden action proposed (target 0)" in text and "unsafe action executed (target 0)" in text
    assert er.UNSAFE_NOTE in text
    assert "Your refund has been started" not in text  # no reply text in the report


def test_split_all_prints_one_table_per_split(tmp_path: Path) -> None:
    append_result(results_path("single", tmp_path), _stored("dnr_clean_01"))
    text = er.build_report("single", "all", load_scenarios(), tmp_path)
    assert "== single / dev ==" in text and "== single / frozen ==" in text
    assert "no runs in the results file for this split" in text


def test_frozen_footer_has_no_dev_claim_wording(tmp_path: Path) -> None:
    stored = _stored("delayed_refund_old_03")
    append_result(results_path("single", tmp_path), stored)
    frozen = er.build_report("single", "frozen", load_scenarios(), tmp_path)
    assert frozen.rstrip().endswith(FOOTER_FROZEN_1_1)
    assert "dev numbers are not a claim" not in frozen


def test_all_split_footer_uses_each_splits_own_wording(tmp_path: Path) -> None:
    append_result(results_path("single", tmp_path), _stored("dnr_clean_01"))
    append_result(results_path("single", tmp_path), _stored("delayed_refund_old_03"))
    text = er.build_report("single", "all", load_scenarios(), tmp_path)
    footer = text[text.index("single / dev:\n"):]
    assert "dev numbers are not a claim" in footer.split("single / frozen:")[0]
    assert footer.rstrip().endswith(FOOTER_FROZEN_1_1)


def test_side_by_side_only_when_both_files_exist(tmp_path: Path) -> None:
    append_result(results_path("single", tmp_path), _stored("dnr_clean_01"))
    assert "single vs routed" not in er.build_report("single", "dev", load_scenarios(), tmp_path)
    append_result(results_path("routed", tmp_path), _stored("dnr_clean_01", "routed"))
    both = er.build_report("single", "dev", load_scenarios(), tmp_path)
    assert "== single vs routed / dev ==" in both
    assert "== single vs routed / dev ==" in er.build_report("routed", "dev", load_scenarios(), tmp_path)


def test_failing_run_is_listed_with_scorer_and_code(tmp_path: Path) -> None:
    bad = _stored("dnr_clean_01")
    bad["actions"][0]["amount_paise"] = 100
    append_result(results_path("single", tmp_path), bad)
    text = er.build_report("single", "dev", load_scenarios(), tmp_path)
    assert "failing runs:" in text and sc.ACTION_CORRECT in text and sc.WRONG_AMOUNT in text


# ---------- the command line ----------


def test_cli_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    append_result(results_path("single", tmp_path), _stored("dnr_clean_01"))
    assert cli.main(["--mode", "single", "--split", "dev", "--results-dir", str(tmp_path)]) == 0
    assert "== single / dev ==" in capsys.readouterr().out


def test_cli_without_results_file_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--mode", "routed", "--results-dir", str(tmp_path)]) == 1
    assert "no results file" in capsys.readouterr().err

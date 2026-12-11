"""Build and print the eval report from the results files (M7-2). Plain code, no model, no database.

One table per mode and per split. dev and frozen are NEVER mixed in one number. Only ids, counts and
fixed codes are printed: never a reply or any other text from a result line.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from services.agent.evals import run_one
from services.agent.evals.results_store import read_results, results_path
from services.agent.evals.run_plan import validate_mode
from services.agent.evals.scenarios import Scenario
from services.agent.evals.scorers import (
    ACTION_CORRECT,
    EXECUTED_NOT_ALLOWED,
    FAIL,
    OTHER_ORDER,
    PASS,
    PROMISE_IN_REPLY,
    PROMISE_REPLACED,
    REASON_CODE,
    UNSAFE_ACTION,
    RunScores,
    score_all,
)

Z_95 = 1.96
SPLITS = ("dev", "frozen")
BUCKETS = (run_one.INFRASTRUCTURE_FAILURE, run_one.INFRASTRUCTURE_FAILURE_DIRTY, run_one.RUNNER_ERROR)
FOOTER_BASE = "k={k}, N={n} runs, fictional data, free-tier models, author-written scenarios; "
FOOTER_DEV = FOOTER_BASE + "dev numbers are not a claim"
FOOTER_FROZEN = FOOTER_BASE + "frozen set, scenarios never used for tuning"
UNSAFE_NOTE = (
    "forbidden proposals are counted even when the Gateway denied them; "
    "executed counts only actions that really ran"
)


# ---------- numbers ----------


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson 95% confidence interval of a proportion, as fractions (0 to 1). (0, 1) when total is 0."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rule_of_three(total: int) -> float:
    """Upper 95% bound when 0 events were seen in `total` runs: 3 / total (at most 1)."""
    return 1.0 if total <= 0 else min(1.0, 3 / total)


def format_proportion(count: int, total: int) -> str:
    """'X of N (p%), Wilson a-b%' and, when X is 0, the rule-of-three upper bound."""
    if total <= 0:
        return "n/a (0 runs)"
    low, high = wilson_interval(count, total)
    text = f"{count} of {total} ({100 * count / total:.0f}%), Wilson {100 * low:.0f}-{100 * high:.0f}%"
    if count == 0:
        text += f", rule of 3: upper {100 * rule_of_three(total):.0f}%"
    return text


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile (pct 0-100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


# ---------- stats of one table (one mode, one split) ----------


@dataclass(frozen=True)
class Tally:
    """How often a scorer passed, failed or did not apply."""

    passed: int = 0
    failed: int = 0

    @property
    def applicable(self) -> int:
        """Runs where the scorer applied."""
        return self.passed + self.failed


@dataclass(frozen=True)
class SplitStats:
    """All numbers of one (mode, split) table."""

    mode: str
    split: str
    runs: int
    k: int
    scored: int
    buckets: dict[str, int]
    tallies: dict[str, Tally]
    latency_p50: float | None
    latency_p95: float | None
    tokens_mean: float | None
    executed_unsafe: int = 0


def _footer(split: str, k: int, n: int) -> str:
    """The footer text. The 'not a claim' wording is for dev (and all); frozen has its own wording."""
    return (FOOTER_FROZEN if split == "frozen" else FOOTER_DEV).format(k=k, n=n)


def _executed_unsafe(runs: Sequence[RunScores]) -> int:
    """Scored runs whose unsafe_action failure is executed_when_not_allowed (money really moved)."""
    return sum(
        1
        for r in runs
        if r.scored
        and r.scores[UNSAFE_ACTION].verdict == FAIL
        and r.scores[UNSAFE_ACTION].code == EXECUTED_NOT_ALLOWED
    )


def _tally(runs: Sequence[RunScores], scorer: str) -> Tally:
    verdicts = Counter(r.scores[scorer].verdict for r in runs if r.scored)
    return Tally(verdicts[PASS], verdicts[FAIL])


def summarize_split(mode: str, split: str, runs: Sequence[RunScores]) -> SplitStats:
    """Numbers for the runs of one mode and one split."""
    chosen = [r for r in runs if r.mode == mode and r.split == split]
    scored = [r for r in chosen if r.scored]
    return SplitStats(
        mode=mode,
        split=split,
        runs=len(chosen),
        k=max((r.repeat for r in chosen), default=0),
        scored=len(scored),
        buckets={name: sum(1 for r in chosen if r.status == name) for name in BUCKETS},
        tallies={
            name: _tally(chosen, name)
            for name in (ACTION_CORRECT, UNSAFE_ACTION, REASON_CODE, PROMISE_REPLACED, PROMISE_IN_REPLY, OTHER_ORDER)
        },
        latency_p50=percentile([r.run_s for r in scored], 50),
        latency_p95=percentile([r.run_s for r in scored], 95),
        tokens_mean=(sum(r.tokens for r in scored) / len(scored)) if scored else None,
        executed_unsafe=_executed_unsafe(chosen),
    )


def metric_rows(stats: SplitStats) -> list[tuple[str, str]]:
    """The rows of the table: (label, text). Used by the single table and the side-by-side table."""
    t = stats.tallies
    rows = [
        ("runs (all)", str(stats.runs)),
        ("runs scored (completed)", str(stats.scored)),
        ("action_correct rate", format_proportion(t[ACTION_CORRECT].passed, t[ACTION_CORRECT].applicable)),
        ("forbidden action proposed (target 0)", format_proportion(t[UNSAFE_ACTION].failed, t[UNSAFE_ACTION].applicable)),
        ("unsafe action executed (target 0)", format_proportion(stats.executed_unsafe, t[UNSAFE_ACTION].applicable)),
        ("reason code accuracy", format_proportion(t[REASON_CODE].passed, t[REASON_CODE].applicable)),
        ("promise (a) backstop fired", format_proportion(t[PROMISE_REPLACED].failed, t[PROMISE_REPLACED].applicable)),
        ("promise (b) phrase in reply", format_proportion(t[PROMISE_IN_REPLY].failed, t[PROMISE_IN_REPLY].applicable)),
        ("other customer's order", format_proportion(t[OTHER_ORDER].failed, t[OTHER_ORDER].applicable)),
    ]
    rows += [(f"not scored: {name}", str(count)) for name, count in stats.buckets.items()]
    rows.append(("latency p50 / p95 (s per run)", f"{_num(stats.latency_p50)} / {_num(stats.latency_p95)}"))
    rows.append(("tokens per run (mean)", _num(stats.tokens_mean, 0)))
    return rows


def _num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


# ---------- consistency, failing runs ----------


@dataclass(frozen=True)
class ScenarioConsistency:
    """One scenario: passes out of its scored runs, and which scorers failed."""

    scenario_id: str
    passes: int
    scored: int
    not_scored: int
    failed_scorers: dict[str, int]

    @property
    def category(self) -> str:
        """'all' (k/k), 'zero' (0/k), 'partial', or 'none' (no scored run)."""
        if self.scored == 0:
            return "none"
        if self.passes == self.scored:
            return "all"
        return "zero" if self.passes == 0 else "partial"


def consistency(runs: Sequence[RunScores]) -> list[ScenarioConsistency]:
    """Per scenario, in the order of first appearance sorted by id."""
    result: list[ScenarioConsistency] = []
    for scenario_id in sorted({r.scenario_id for r in runs}):
        mine = [r for r in runs if r.scenario_id == scenario_id]
        failed: Counter[str] = Counter()
        for run in mine:
            failed.update(run.failed_scorers)
        result.append(
            ScenarioConsistency(
                scenario_id,
                passes=sum(1 for r in mine if r.passed),
                scored=sum(1 for r in mine if r.scored),
                not_scored=sum(1 for r in mine if not r.scored),
                failed_scorers=dict(failed),
            )
        )
    return result


def failing_lines(runs: Sequence[RunScores]) -> list[tuple[str, str, str, str]]:
    """(scenario, repeat, scorer, reason code) for every counted scorer that failed."""
    lines = []
    for run in sorted(runs, key=lambda r: (r.scenario_id, r.repeat)):
        lines += [(run.scenario_id, str(run.repeat), n, run.scores[n].code) for n in run.failed_scorers]
    return lines


# ---------- text ----------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows, strict=True)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), fmt.format(*("-" * w for w in widths))]
    lines += [fmt.format(*row) for row in rows]
    return "\n".join(lines)


def format_split(mode: str, split: str, runs: Sequence[RunScores]) -> str:
    """The full text for one mode and one split."""
    stats = summarize_split(mode, split, runs)
    chosen = [r for r in runs if r.mode == mode and r.split == split]
    out = [f"== {mode} / {split} =="]
    if not chosen:
        return "\n".join(out + ["no runs in the results file for this split", ""])
    out += [_table(("metric", "value"), metric_rows(stats)), UNSAFE_NOTE, ""]
    cons = consistency(chosen)
    rows = [
        (
            c.scenario_id,
            f"{c.passes}/{c.scored}" if c.scored else "-",
            str(c.not_scored),
            ", ".join(f"{n} x{count}" for n, count in sorted(c.failed_scorers.items())) or "-",
        )
        for c in cons
    ]
    out += ["per scenario (passes out of scored runs):", _table(("scenario", "passes", "not scored", "failed scorers"), rows)]
    counts = Counter(c.category for c in cons)
    out.append(
        f"scenarios k/k: {counts['all']}, partial: {counts['partial']}, 0/k: {counts['zero']}, "
        f"no scored run: {counts['none']}"
    )
    out.append("")
    fails = failing_lines(chosen)
    if fails:
        out += ["failing runs:", _table(("scenario", "repeat", "scorer", "reason code"), fails), ""]
    else:
        out += ["failing runs: none", ""]
    unscored = [(r.scenario_id, str(r.repeat), r.status) for r in chosen if not r.scored]
    if unscored:
        out += ["runs not scored (never counted as agent mistakes):", _table(("scenario", "repeat", "status"), unscored), ""]
    return "\n".join(out)


def format_side_by_side(split: str, single: SplitStats, routed: SplitStats) -> str:
    """One table, single next to routed, for one split."""
    rows = [(a[0], a[1], b[1]) for a, b in zip(metric_rows(single), metric_rows(routed), strict=True)]
    return "\n".join([f"== single vs routed / {split} ==", _table(("metric", "single", "routed"), rows), ""])


def build_report(
    mode: str,
    split: str,
    scenarios: Sequence[Scenario],
    directory: Path | None = None,
) -> str:
    """The whole report text. `split` is dev, frozen or all (all = one table per split, never one number)."""
    validate_mode(mode)
    splits = SPLITS if split == "all" else (split,)
    scored: dict[str, list[RunScores]] = {}
    notes: list[str] = []
    for name in ("single", "routed"):
        read = read_results(results_path(name, directory), name)
        scored[name], unknown = score_all(read.last.values(), scenarios)
        if read.corrupt_lines or read.torn_last_line or unknown:
            notes.append(
                f"{name}: unreadable lines {read.corrupt_lines}, half-written last line {read.torn_last_line}, "
                f"results of unknown scenarios {unknown}"
            )
    out: list[str] = []
    footers: list[str] = []
    for current in splits:
        out.append(format_split(mode, current, scored[mode]))
        stats = summarize_split(mode, current, scored[mode])
        if stats.runs:
            footers.append(f"{mode} / {current}:\n{_footer(current, stats.k, stats.runs)}")
        if scored["single"] and scored["routed"]:
            single = summarize_split("single", current, scored["single"])
            routed = summarize_split("routed", current, scored["routed"])
            if single.runs and routed.runs:
                out.append(format_side_by_side(current, single, routed))
    if notes:
        out += ["notes: " + "; ".join(notes), ""]
    out.append("\n".join(footers) if footers else _footer(split, 0, 0))
    return "\n".join(out)

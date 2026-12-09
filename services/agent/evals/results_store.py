"""Results storage and resume for eval runs (M7-2 tasks 4 and 5).

One JSONL file per mode (evals/results/<mode>.jsonl), one line per run, append only. Reading takes
the LAST line of each key (scenario_id, repeat, mode), so a retried run simply adds a new line.

Nothing here runs the agent, calls the network or touches a database by itself. The one function that
needs a database (`copy_is_clean`) takes the session as an argument. Messages are numbers and fixed
codes only: never content from a result line.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from sqlalchemy.orm import Session as DbSession

from services.agent.evals import run_one, run_setup
from services.agent.evals.run_plan import RunPlan, RunSpec, validate_mode
from services.agent.evals.scenarios import Scenario, scan_for_secrets

RESULTS_DIR = Path(__file__).resolve().parents[3] / "evals" / "results"

STATUSES = (
    run_one.COMPLETED,
    run_one.INFRASTRUCTURE_FAILURE,
    run_one.INFRASTRUCTURE_FAILURE_DIRTY,
    run_one.RUNNER_ERROR,
)
_SCENARIO_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

# ---------- resume decisions (fixed codes) ----------

RUN_NEW = "run_new"  # no line yet
RUN_RETRY = "run_retry"  # infrastructure failure, --retry-infra, copy still clean
SKIP_COMPLETED = "skip_completed"
SKIP_INFRA = "skip_infra"  # infrastructure failure, no --retry-infra
SKIP_INFRA_NOT_CLEAN = "skip_infra_not_clean"  # --retry-infra, but the copy has extra rows: stays a failure
SKIP_NEVER_RETRY = "skip_never_retry"  # infrastructure_failure_dirty or runner_error


class ResultsError(ValueError):
    """A result dict cannot be stored (no usable key or status). The message holds no content."""


class RunKey(NamedTuple):
    """What identifies one run in a results file."""

    scenario_id: str
    repeat: int
    mode: str


@dataclass(frozen=True)
class ReadResult:
    """What a results file holds. Counts only; nothing from a corrupt line is kept."""

    last: dict[RunKey, dict[str, Any]] = field(default_factory=dict)  # the LAST line of each key
    corrupt_lines: int = 0  # unreadable lines in the middle of the file (skipped)
    torn_last_line: int = 0  # 1 when the file ends in a half-written line (ignored), else 0

    @property
    def statuses(self) -> dict[RunKey, str]:
        """The status of the last line of each key."""
        return {key: str(result["status"]) for key, result in self.last.items()}


# ---------- 1. storage ----------


def results_path(mode: str, directory: Path | None = None) -> Path:
    """evals/results/<mode>.jsonl (or the same name in `directory`, for tests)."""
    return (directory or RESULTS_DIR) / f"{validate_mode(mode)}.jsonl"


def _key_of(result: object) -> RunKey | None:
    """The run key of a result dict, or None if it has no valid key or status."""
    if not isinstance(result, dict):
        return None
    scenario_id, repeat, mode = result.get("scenario_id"), result.get("repeat"), result.get("mode")
    if (
        not isinstance(scenario_id, str)
        or not _SCENARIO_ID.match(scenario_id)
        or isinstance(repeat, bool)
        or not isinstance(repeat, int)
        or not 1 <= repeat <= 3
        or mode not in ("single", "routed")
        or result.get("status") not in STATUSES
    ):
        return None
    return RunKey(scenario_id, repeat, str(mode))


def _secret_safe_line(key: RunKey) -> dict[str, Any]:
    """The line written instead of a result that failed the scan: ids and a fixed reason, no text."""
    return {
        "schema_version": run_one.SCHEMA_VERSION,
        "scenario_id": key.scenario_id,
        "repeat": key.repeat,
        "mode": key.mode,
        "status": run_one.RUNNER_ERROR,
        "reason": run_one.REASON_SECRET_SCAN,
        "error_type": None,
    }


def append_result(
    path: Path,
    result: dict[str, Any],
    fsync: Callable[[int], None] = os.fsync,
) -> str:
    """Append one result as one line: scan, serialise, write, flush, fsync. Returns the status written.

    Fail closed: if the scan finds a secret or an email, a runner_error line with reason
    secret_scan_hit (and no text) is written instead. Raises ResultsError if the dict has no valid
    scenario_id, repeat, mode and status (nothing is written then).
    """
    key = _key_of(result)
    if key is None:
        raise ResultsError("result has no valid scenario_id, repeat, mode and status")
    problems: list[str] = []
    scan_for_secrets(result, problems)
    line = _secret_safe_line(key) if problems else result
    data = (json.dumps(line, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        if _ends_in_torn_line(path):
            data = b"\n" + data  # a crash left half a line: do not glue the new line to it
        handle.write(data)
        handle.flush()
        fsync(handle.fileno())
    return str(line["status"])


def _ends_in_torn_line(path: Path) -> bool:
    """True when the file is not empty and its last byte is not a newline."""
    try:
        size = path.stat().st_size
        if size == 0:
            return False
        with open(path, "rb") as handle:
            handle.seek(size - 1)
            return handle.read(1) != b"\n"
    except OSError:
        return False


# ---------- 3. reading ----------


def read_results(path: Path, mode: str | None = None) -> ReadResult:
    """Read a results file. The LAST line of a key wins.

    A half-written last line (no newline and not valid) is ignored and counted in torn_last_line.
    A bad line in the middle (not JSON, not a result, a bad key or status, or another mode than
    `mode`) is skipped and counted in corrupt_lines. A missing file is an empty result. Never raises
    for the content of the file.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return ReadResult()
    segments = raw.split(b"\n")
    tail = segments.pop()  # text after the last newline: empty, or a line without its newline
    last: dict[RunKey, dict[str, Any]] = {}
    corrupt = 0
    for segment in segments:
        if not segment.strip():
            continue
        parsed = _parse_line(segment, mode)
        if parsed is None:
            corrupt += 1
        else:
            last[parsed[0]] = parsed[1]
    torn = 0
    if tail.strip():
        parsed = _parse_line(tail, mode)
        if parsed is None:
            torn = 1
        else:
            last[parsed[0]] = parsed[1]
    return ReadResult(last, corrupt, torn)


def _parse_line(segment: bytes, mode: str | None) -> tuple[RunKey, dict[str, Any]] | None:
    try:
        value = json.loads(segment.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    key = _key_of(value)
    if key is None or (mode is not None and key.mode != mode):
        return None
    return key, value


# ---------- 4. resume rules ----------


def decide(status: str | None, retry_infra: bool, is_clean: Callable[[], bool]) -> str:
    """What to do with one run, from the status of its last line (None = no line yet).

    completed: skip. infrastructure_failure: skip, unless retry_infra and the copy is still clean
    (`is_clean` is only called then). infrastructure_failure_dirty and runner_error: never retried
    automatically.
    """
    if status is None:
        return RUN_NEW
    if status == run_one.COMPLETED:
        return SKIP_COMPLETED
    if status == run_one.INFRASTRUCTURE_FAILURE:
        if not retry_infra:
            return SKIP_INFRA
        return RUN_RETRY if is_clean() else SKIP_INFRA_NOT_CLEAN
    return SKIP_NEVER_RETRY


@dataclass(frozen=True)
class Remaining:
    """The runs still to do, in plan order, and how every run of the plan was decided."""

    runs: tuple[RunSpec, ...]
    decisions: dict[str, int]  # decision code -> number of runs


def select_remaining(
    plan: RunPlan,
    read: ReadResult,
    retry_infra: bool = False,
    is_clean: Callable[[RunSpec], bool] = lambda spec: True,
) -> Remaining:
    """Apply the resume rules to every run of the plan. `is_clean(spec)` is asked only for retries."""
    statuses = read.statuses
    todo: list[RunSpec] = []
    counts: Counter[str] = Counter()
    for spec in plan.runs:
        status = statuses.get(RunKey(spec.scenario_id, spec.repeat, plan.mode))
        outcome = decide(status, retry_infra, lambda spec=spec: is_clean(spec))
        counts[outcome] += 1
        if outcome in (RUN_NEW, RUN_RETRY):
            todo.append(spec)
    return Remaining(tuple(todo), dict(counts))


def copy_is_clean(db: DbSession, scenario: Scenario, repeat: int) -> bool:
    """True when the run's copy has no action rows beyond the scenario's prior claims (Task 2 check)."""
    context = run_setup.build_run_context(scenario, repeat)
    return run_setup.check_run_clean(db, context).code != run_setup.DIRTY_ROWS


# ---------- 5. fresh start ----------


def should_fresh_start(path: Path, fresh_flag: bool = False) -> bool:
    """Apply the eval seed only if there is no results file yet, or --fresh was given. Never on resume."""
    return run_setup.should_apply_seed(path.exists(), fresh_flag)


# ---------- 6. console summary ----------


@dataclass(frozen=True)
class Summary:
    """Numbers about a results file against a plan."""

    status_counts: dict[str, int]
    finished_per_scenario: dict[str, int]
    remaining_runs: int  # runs of the plan with no line at all
    retryable_infra: int  # runs whose last line is a plain infrastructure_failure
    corrupt_lines: int
    torn_last_line: int


def summarize(read: ReadResult, plan: RunPlan) -> Summary:
    """Counts per status, finished runs per scenario, runs left for the plan, bad-line counts."""
    keys: Iterable[RunKey] = read.last
    status_counts = {name: 0 for name in STATUSES}
    for status in read.statuses.values():
        status_counts[status] += 1
    per_scenario = Counter(key.scenario_id for key in keys)
    wanted = {RunKey(s.scenario_id, s.repeat, plan.mode) for s in plan.runs}
    return Summary(
        status_counts=status_counts,
        finished_per_scenario=dict(sorted(per_scenario.items())),
        remaining_runs=len(wanted - set(read.last)),
        retryable_infra=sum(
            1
            for key, status in read.statuses.items()
            if key in wanted and status == run_one.INFRASTRUCTURE_FAILURE
        ),
        corrupt_lines=read.corrupt_lines,
        torn_last_line=read.torn_last_line,
    )


def format_summary(summary: Summary) -> str:
    """Plain console lines. Numbers and scenario ids only."""
    lines = ["results so far:"]
    lines += [f"  {name}: {count}" for name, count in summary.status_counts.items()]
    lines.append(f"runs left in this plan: {summary.remaining_runs}")
    lines.append(f"infrastructure failures that --retry-infra may retry: {summary.retryable_infra}")
    lines.append(f"unreadable lines skipped: {summary.corrupt_lines}")
    lines.append(f"half-written last line ignored: {summary.torn_last_line}")
    if summary.finished_per_scenario:
        lines.append("finished runs per scenario:")
        lines += [f"  {name}: {count}" for name, count in summary.finished_per_scenario.items()]
    return "\n".join(lines)

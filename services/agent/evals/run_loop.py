"""The eval run loop (M7-2 tasks 6 and 7): modes, pacing, stop rules, resume, progress lines.

No network, database or model is touched here: everything real (the run, the clean check, the seed,
the sleeper) is passed in as a function, so tests use fakes and never wait. Output is numbers, ids
and fixed words only: no keys, URLs, reply text or error text.

Exit codes of `orchestrate`: 0 the loop finished, 1 setup refused, 3 stopped early (too many
infrastructure failures in a row, or the model-call budget), 130 Ctrl+C.
"""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from services.agent.evals import results_store, run_one
from services.agent.evals.run_plan import Pacing, RunPlan, RunSpec, mode_routes, validate_mode
from services.agent.evals.run_setup import fresh_start
from services.agent.settings import PROVIDER_NAMES, RouteSettings

# ---------- exit codes and stop reasons ----------

EXIT_FINISHED = 0
EXIT_REFUSED = 1
EXIT_STOPPED_EARLY = 3
EXIT_INTERRUPTED = 130

FINISHED = "finished"
STOP_INFRA = "too_many_infrastructure_failures"
STOP_BUDGET = "call_budget_reached"
INTERRUPTED = "interrupted"

DEFAULT_BACKOFF_START_S = 60.0
DEFAULT_BACKOFF_CAP_S = 300.0

_INFRA = (run_one.INFRASTRUCTURE_FAILURE, run_one.INFRASTRUCTURE_FAILURE_DIRTY)
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


# ---------- 1. modes ----------


def mode_settings(settings: RouteSettings, mode: str) -> RouteSettings:
    """The route settings for a mode. Routes are set here, never from LLM_ROUTE_* in the environment.

    single = Groq only for every step (a Groq 429 cannot fall back). routed = Groq, then Gemini.
    The caller builds the client with the same build_llm_client for both modes.
    """
    return dataclasses.replace(settings, routes=mode_routes(validate_mode(mode)))


def apply_rpm_overrides(
    settings: RouteSettings, groq_rpm: int | None = None, gemini_rpm: int | None = None
) -> RouteSettings:
    """Replace the per-provider requests-per-minute limit (ProviderSpec.requests_per_minute). None keeps it."""
    wanted = {"groq": groq_rpm, "gemini": gemini_rpm}
    for name, value in wanted.items():
        if value is not None and value < 1:
            raise ValueError(f"{name} requests per minute must be at least 1")
    providers = tuple(
        dataclasses.replace(spec, requests_per_minute=wanted[spec.name])
        if wanted.get(spec.name) is not None
        else spec
        for spec in settings.providers
    )
    return dataclasses.replace(settings, providers=providers)


# ---------- 2. pacing ----------


@dataclass(frozen=True)
class Backoff:
    """Wait after an infrastructure failure: start, doubling each time in a row, never above the cap."""

    start_s: float = DEFAULT_BACKOFF_START_S
    cap_s: float = DEFAULT_BACKOFF_CAP_S

    def __post_init__(self) -> None:
        if self.start_s < 0 or self.cap_s < self.start_s:
            raise ValueError("backoff start must be 0 or more and the cap not below the start")

    def seconds(self, failures_in_a_row: int) -> float:
        """60, 120, 240, 300, 300 ... for 1, 2, 3, 4, 5 failures in a row (with the defaults)."""
        if failures_in_a_row < 1:
            return 0.0
        return min(self.start_s * (2 ** (failures_in_a_row - 1)), self.cap_s)


@dataclass(frozen=True)
class LoopOutcome:
    """How the loop ended, in numbers."""

    stop: str  # FINISHED, STOP_INFRA, STOP_BUDGET or INTERRUPTED
    runs_done: int
    calls_used: int
    infra_failures_in_a_row: int


def _safe(text: object) -> str:
    """A short plain word for the console: letters, digits, _ . - and at most 80 characters, else '?'.

    No colon and no slash are allowed, so a URL can never pass through.
    """
    value = str(text)
    return value if _TOKEN.match(value) else "?"


def format_progress(result: Mapping[str, Any], status: str, runs_done: int, calls_used: int, max_calls: int) -> str:
    """ONE short line per run: scenario, repeat, status, final provider, calls, seconds, running totals."""
    turns = result.get("turns") or []
    provider = (turns[-1].get("final_provider") if turns else None) or "-"
    if provider not in ("-", *PROVIDER_NAMES):
        provider = "?"  # only the fixed provider names are ever printed
    calls = len(result.get("llm_attempts") or [])
    seconds = (result.get("timings") or {}).get("run_s", 0)
    return (
        f"{_safe(result.get('scenario_id'))} r{_safe(result.get('repeat'))} {_safe(status)}"
        f" | provider {_safe(provider)} | calls {calls} | {seconds:g}s"
        f" | total runs {runs_done}, calls {calls_used}/{max_calls}"
    )


def run_loop(
    runs: Sequence[RunSpec],
    *,
    execute: Callable[[RunSpec], dict[str, Any]],
    store: Callable[[dict[str, Any]], str],
    pacing: Pacing,
    backoff: Backoff,
    sleeper: Callable[[float], None],
    emit: Callable[[str], None],
) -> LoopOutcome:
    """Run the given runs in order with pauses, backoff, the stop rule and the call budget.

    `execute(spec)` returns a result dict; `store(result)` writes it and returns the status written.
    Stops cleanly (after writing the current line) when max_infra_failures infrastructure failures
    happened in a row, or before a run when max_calls model calls are already used. Ctrl+C returns
    INTERRUPTED; a run cut off in the middle writes no line (the next resume runs it again, or
    refuses it as a dirty copy if the agent already stored a row).
    """
    calls_used = 0
    streak = 0
    done = 0
    try:
        for index, spec in enumerate(runs):
            if calls_used >= pacing.max_calls:
                return LoopOutcome(STOP_BUDGET, done, calls_used, streak)
            result = execute(spec)
            calls_used += len(result.get("llm_attempts") or [])
            status = store(result)
            done += 1
            emit(format_progress(result, status, done, calls_used, pacing.max_calls))
            failed = status in _INFRA
            if failed:
                streak += 1
            elif status == run_one.COMPLETED:
                streak = 0
            if streak >= pacing.max_infra_failures:
                return LoopOutcome(STOP_INFRA, done, calls_used, streak)
            if index < len(runs) - 1:
                wait = max(pacing.run_pause_s, backoff.seconds(streak) if failed else 0.0)
                if wait > 0:
                    sleeper(wait)
    except KeyboardInterrupt:
        return LoopOutcome(INTERRUPTED, done, calls_used, streak)
    return LoopOutcome(FINISHED, done, calls_used, streak)


def exit_code_for(stop: str) -> int:
    """0 finished, 3 stopped early, 130 interrupted."""
    return {FINISHED: EXIT_FINISHED, INTERRUPTED: EXIT_INTERRUPTED}.get(stop, EXIT_STOPPED_EARLY)


# ---------- the whole run after the guards ----------


def resume_command(args: Any, retry_infra: bool = False) -> str:
    """The exact command that continues this run (numbers, ids and flag names only)."""
    parts = ["python", "-m", "scripts.eval_run", "--mode", str(args.mode), "--k", str(args.k), "--split", str(args.split)]
    for name in args.only:
        parts += ["--only", str(name)]
    parts += [
        "--pause", f"{args.pause:g}",
        "--turn-pause", f"{args.turn_pause:g}",
        "--max-infra-failures", str(args.max_infra_failures),
        "--max-calls", str(args.max_calls),
        "--backoff-start", f"{args.backoff_start:g}",
        "--backoff-cap", f"{args.backoff_cap:g}",
    ]
    for flag, value in (("--groq-rpm", args.groq_rpm), ("--gemini-rpm", args.gemini_rpm)):
        if value is not None:
            parts += [flag, str(value)]
    if retry_infra:
        parts.append("--retry-infra")
    return " ".join(parts)


def orchestrate(
    plan: RunPlan,
    path: Path,
    *,
    retry_infra: bool,
    fresh: bool,
    apply_seed: Callable[[], dict[str, int]],
    is_clean: Callable[[RunSpec], bool],
    execute: Callable[[RunSpec], dict[str, Any]],
    resume: Callable[[bool], str],
    backoff: Backoff | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    emit: Callable[[str], None] = print,
    append: Callable[[Path, dict[str, Any]], str] = results_store.append_result,
) -> int:
    """Fresh-start decision, resume filter, summary, the loop, final summary. Returns the exit code."""
    try:
        if results_store.should_fresh_start(path, fresh):
            counts = fresh_start(apply_seed)  # once, and only here: a resume never gets here
            emit(f"fresh start: eval seed applied ({sum(counts.values())} rows)")
        else:
            emit("resume: results file found, the eval seed is NOT applied again")
        read = results_store.read_results(path, plan.mode)
        remaining = results_store.select_remaining(plan, read, retry_infra, is_clean)
    except KeyboardInterrupt:
        emit("interrupted before the first run")
        return EXIT_INTERRUPTED
    except Exception as error:  # noqa: BLE001 - the text could hold a URL or a password
        emit(f"REFUSED: setup_failed ({type(error).__name__})")
        return EXIT_REFUSED

    emit(results_store.format_summary(results_store.summarize(read, plan)))
    emit(f"runs to do now: {len(remaining.runs)}  decisions: {dict(sorted(remaining.decisions.items()))}")

    outcome = run_loop(
        remaining.runs,
        execute=execute,
        store=lambda result: append(path, result),
        pacing=plan.pacing,
        backoff=backoff or Backoff(),
        sleeper=sleeper,
        emit=emit,
    )

    final = results_store.summarize(results_store.read_results(path, plan.mode), plan)
    emit(f"stopped: {outcome.stop}  (runs this time: {outcome.runs_done}, model calls: {outcome.calls_used})")
    emit(results_store.format_summary(final))
    if outcome.stop != FINISHED:
        emit(f"to resume: {resume(False)}")
    elif final.retryable_infra:
        emit(f"to retry infrastructure failures: {resume(True)}")
    return exit_code_for(outcome.stop)

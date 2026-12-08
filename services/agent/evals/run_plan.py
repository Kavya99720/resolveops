"""Plan an eval run: which scenarios, how many repeats, how many model calls to expect.

Pure logic: no database, no network, no model, never reads .env. The CLI (scripts/eval_run.py)
uses it for --dry-run and, later, to drive the real run.

Order of runs: repeat by repeat (repeat 1 of every scenario, then repeat 2, ...). The repeats of
one scenario are then far apart in time, and a quota problem shows up early.

The call and token numbers are ESTIMATES. They come from flags with defaults, so the trial run can
replace them with measured values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from services.agent.evals.scenarios import Scenario
from services.agent.settings import ROUTE_NODES

MODES = ("single", "routed")
SPLIT_CHOICES = ("dev", "frozen", "all")
MIN_K = 1
MAX_K = 3  # the seed holds exactly 3 copies

DEFAULT_RUN_PAUSE_S = 30.0  # between two runs
DEFAULT_TURN_PAUSE_S = 5.0  # between two messages of one run
DEFAULT_MAX_INFRA_FAILURES = 3  # stop after this many infrastructure failures in a row
DEFAULT_MAX_CALLS = 100  # model calls per invocation; the run stops cleanly when reached
DEFAULT_CALLS_PER_TURN = 4  # typical; the trial run will measure the real number
DEFAULT_TOKENS_PER_CALL = 2000  # typical input tokens per call (from the Groq 429 evidence)
LOW_CALLS_PER_TURN = 3
HIGH_CALLS_PER_TURN = 8  # the per-turn cap (LlmSettings.max_llm_calls)


class PlanError(ValueError):
    """The requested run is not valid. The message is plain text without secrets."""


@dataclass(frozen=True)
class Pacing:
    """Pacing and budget settings. Every value can be overridden by a CLI flag."""

    run_pause_s: float = DEFAULT_RUN_PAUSE_S
    turn_pause_s: float = DEFAULT_TURN_PAUSE_S
    max_infra_failures: int = DEFAULT_MAX_INFRA_FAILURES
    max_calls: int = DEFAULT_MAX_CALLS
    calls_per_turn: int = DEFAULT_CALLS_PER_TURN
    tokens_per_call: int = DEFAULT_TOKENS_PER_CALL

    def __post_init__(self) -> None:
        """Reject values that make no sense."""
        if self.run_pause_s < 0 or self.turn_pause_s < 0:
            raise PlanError("pauses must be 0 or more seconds")
        if self.max_infra_failures < 1:
            raise PlanError("max infrastructure failures must be at least 1")
        if self.max_calls < 1:
            raise PlanError("max calls must be at least 1")
        if self.calls_per_turn < 1 or self.tokens_per_call < 1:
            raise PlanError("calls per turn and tokens per call must be at least 1")


@dataclass(frozen=True)
class RunSpec:
    """One run: one scenario in one repeat (repeat = which copy of the seed it uses)."""

    scenario_id: str
    repeat: int
    turns: int


@dataclass(frozen=True)
class RunPlan:
    """Everything a run will do, before it does anything."""

    mode: str
    k: int
    runs: tuple[RunSpec, ...]
    pacing: Pacing

    @property
    def scenario_count(self) -> int:
        """How many different scenarios are in the plan."""
        return len({r.scenario_id for r in self.runs})

    @property
    def turns(self) -> int:
        """Customer messages in the whole plan."""
        return sum(r.turns for r in self.runs)

    def calls(self, per_turn: int) -> int:
        """Model calls if every turn needs `per_turn` calls."""
        return self.turns * per_turn

    @property
    def calls_typical(self) -> int:
        """Expected model calls (uses the configured calls per turn)."""
        return self.calls(self.pacing.calls_per_turn)

    @property
    def tokens_typical(self) -> int:
        """Expected input tokens."""
        return self.calls_typical * self.pacing.tokens_per_call

    @property
    def pause_seconds(self) -> float:
        """Time spent only on the planned pauses (model time comes on top)."""
        run_gaps = max(len(self.runs) - 1, 0)
        turn_gaps = self.turns - len(self.runs)
        return run_gaps * self.pacing.run_pause_s + turn_gaps * self.pacing.turn_pause_s

    @property
    def runs_within_budget(self) -> int:
        """About how many runs fit into --max-calls, using the typical calls per turn."""
        spent = 0
        done = 0
        for run in self.runs:
            spent += run.turns * self.pacing.calls_per_turn
            if spent > self.pacing.max_calls:
                break
            done += 1
        return done


def validate_k(k: object) -> int:
    """k must be a whole number from 1 to 3. Returns it, or raises PlanError."""
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_K <= k <= MAX_K:
        raise PlanError(f"k must be a whole number from {MIN_K} to {MAX_K}")
    return k


def validate_mode(mode: object) -> str:
    """mode must be 'single' or 'routed'."""
    if mode not in MODES:
        raise PlanError(f"mode must be one of: {', '.join(MODES)}")
    return str(mode)


def select_scenarios(
    scenarios: Sequence[Scenario], split: str = "all", only: Sequence[str] = ()
) -> list[Scenario]:
    """Pick scenarios by split, then by --only ids. Keeps the file order.

    With --only, the ids are chosen from ALL scenarios (a named scenario is run even if it is not in
    the split) but an --only id from a different split than --split is refused, so a frozen
    scenario is never run by accident in a dev run.
    """
    if split not in SPLIT_CHOICES:
        raise PlanError(f"split must be one of: {', '.join(SPLIT_CHOICES)}")
    by_id = {s.id: s for s in scenarios}
    unknown = [name for name in dict.fromkeys(only) if name not in by_id]
    if unknown:
        raise PlanError(f"unknown scenario id(s): {', '.join(unknown)}")
    chosen = [s for s in scenarios if split == "all" or s.split == split]
    if only:
        wanted = set(only)
        outside = sorted(wanted - {s.id for s in chosen})
        if outside:
            raise PlanError(f"scenario(s) not in split '{split}': {', '.join(outside)}")
        chosen = [s for s in chosen if s.id in wanted]
    if not chosen:
        raise PlanError("no scenarios selected")
    return chosen


def build_plan(
    scenarios: Sequence[Scenario],
    mode: str,
    k: int,
    pacing: Pacing | None = None,
) -> RunPlan:
    """Build the list of runs: every selected scenario, for repeats 1..k, repeat by repeat."""
    validate_mode(mode)
    validate_k(k)
    runs = tuple(
        RunSpec(s.id, repeat, len(s.messages)) for repeat in range(1, k + 1) for s in scenarios
    )
    return RunPlan(mode=mode, k=k, runs=runs, pacing=pacing or Pacing())


def mode_routes(mode: str, nodes: Sequence[str] = ROUTE_NODES) -> dict[str, tuple[str, ...]]:
    """Providers per graph step for a mode. single = Groq only (no fallback); routed = Groq, then Gemini."""
    validate_mode(mode)
    names = ("groq",) if mode == "single" else ("groq", "gemini")
    return {node: names for node in nodes}


def _minutes(seconds: float) -> str:
    """Seconds as a short 'about N min' text."""
    return f"about {max(math.ceil(seconds / 60), 0)} min"


def format_plan(plan: RunPlan) -> str:
    """The dry-run text. Plain lines, no secrets, no model text."""
    p = plan.pacing
    lines = [
        f"mode: {plan.mode}  (providers per step: {', '.join(mode_routes(plan.mode)['investigate'])})",
        f"scenarios: {plan.scenario_count}   repeats (k): {plan.k}   runs: {len(plan.runs)}   customer messages: {plan.turns}",
        "",
        "runs (repeat by repeat):",
    ]
    for repeat in range(1, plan.k + 1):
        items = [f"{r.scenario_id}{f' ({r.turns} msgs)' if r.turns > 1 else ''}" for r in plan.runs if r.repeat == repeat]
        lines.append(f"  repeat {repeat}: " + ", ".join(items))
    lines += [
        "",
        "estimate (not measured; set with --calls-per-turn and --tokens-per-call):",
        f"  model calls: about {plan.calls_typical}"
        f"  (low {plan.calls(LOW_CALLS_PER_TURN)}, high {plan.calls(HIGH_CALLS_PER_TURN)})",
        f"  input tokens: about {plan.tokens_typical}  ({p.calls_per_turn} calls per message, {p.tokens_per_call} tokens per call)",
        f"  time in pauses only: {_minutes(plan.pause_seconds)}  ({p.run_pause_s:g}s between runs, {p.turn_pause_s:g}s between messages)",
        "",
        f"budget: --max-calls {p.max_calls}; stop after {p.max_infra_failures} infrastructure failures in a row",
    ]
    if plan.calls_typical > p.max_calls:
        lines.append(
            f"  note: the estimate is above the budget, so the run would stop cleanly after about "
            f"{plan.runs_within_budget} of {len(plan.runs)} runs; start it again to resume"
        )
    lines.append("dry-run: no database, no network, no model call was made.")
    return "\n".join(lines)

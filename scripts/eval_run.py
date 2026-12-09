"""Run the agent eval scenarios through the real agent (M7-2 runner). Task 1: CLI, guards, dry-run.

Run from the project root, with the virtual environment active:

    python -m scripts.eval_run --mode single --k 1 --split dev --dry-run

--dry-run prints the plan and the estimated model calls. It touches no database, no network and
no model, and it never reads .env. Without --dry-run it runs the plan for real (smoke database,
Commerce on port 8003, real models), appends one line per run to evals/results/<mode>.jsonl and can
be started again to resume.

Exit codes: 0 finished (or dry-run printed), 1 a guard refused, 2 bad options or bad scenario file,
3 stopped early (infrastructure failures in a row, or the call budget), 130 Ctrl+C.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Any

from scripts.smoke_env import SmokeGuardError, guard_environment
from services.agent.evals.run_loop import (
    DEFAULT_BACKOFF_CAP_S,
    DEFAULT_BACKOFF_START_S,
    EXIT_INTERRUPTED,
    EXIT_REFUSED,
    Backoff,
    apply_rpm_overrides,
    mode_settings,
    orchestrate,
    resume_command,
)
from services.agent.evals.run_plan import (
    DEFAULT_CALLS_PER_TURN,
    DEFAULT_MAX_CALLS,
    DEFAULT_MAX_INFRA_FAILURES,
    DEFAULT_RUN_PAUSE_S,
    DEFAULT_TOKENS_PER_CALL,
    DEFAULT_TURN_PAUSE_S,
    MAX_K,
    MIN_K,
    MODES,
    SPLIT_CHOICES,
    Pacing,
    PlanError,
    RunPlan,
    RunSpec,
    build_plan,
    format_plan,
    select_scenarios,
)
from services.agent.evals.scenarios import Scenario, ScenarioError, load_scenarios


def _seconds(value: str) -> float:
    """argparse type: seconds, 0 or more."""
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def _positive_int(value: str) -> int:
    """argparse type: a whole number, 1 or more."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    """The command line. Every pacing number has a default and a flag (nothing is hard-coded)."""
    parser = argparse.ArgumentParser(description="Run the agent eval scenarios (real models, smoke database only).")
    parser.add_argument("--mode", required=True, choices=MODES, help="single = Groq only; routed = Groq then Gemini")
    parser.add_argument("--k", type=int, default=1, help=f"repeats per scenario, {MIN_K} to {MAX_K} (default 1)")
    parser.add_argument("--only", action="append", default=[], metavar="ID", help="run only this scenario id (repeatable)")
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="dev", help="dev (default), frozen or all")
    parser.add_argument("--pause", type=_seconds, default=DEFAULT_RUN_PAUSE_S, metavar="S", help=f"seconds between runs (default {DEFAULT_RUN_PAUSE_S:g})")
    parser.add_argument("--turn-pause", type=_seconds, default=DEFAULT_TURN_PAUSE_S, metavar="S", help=f"seconds between messages of one run (default {DEFAULT_TURN_PAUSE_S:g})")
    parser.add_argument("--max-infra-failures", type=_positive_int, default=DEFAULT_MAX_INFRA_FAILURES, metavar="N", help=f"stop after N infrastructure failures in a row (default {DEFAULT_MAX_INFRA_FAILURES})")
    parser.add_argument("--max-calls", type=_positive_int, default=DEFAULT_MAX_CALLS, metavar="N", help=f"stop cleanly after N model calls (default {DEFAULT_MAX_CALLS})")
    parser.add_argument("--calls-per-turn", type=_positive_int, default=DEFAULT_CALLS_PER_TURN, metavar="N", help=f"estimate only: model calls per message (default {DEFAULT_CALLS_PER_TURN})")
    parser.add_argument("--tokens-per-call", type=_positive_int, default=DEFAULT_TOKENS_PER_CALL, metavar="N", help=f"estimate only: input tokens per call (default {DEFAULT_TOKENS_PER_CALL})")
    parser.add_argument("--backoff-start", type=_seconds, default=DEFAULT_BACKOFF_START_S, metavar="S", help=f"first wait after an infrastructure failure, doubling each time in a row (default {DEFAULT_BACKOFF_START_S:g})")
    parser.add_argument("--backoff-cap", type=_seconds, default=DEFAULT_BACKOFF_CAP_S, metavar="S", help=f"longest wait after an infrastructure failure (default {DEFAULT_BACKOFF_CAP_S:g})")
    parser.add_argument("--groq-rpm", type=_positive_int, default=None, metavar="N", help="override the Groq requests-per-minute limiter (default: from the settings)")
    parser.add_argument("--gemini-rpm", type=_positive_int, default=None, metavar="N", help="override the Gemini requests-per-minute limiter (default: from the settings)")
    parser.add_argument("--fresh", action="store_true", help="apply the eval seed even if a results file exists (it does not clear the agent tables)")
    parser.add_argument("--retry-infra", action="store_true", help="retry runs recorded as infrastructure_failure (not the dirty ones)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the estimate; no database, no network, no model")
    return parser


def _guard_line() -> tuple[bool, str]:
    """Run the smoke guards on this terminal's environment (pure checks). Returns (ok, text)."""
    try:
        guard_environment(os.environ)
    except SmokeGuardError as error:
        return False, str(error)
    return True, "OK"


def main(argv: Sequence[str] | None = None) -> int:
    """Parse options, build the plan, then dry-run or (later) run."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        pacing = Pacing(
            run_pause_s=args.pause,
            turn_pause_s=args.turn_pause,
            max_infra_failures=args.max_infra_failures,
            max_calls=args.max_calls,
            calls_per_turn=args.calls_per_turn,
            tokens_per_call=args.tokens_per_call,
        )
        chosen = select_scenarios(load_scenarios(), args.split, args.only)
        plan = build_plan(chosen, args.mode, args.k, pacing)
    except (PlanError, ScenarioError) as error:
        print(f"ERROR: {error}")
        return 2

    ok, guard_text = _guard_line()
    if args.dry_run:
        print(format_plan(plan))
        print(f"environment guards (read from this terminal only): {'OK' if ok else 'would REFUSE: ' + guard_text}")
        return 0
    if not ok:
        print(f"REFUSED: {guard_text}")
        return 1
    try:
        return _real_run(args, plan, {s.id: s for s in chosen})
    except KeyboardInterrupt:
        print("interrupted")
        return EXIT_INTERRUPTED


def _real_run(args: argparse.Namespace, plan: RunPlan, by_id: dict[str, Scenario]) -> int:
    """Guards, then the seed decision, the resume filter and the loop. Prints fixed codes only (no keys, no URLs)."""
    # Heavy imports are here, so --dry-run stays light.
    from sqlalchemy import create_engine

    from services.agent.db.base import make_session_factory
    from services.agent.evals.results_store import copy_is_clean, results_path
    from services.agent.evals.run_one import run_one
    from services.agent.evals.run_setup import run_guards
    from services.agent.gateway.config import load_policy_config
    from services.agent.graph.runner import AgentRunner, commerce_factory
    from services.agent.llm.router import build_llm_client
    from services.agent.rag.chunker import load_policy_chunks
    from services.agent.rag.retriever import FastEmbedEmbedder, PolicyRetriever
    from services.agent.settings import load_route_settings, load_settings
    from services.agent.tools.read_tools import TOOL_SPECS
    from services.agent.tools.results import ListRecorder

    url = guard_environment(os.environ)  # (a) smoke guards; already known to pass
    try:
        route_settings = load_route_settings()  # loads .env; values are never printed
        commerce_settings = load_settings()
    except RuntimeError:
        print("REFUSED: settings_invalid")
        return EXIT_REFUSED

    engine = create_engine(url)
    try:
        failed = [r for r in run_guards(args.mode, engine, os.environ.get("COMMERCE_BASE_URL")) if not r.ok]
        if failed:  # keys, marker, then Commerce /healthz; the first refusal only
            print(f"REFUSED: {failed[0].code}")
            return EXIT_REFUSED
        try:
            settings = apply_rpm_overrides(mode_settings(route_settings, args.mode), args.groq_rpm, args.gemini_rpm)
            print("Loading the policy index (the first run downloads the embedding model)...")
            policy = PolicyRetriever(load_policy_chunks(), FastEmbedEmbedder())
            llm = build_llm_client(settings, TOOL_SPECS)  # same builder for both modes
            session_factory = make_session_factory(engine)
            recorder = ListRecorder()
            runner = AgentRunner(
                llm,
                policy,
                commerce_factory(commerce_settings),
                recorder,
                db_factory=session_factory,
                policy_config=load_policy_config(),
            )
        except Exception as error:  # noqa: BLE001 - type only
            print(f"REFUSED: setup_failed ({type(error).__name__})")
            return EXIT_REFUSED

        def execute(spec: RunSpec) -> dict[str, Any]:
            return run_one(
                by_id[spec.scenario_id],
                spec.repeat,
                args.mode,
                runner,
                session_factory,
                recorder=recorder,
                llm_client=llm,
                turn_pause=plan.pacing.turn_pause_s,
            )

        def is_clean(spec: RunSpec) -> bool:
            with session_factory() as db:
                return copy_is_clean(db, by_id[spec.scenario_id], spec.repeat)

        return orchestrate(
            plan,
            results_path(args.mode),
            retry_infra=args.retry_infra,
            fresh=args.fresh,
            apply_seed=_apply_seed,
            is_clean=is_clean,
            execute=execute,
            resume=lambda retry: resume_command(args, retry),
            backoff=Backoff(args.backoff_start, args.backoff_cap),
        )
    finally:
        engine.dispose()


def _apply_seed() -> dict[str, int]:
    """The eval seed (it has its own guards). Called once on a fresh start, never on resume."""
    from services.agent.evals.seed import apply_eval_seed

    return apply_eval_seed()


if __name__ == "__main__":
    sys.exit(main())

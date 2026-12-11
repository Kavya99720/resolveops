"""Print the agent eval report from evals/results/<mode>.jsonl (M7-2). Reads files only.

Run from the project root, with the virtual environment active:

    python -m scripts.eval_report --mode single --split dev

--split all prints one table for dev and one for frozen (they are never mixed in one number).
When both evals/results/single.jsonl and routed.jsonl exist, a single-vs-routed table follows.
It touches no database, no network and no model, and it never reads .env.

Exit codes: 0 printed, 1 no results file for the mode, 2 bad scenario file.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from services.agent.evals.eval_report import build_report
from services.agent.evals.results_store import results_path
from services.agent.evals.run_plan import MODES, SPLIT_CHOICES
from services.agent.evals.scenarios import ScenarioError, load_scenarios


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Print the agent eval report (reads result files only).")
    parser.add_argument("--mode", required=True, choices=MODES, help="which results file: single or routed")
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="all", help="dev, frozen or all (default all)")
    parser.add_argument("--results-dir", type=Path, default=None, help="folder with the result files (default evals/results)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report. Returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        scenarios = load_scenarios()
    except ScenarioError as error:
        print(error, file=sys.stderr)
        return 2
    if not results_path(args.mode, args.results_dir).exists():
        print(f"no results file for mode {args.mode}: {results_path(args.mode, args.results_dir)}", file=sys.stderr)
        return 1
    print(build_report(args.mode, args.split, scenarios, args.results_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

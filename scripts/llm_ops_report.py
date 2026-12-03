"""LLM Ops report: calls, errors, fallbacks, latency, tokens and estimated cost per provider + model.

    python -m scripts.llm_ops_report
    python -m scripts.llm_ops_report --since 2026-12-01
    python -m scripts.llm_ops_report --session <session id>
    python -m scripts.llm_ops_report --prices config/llm_prices.json

Read-only. DATABASE_URL must be set in THIS terminal (it is not read from .env, so a report never
hits a database by accident). The URL is never printed. Output is plain text: numbers and names
only. Prices come from config/llm_prices.json when that file exists (see
config/llm_prices.example.json); a missing file or entry means cost 0.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from services.agent.ops.prices import PriceFileError, load_prices
from services.agent.ops.report import build_report, format_report, load_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRICES = ROOT / "config" / "llm_prices.json"


def parse_since(text: str) -> datetime:
    """An ISO date or date-time (for example 2026-12-01 or 2026-12-01T09:30). No zone means UTC."""
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use an ISO date or time, for example 2026-12-01") from None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def main(argv: list[str] | None = None) -> int:
    """Print the report. Exit codes: 0 ok, 1 refused or failed, 2 bad price file."""
    parser = argparse.ArgumentParser(description="LLM Ops report (read-only).")
    parser.add_argument("--since", type=parse_since, help="only rows started at or after this time")
    parser.add_argument("--session", help="only rows of this session id")
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES, help="price file (JSON)")
    args = parser.parse_args(argv)

    url = os.environ.get("DATABASE_URL")
    if not url:
        print("REFUSED: DATABASE_URL is not set in this terminal.")
        return 1
    try:
        prices = load_prices(args.prices)
    except PriceFileError as error:
        print(f"PRICE FILE ERROR: {error}")
        return 2
    try:
        engine = create_engine(url)
        try:
            with Session(engine) as session:
                calls, turns = load_rows(session, args.since, args.session)
        finally:
            engine.dispose()
    except Exception as error:  # noqa: BLE001 - the text could hold the URL; print the type only
        print(f"REPORT FAILED: {type(error).__name__} (is the database up and migrated?)")
        return 1
    print(f"prices: {len(prices)} entries" if prices else "prices: none (all costs are 0)")
    print(format_report(build_report(calls, turns, prices)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

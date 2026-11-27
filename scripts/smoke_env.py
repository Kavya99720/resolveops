"""The smoke test database: reset it, check it, and the guards that keep it away from real data.

    python -m scripts.smoke_env reset     # drop and rebuild the smoke database, seed Commerce
    python -m scripts.smoke_env check     # read-only: guards, agent tables empty, marker present

Run it from the project root with the virtual environment active, in a terminal where YOU set
(see docs/TASKS.md, M5-8):

    $env:DATABASE_URL = "<your own credentials>@localhost:<port>/returnpilot_smoke"
    $env:COMMERCE_BASE_URL = "http://localhost:8003"

The URL comes ONLY from the terminal environment (never from .env), so a normal terminal has no
smoke URL and these commands refuse. They can only ever drop a database named returnpilot_smoke
on this computer. The URL, user and password are never printed. The audit table is append-only
(a trigger blocks UPDATE, DELETE and TRUNCATE), so the only way to start clean is to drop the
whole database, which is why a separate database is used.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine, make_url

SMOKE_DB = "returnpilot_smoke"
SMOKE_COMMERCE_PORT = 8003
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MARKER_ORDER = "DM-20001"  # customer 2's order: no scenario uses it
MARKER_AWB = "SMOKEDB0001"  # set on that order's shipment in the smoke database only
ROOT = Path(__file__).resolve().parents[1]


class SmokeGuardError(Exception):
    """A safety guard refused. The message is fixed text: it never contains a URL or credentials."""


# ---------- guards (pure; unit-tested) ----------


def parse_smoke_database_url(raw: str | None) -> URL:
    """The smoke database URL, or SmokeGuardError. Only returnpilot_smoke on this computer passes."""
    if not raw:
        raise SmokeGuardError("DATABASE_URL is not set in this terminal.")
    try:
        url = make_url(raw)
    except Exception:  # noqa: BLE001 - the original message could contain the URL
        raise SmokeGuardError("DATABASE_URL is not a valid database URL.") from None
    if url.get_backend_name() != "postgresql":
        raise SmokeGuardError("DATABASE_URL must be a PostgreSQL URL.")
    if url.database != SMOKE_DB:
        raise SmokeGuardError(f"Refusing: the database name must be exactly {SMOKE_DB}.")
    if (url.host or "") not in LOCAL_HOSTS:
        raise SmokeGuardError("Refusing: the database host must be this computer.")
    return url


def check_commerce_base_url(raw: str | None) -> None:
    """COMMERCE_BASE_URL must be set in the terminal and point at this computer, port 8003."""
    if not raw:
        raise SmokeGuardError(
            f"COMMERCE_BASE_URL is not set in this terminal (expected http://localhost:{SMOKE_COMMERCE_PORT})."
        )
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        raise SmokeGuardError("COMMERCE_BASE_URL is not a valid URL.") from None
    if (parts.hostname or "") not in LOCAL_HOSTS or port != SMOKE_COMMERCE_PORT:
        raise SmokeGuardError(
            f"Refusing: COMMERCE_BASE_URL must be on this computer, port {SMOKE_COMMERCE_PORT}."
        )


def check_clock(use_real_clock: str | None) -> None:
    """The seed dates are relative to the fixed clock, so USE_REAL_CLOCK=1 would change results."""
    if (use_real_clock or "").strip() == "1":
        raise SmokeGuardError("Refusing: USE_REAL_CLOCK=1. Unset it (the seed uses the fixed clock).")


def marker_ok(awb: str | None) -> bool:
    """True if a shipment's tracking text is the smoke marker."""
    return awb == MARKER_AWB


def guard_environment(env: Mapping[str, str]) -> URL:
    """Run every guard on the terminal's environment. Returns the smoke database URL."""
    check_clock(env.get("USE_REAL_CLOCK"))
    check_commerce_base_url(env.get("COMMERCE_BASE_URL"))
    return parse_smoke_database_url(env.get("DATABASE_URL"))


# ---------- database checks ----------


def check_database(engine: Engine) -> list[str]:
    """Read-only. Problems that make the database unusable for a smoke run (empty list = ready)."""
    problems: list[str] = []
    with engine.connect() as conn:
        if conn.scalar(text("SELECT count(*) FROM agent.action_requests")):
            problems.append("agent.action_requests is not empty: run reset first")
        awb = conn.scalar(
            text("SELECT awb FROM commerce.shipments WHERE order_id = :o"), {"o": MARKER_ORDER}
        )
        if not marker_ok(awb):
            problems.append("the smoke marker is missing: run reset first")
    return problems


# ---------- reset ----------


def _step(name: str, action: Callable[[], None]) -> bool:
    """Run one step. On failure print the step name and the exception TYPE only."""
    print(f"- {name} ...", flush=True)
    try:
        action()
    except Exception as error:  # noqa: BLE001 - the text could hold a URL or a password
        print(f"  FAILED at '{name}': {type(error).__name__}")
        return False
    return True


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a child process with the same environment (so it uses the same DATABASE_URL)."""
    return subprocess.run(  # noqa: S603 - fixed commands, no user input
        command, cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True, check=False
    )


def reset(env: Mapping[str, str]) -> int:
    """Drop and rebuild the smoke database, run Alembic, seed Commerce, set the marker."""
    try:
        url = guard_environment(env)
    except SmokeGuardError as error:
        print(f"REFUSED: {error}")
        return 1
    print(f"Resetting database {SMOKE_DB} (this computer only).")

    def recreate() -> None:
        admin: Engine = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
        try:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{SMOKE_DB}" WITH (FORCE)'))
                conn.execute(text(f'CREATE DATABASE "{SMOKE_DB}"'))
        finally:
            admin.dispose()

    def schemas() -> None:
        engine = create_engine(url)
        try:
            with engine.begin() as conn:
                conn.execute(text("CREATE SCHEMA commerce"))
                conn.execute(text("CREATE SCHEMA agent"))
        finally:
            engine.dispose()

    def migrate() -> None:
        done = _run([sys.executable, "-m", "alembic", "upgrade", "head"])
        if done.returncode != 0:
            raise RuntimeError(f"alembic exit code {done.returncode}")

    def seed() -> None:
        done = _run([sys.executable, "-m", "services.commerce.app.seed"])
        if done.returncode != 0:
            raise RuntimeError(f"seed exit code {done.returncode}")
        print("  " + done.stdout.strip().replace("\n", "\n  "))  # table row counts only

    def marker() -> None:
        engine = create_engine(url)
        try:
            with engine.begin() as conn:
                changed = conn.execute(
                    text("UPDATE commerce.shipments SET awb = :awb WHERE order_id = :o"),
                    {"awb": MARKER_AWB, "o": MARKER_ORDER},
                ).rowcount
            if changed != 1:
                raise RuntimeError("marker shipment not found")
        finally:
            engine.dispose()

    steps: list[tuple[str, Callable[[], None]]] = [
        ("drop and create the database", recreate),
        ("create the commerce and agent schemas", schemas),
        ("alembic upgrade head", migrate),
        ("seed Commerce", seed),
        ("set the smoke marker", marker),
    ]
    for name, action in steps:
        if not _step(name, action):
            return 1
    print("Reset done. Now start Commerce on port 8003 (see the M5-8 commands), then run 'check'.")
    return 0


def check(env: Mapping[str, str]) -> int:
    """Read-only readiness check of the smoke database."""
    try:
        url = guard_environment(env)
    except SmokeGuardError as error:
        print(f"REFUSED: {error}")
        return 1
    engine = create_engine(url)
    try:
        problems = check_database(engine)
    except Exception as error:  # noqa: BLE001 - type only
        print(f"CHECK FAILED: {type(error).__name__} (is the database up and reset?)")
        return 1
    finally:
        engine.dispose()
    for problem in problems:
        print(f"NOT READY: {problem}")
    if problems:
        return 1
    print(f"Ready: {SMOKE_DB} is reset and empty, the marker is set.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: reset | check."""
    parser = argparse.ArgumentParser(description="Reset or check the smoke test database.")
    parser.add_argument("command", choices=("reset", "check"))
    args = parser.parse_args(argv)
    return reset(os.environ) if args.command == "reset" else check(os.environ)


if __name__ == "__main__":
    sys.exit(main())

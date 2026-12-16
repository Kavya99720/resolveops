"""Docker start-up step: migrate the database and seed Commerce, safe to run twice.

    python -m scripts.docker_init

1. Make sure the commerce and agent schemas exist (harmless if they already do).
2. alembic upgrade head (harmless if the database is already up to date).
3. Seed the fictional DemoMart data ONLY if Commerce has no customers yet.
   The seed script deletes and reloads every Commerce row, so it must never run on a database
   that already has data (that would wipe orders you changed while testing).

The database URL comes from DATABASE_URL in the environment. It is never printed. On failure
only the step name and the exception type are printed (the text could hold a password).
This is separate from scripts/smoke_env.py and does not use or change its safety checks.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import create_engine, func, select, text

ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a child process with the same environment (so it uses the same DATABASE_URL)."""
    return subprocess.run(  # noqa: S603 - fixed commands, no user input
        command, cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True, check=False
    )


def ensure_schemas() -> None:
    """Create the commerce and agent schemas if they are missing."""
    engine = create_engine(os.environ["DATABASE_URL"])
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS commerce"))
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS agent"))
    finally:
        engine.dispose()


def migrate() -> None:
    """alembic upgrade head."""
    done = _run([sys.executable, "-m", "alembic", "upgrade", "head"])
    if done.returncode != 0:
        raise RuntimeError(f"alembic exit code {done.returncode}")


def has_customers() -> bool:
    """True if Commerce already has at least one customer (so it has been seeded)."""
    from services.commerce.app.models import Customer  # imported late: needs DATABASE_URL

    engine = create_engine(os.environ["DATABASE_URL"])
    try:
        with engine.connect() as conn:
            return bool(conn.scalar(select(func.count()).select_from(Customer)))
    finally:
        engine.dispose()


def seed_if_empty() -> None:
    """Seed Commerce only when it is empty."""
    if has_customers():
        print("  Commerce already has data: seed skipped.")
        return
    done = _run([sys.executable, "-m", "services.commerce.app.seed"])
    if done.returncode != 0:
        raise RuntimeError(f"seed exit code {done.returncode}")
    print("  " + done.stdout.strip().replace("\n", "\n  "))  # table row counts only


def _step(name: str, action: Callable[[], None]) -> bool:
    """Run one step. On failure print the step name and the exception TYPE only."""
    print(f"- {name} ...", flush=True)
    try:
        action()
    except Exception as error:  # noqa: BLE001 - the text could hold a URL or a password
        print(f"  FAILED at '{name}': {type(error).__name__}")
        return False
    return True


def main() -> int:
    """Run the three steps. Exit code 0 only if all of them worked."""
    if not os.getenv("DATABASE_URL"):
        print("DATABASE_URL is not set.")
        return 1
    steps: list[tuple[str, Callable[[], None]]] = [
        ("create schemas if missing", ensure_schemas),
        ("alembic upgrade head", migrate),
        ("seed Commerce if empty", seed_if_empty),
    ]
    for name, action in steps:
        if not _step(name, action):
            return 1
    print("Database ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

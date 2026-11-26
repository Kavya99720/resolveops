"""Fixtures for the Commerce integration tests (real Postgres, no running server).

The tests use FastAPI's TestClient against the real database, so they need:
DATABASE_URL and COMMERCE_API_KEY in the environment (.env), the migrations applied
and the seed loaded. If anything is missing the tests are SKIPPED, not failed.
Nothing here prints a URL or a key.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from dotenv import load_dotenv

load_dotenv()

SEED_ORDER = "DM-10001"  # read-only use: the tests never change this order


def _skip_reason() -> str | None:
    """Return why the integration tests cannot run, or None if they can."""
    if not os.getenv("DATABASE_URL") or not os.getenv("COMMERCE_API_KEY"):
        return "DATABASE_URL or COMMERCE_API_KEY is not set"
    # Imported here (not at the top) because db.py needs DATABASE_URL at import time.
    from sqlalchemy import inspect, select

    from services.commerce.app.db import SessionLocal, engine
    from services.commerce.app.models import Order

    try:
        columns = {c["name"] for c in inspect(engine).get_columns("reshipments", schema="commerce")}
        if "idempotency_key" not in columns:
            return "run 'alembic upgrade head' first (idempotency_key column is missing)"
        with SessionLocal() as db:
            if db.scalar(select(Order.id).where(Order.id == SEED_ORDER)) is None:
                return "the seed data is not loaded (run python -m services.commerce.app.seed)"
    except Exception:  # noqa: BLE001  (unreachable DB or missing table: skip, never fail)
        return "the database is not reachable or the migrations are not applied"
    return None


@pytest.fixture(scope="session")
def database_ready() -> None:
    """Skip the test unless the database, migrations and seed are all in place."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)


@pytest.fixture
def client(database_ready):
    """A TestClient that sends the API key on every request."""
    from fastapi.testclient import TestClient

    from services.commerce.app.main import app

    return TestClient(app, headers={"X-API-Key": os.environ["COMMERCE_API_KEY"]})


@pytest.fixture
def anonymous_client(database_ready):
    """A TestClient that sends NO API key."""
    from fastapi.testclient import TestClient

    from services.commerce.app.main import app

    return TestClient(app)


@pytest.fixture
def key(database_ready) -> Iterator[str]:
    """A unique idempotency key. Rows created with it (or f"{key}-b") are deleted after."""
    from sqlalchemy import delete

    from services.commerce.app.db import SessionLocal
    from services.commerce.app.models import CourierTicket, Reshipment

    value = f"itest-{uuid.uuid4().hex}"
    yield value
    with SessionLocal.begin() as db:
        for model in (Reshipment, CourierTicket):
            db.execute(delete(model).where(model.idempotency_key.in_([value, f"{value}-b"])))

"""Base class and session factory for the agent schema.

Unlike the Commerce db.py, nothing here touches DATABASE_URL at import time, so
models can be imported (and tested with SQLite) without a running database.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy import MetaData, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# Same naming rules as the commerce schema, so Alembic output stays predictable.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

AGENT_SCHEMA = "agent"


class Base(DeclarativeBase):
    """Base class for the agent tables. Every table lives in schema "agent"."""

    metadata = MetaData(schema=AGENT_SCHEMA, naming_convention=NAMING_CONVENTION)


def make_engine() -> Engine:
    """Create an engine from DATABASE_URL. Never prints the URL (it holds the password)."""
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example).")
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Return a session factory for the given engine (or a new one from the environment)."""
    return sessionmaker(engine or make_engine(), expire_on_commit=False)

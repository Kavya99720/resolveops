"""Database setup: engine, session factory and the declarative Base."""

import os

from dotenv import load_dotenv
from sqlalchemy import MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()

_url = os.getenv("DATABASE_URL")
if not _url:
    # Never print the URL itself: it contains the password.
    raise RuntimeError("DATABASE_URL is not set (see .env.example).")

engine = create_engine(_url, pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)

# Stable constraint names keep Alembic migrations predictable.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for all models. Every table lives in schema "commerce"."""

    metadata = MetaData(schema="commerce", naming_convention=NAMING_CONVENTION)

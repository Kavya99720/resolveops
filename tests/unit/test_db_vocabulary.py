"""The database vocabulary: code, models and the real migrations must agree.

Why this exists: AuditActor members are named AGENT, OPS, ... but their values are "agent", "ops".
SQLAlchemy stored the NAMES, the model's own CHECK listed the names, so SQLite accepted them; the
migration's CHECK lists the values, so Postgres refused every audit row. These tests read the
migration files as text (no database) and the code as syntax trees, so that cannot return silently.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from sqlalchemy import Enum, create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from services.agent.db import repository as repo
from services.agent.db.base import Base
from services.agent.db.models import (
    ALLOWED_AUDIT_ACTORS,
    ActionRequestRecord,
    ApprovalRecord,
    AuditActor,
    AuditLogRecord,
)

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "services" / "agent"
MIGRATIONS = ROOT / "migrations" / "versions"
MAX_EVENT = 60  # audit_log.event String(60)
MAX_ENTITY = 80  # audit_log.entity String(80)
_ENUM_IN_MIGRATION = re.compile(r"sa\.Enum\(((?:'[A-Za-z_]+',\s*)+)name='(\w+)'")
_EVENT_LIKE = re.compile(r"[A-Z][A-Z_]{2,}")


def migration_enums() -> dict[str, set[str]]:
    """Enum type name -> the values the real migrations allow."""
    found: dict[str, set[str]] = {}
    for path in sorted(MIGRATIONS.glob("*.py")):
        for values, name in _ENUM_IN_MIGRATION.findall(path.read_text(encoding="utf-8")):
            found[name] = set(re.findall(r"'([A-Za-z_]+)'", values))
    return found


def code_files() -> list[Path]:
    return sorted(p for p in CODE.rglob("*.py") if "__pycache__" not in p.parts)


def parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


# ---------- models == migrations ----------


COLUMNS = [
    ActionRequestRecord.__table__.c.action_type,
    ActionRequestRecord.__table__.c.gateway_decision,
    ActionRequestRecord.__table__.c.status,
    ApprovalRecord.__table__.c.status,
    AuditLogRecord.__table__.c.actor,
]


@pytest.mark.parametrize("column", COLUMNS, ids=lambda c: c.type.name)
def test_every_enum_column_stores_exactly_what_the_migration_allows(column) -> None:
    assert isinstance(column.type, Enum)
    allowed = migration_enums()[column.type.name]
    assert set(column.type.enums) == allowed  # what the model writes == the migration's CHECK
    assert max(len(v) for v in allowed) <= column.type.length  # fits the VARCHAR


def test_the_shared_actor_set_is_the_migrations_set() -> None:
    assert ALLOWED_AUDIT_ACTORS == migration_enums()["audit_actor"]
    assert ALLOWED_AUDIT_ACTORS == {"agent", "gateway", "executor", "ops", "system"}


def test_the_models_check_constraint_text_uses_the_values() -> None:
    """The CHECK the model creates (SQLite tests) lists the same strings Postgres will check."""
    engine = create_engine("sqlite://", poolclass=StaticPool).execution_options(
        schema_translate_map={"agent": None}
    )
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        repo.append_audit(
            session, actor=AuditActor.OPS, event="E", entity="x:1", now=_now()
        )
        stored = session.execute(select(AuditLogRecord.actor)).scalar_one()
        raw = session.connection().exec_driver_sql("SELECT actor FROM audit_log").scalar_one()
    assert stored is AuditActor.OPS and raw == "ops"  # the stored text is the value, not "OPS"


def _now():
    from datetime import UTC, datetime

    return datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


# ---------- every actor the code uses is allowed ----------


def collect_actors() -> set[str]:
    """Actor values used in services/agent: AuditActor.X attributes and actor="..." literals."""
    actors: set[str] = set()
    for path in code_files():
        for node in ast.walk(parse(path)):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "AuditActor"
            ):
                assert hasattr(AuditActor, node.attr), f"{path.name}: AuditActor.{node.attr} does not exist"
                actors.add(AuditActor[node.attr].value)
            if isinstance(node, ast.keyword) and node.arg == "actor":
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    actors.add(node.value.value)
    return actors


def test_every_actor_the_code_uses_is_allowed() -> None:
    used = collect_actors()
    assert {"agent", "gateway", "executor", "ops", "system"} <= used  # the scan really finds them
    assert used <= ALLOWED_AUDIT_ACTORS, sorted(used - ALLOWED_AUDIT_ACTORS)


def test_append_audit_refuses_an_actor_outside_the_list() -> None:
    engine = create_engine("sqlite://", poolclass=StaticPool).execution_options(
        schema_translate_map={"agent": None}
    )
    Base.metadata.create_all(engine)
    with Session(engine) as session, pytest.raises(ValueError):
        repo.append_audit(session, actor="Executor", event="E", entity="x:1", now=_now())


# ---------- audit event and entity text fits the columns ----------


def _static_length(node: ast.AST) -> int | None:
    """Length of a literal or f-string (each {value} counted as 12 characters), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return len(node.value)
    if isinstance(node, ast.JoinedStr):
        return sum(
            len(part.value) if isinstance(part, ast.Constant) else 12 for part in node.values
        )
    return None


def test_event_names_and_entities_fit_their_columns() -> None:
    checked = 0
    for name in ("service.py", "executor.py"):
        path = CODE / "actions" / name
        tree = parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _EVENT_LIKE.fullmatch(node.value) and node.value.startswith(
                    ("PROPOSAL", "EVIDENCE", "ACTION", "APPROVAL", "EXECUTION", "GATEWAY")
                ):
                    assert len(node.value) <= MAX_EVENT, node.value
                    checked += 1
            if isinstance(node, ast.Call):
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                entity: ast.AST | None = None
                if called == "_audit" and len(node.args) > 3:
                    entity = node.args[3]
                if called == "append_audit":
                    entity = next((k.value for k in node.keywords if k.arg == "entity"), None)
                length = None if entity is None else _static_length(entity)
                if length is not None:
                    assert length <= MAX_ENTITY
                    checked += 1
    assert checked > 10  # the scan really looked at events and entities

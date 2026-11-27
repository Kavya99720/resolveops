"""The agent tables on REAL Postgres: every value the code can write must pass the real CHECKs.

Needs DATABASE_URL and the migrations applied (the agent schema). If either is missing the tests
are SKIPPED, not failed. Everything runs inside one transaction that is ROLLED BACK at the end, so
no row stays (the audit_log trigger blocks DELETE, so rollback is the only clean-up).
Nothing here prints a URL.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.agent.db import repository as repo
from services.agent.db.models import (
    ALLOWED_AUDIT_ACTORS,
    ActionRequestRecord,
    ActionStatus,
    ApprovalRecord,
    ApprovalStatus,
    AuditActor,
)
from services.agent.gateway.models import ActionType, Decision

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


@pytest.fixture
def db() -> Iterator[Session]:
    """A session inside a transaction that is rolled back at the end (or the test is skipped)."""
    from services.agent.db.base import make_engine

    try:
        engine = make_engine()
        has_tables = inspect(engine).has_table("audit_log", schema="agent")
        connection = engine.connect()
    except Exception:  # noqa: BLE001 - no DATABASE_URL, unreachable database: skip, never fail
        pytest.skip("the database is not reachable (or DATABASE_URL is not set)")
    if not has_tables:
        connection.close()
        pytest.skip("the agent schema is missing: run 'alembic upgrade head' first")
    transaction = connection.begin()
    session = Session(bind=connection)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def make_request(status: ActionStatus, action_type: ActionType, decision: Decision) -> ActionRequestRecord:
    return ActionRequestRecord(
        customer_id=1,
        action_type=action_type,
        order_id="DM-10001",
        amount_paise=100 if action_type == ActionType.REQUEST_RESHIPMENT else None,
        gateway_decision=decision,
        reason_codes=[],
        status=status,
        idempotency_key=f"itest-{uuid.uuid4().hex}",
        created_at=NOW,
        updated_at=NOW,
    )


def test_every_allowed_actor_is_accepted_and_stored_as_its_value(db: Session) -> None:
    entity = f"itest:{uuid.uuid4().hex}"
    for actor in AuditActor:
        repo.append_audit(db, actor=actor, event="ITEST", entity=entity, now=NOW)
    stored = db.execute(
        text("SELECT actor FROM agent.audit_log WHERE entity = :e"), {"e": entity}
    ).scalars()
    assert set(stored) == ALLOWED_AUDIT_ACTORS


def test_an_actor_outside_the_list_is_refused_by_the_repository_and_by_the_database(
    db: Session,
) -> None:
    with pytest.raises(ValueError):
        repo.append_audit(db, actor="hacker", event="ITEST", entity="itest:bad", now=NOW)
    insert = text(
        "INSERT INTO agent.audit_log (actor, event, entity, payload, ts) "
        "VALUES (:actor, 'ITEST', 'itest:bad', '{}', :ts)"
    )
    with pytest.raises(IntegrityError):  # the CHECK audit_actor; a savepoint keeps the rest usable
        with db.begin_nested():
            db.execute(insert, {"actor": "AGENT", "ts": NOW})  # the old (wrong) stored name
    with pytest.raises(IntegrityError):
        with db.begin_nested():
            db.execute(insert, {"actor": "hacker", "ts": NOW})


def test_every_action_type_decision_and_status_is_accepted(db: Session) -> None:
    for action_type in ActionType:
        db.add(make_request(ActionStatus.DENIED, action_type, Decision.DENY))
    for decision in Decision:
        db.add(make_request(ActionStatus.DENIED, ActionType.REQUEST_REFUND, decision))
    for status in ActionStatus:
        db.add(make_request(status, ActionType.REQUEST_REFUND, Decision.EXECUTE))
    db.flush()  # one INSERT per row; any CHECK violation raises here


def test_every_approval_status_is_accepted(db: Session) -> None:
    for status in ApprovalStatus:
        request = make_request(ActionStatus.PENDING_APPROVAL, ActionType.REQUEST_REFUND, Decision.NEEDS_APPROVAL)
        db.add(request)
        db.flush()
        pending = status == ApprovalStatus.PENDING
        db.add(
            ApprovalRecord(
                action_request_id=request.id,
                status=status,
                requested_at=NOW,
                decided_at=None if pending else NOW,
                decided_by=None if pending else "itest-ops",
            )
        )
    db.flush()


def test_text_values_the_code_writes_fit_their_columns(db: Session) -> None:
    repo.append_audit(
        db,
        actor=AuditActor.SYSTEM,
        event="APPROVAL_REPEAT_IGNORED",  # the longest event the code writes is well under 60
        entity="action_request:" + "9" * 12,
        now=NOW,
        session_id=str(uuid.uuid4()),
        turn_id=str(uuid.uuid4()),
    )
    db.flush()

"""Tables of the agent schema: action_requests, approvals, audit_log.

Money is integer paise. Timestamps are timezone-aware and set by code (the agent
clock), never by the database, so tests and the demo date stay predictable.
Only these three tables exist in M5; conversations and messages come in M6.
"""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from services.agent.db.base import Base
from services.agent.gateway.models import ActionType, Decision

# JSONB on Postgres, plain JSON elsewhere (the unit tests use SQLite).
JsonType = JSON().with_variant(JSONB(), "postgresql")


class ActionStatus(enum.StrEnum):
    """Life of an action request (SPEC section 7)."""

    PROPOSED = "PROPOSED"  # in the SPEC list; the code no longer creates it
    DENIED = "DENIED"  # Gateway said DENY
    PENDING_APPROVAL = "PENDING_APPROVAL"  # Gateway said NEEDS_APPROVAL
    APPROVED = "APPROVED"  # a human approved, not run yet
    REJECTED = "REJECTED"  # a human refused
    EXECUTING = "EXECUTING"  # the Commerce call is in flight (money may be moving)
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


class ApprovalStatus(enum.StrEnum):
    """State of one approval request."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class AuditActor(enum.StrEnum):
    """Who caused an audit event."""

    AGENT = "agent"
    GATEWAY = "gateway"
    EXECUTOR = "executor"
    OPS = "ops"
    SYSTEM = "system"


# The one list of allowed actors. The unit tests check it against the migration's CHECK and against
# every actor the code uses, so code, model and database cannot drift apart silently.
ALLOWED_AUDIT_ACTORS: frozenset[str] = frozenset(actor.value for actor in AuditActor)


# A request in one of these states "holds" its idempotency key: asking again must
# not create a second action. DENIED, REJECTED and FAILED release the key, so a
# customer may ask again after a denial, a refusal or a failed attempt.
ACTIVE_STATUSES: tuple[ActionStatus, ...] = (
    ActionStatus.PENDING_APPROVAL,
    ActionStatus.APPROVED,
    ActionStatus.EXECUTING,
    ActionStatus.EXECUTED,
)

# Actions that move goods or money. They count towards the customer's 30-day total.
MONEY_ACTION_TYPES: tuple[ActionType, ...] = (
    ActionType.REQUEST_REFUND,
    ActionType.RETRY_FAILED_REFUND,
    ActionType.REQUEST_RESHIPMENT,
)


def _sql_list(values: tuple[enum.StrEnum, ...]) -> str:
    """Render enum values as a SQL list, for example 'A','B' (values are our own constants)."""
    return ",".join(f"'{value.value}'" for value in values)


_ACTIVE_WHERE = text(f"status IN ({_sql_list(ACTIVE_STATUSES)})")


def _enum(cls: type[enum.StrEnum], name: str) -> Enum:
    """Build a string column type with a CHECK constraint (no native enum).

    values_callable makes the database store each member's VALUE ("agent"), not its NAME
    ("AGENT", SQLAlchemy's default). The migrations' CHECK lists the values, so without this the
    model's own CHECK (built from names) agreed with SQLite but Postgres rejected the insert.
    """
    return Enum(
        cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda members: [member.value for member in members],
    )


class ActionRequestRecord(Base):
    """One proposed action, the Gateway's decision, and what happened next."""

    __tablename__ = "action_requests"
    __table_args__ = (
        CheckConstraint("amount_paise IS NULL OR amount_paise > 0", name="amount_positive"),
        # A reshipment is goods worth money: it must carry its value (paise), because
        # it counts towards the 30-day auto limit just like a refund. The one exception is a
        # DENIED row for a proposal that code refused before any amount existed (M5-5).
        CheckConstraint(
            "action_type <> 'REQUEST_RESHIPMENT' OR amount_paise IS NOT NULL OR status = 'DENIED'",
            name="reshipment_needs_amount",
        ),
        # UNIQUE only while the request is active (see ACTIVE_STATUSES).
        Index(
            "uq_action_requests_active_idempotency_key",
            "idempotency_key",
            unique=True,
            postgresql_where=_ACTIVE_WHERE,
            sqlite_where=_ACTIVE_WHERE,
        ),
        Index("ix_action_requests_customer_id_created_at", "customer_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer)  # the session customer, set by the server
    conversation_id: Mapped[str | None] = mapped_column(String(64))
    turn_id: Mapped[str | None] = mapped_column(String(64))
    action_type: Mapped[ActionType] = mapped_column(_enum(ActionType, "action_type"))
    order_id: Mapped[str | None] = mapped_column(String(20))  # only ESCALATE_TO_HUMAN may omit it
    amount_paise: Mapped[int | None] = mapped_column(BigInteger)
    reason: Mapped[str | None] = mapped_column(String(40))
    refund_id: Mapped[str | None] = mapped_column(String(40))  # retries only
    gateway_decision: Mapped[Decision] = mapped_column(_enum(Decision, "gateway_decision"))
    reason_codes: Mapped[list[str]] = mapped_column(JsonType)
    status: Mapped[ActionStatus] = mapped_column(_enum(ActionStatus, "action_status"))
    idempotency_key: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Added in M5-5 (all optional, so older rows stay valid).
    session_id: Mapped[str | None] = mapped_column(String(64))
    policy_config_hash: Mapped[str | None] = mapped_column(String(64))
    # The facts the Gateway saw: ids, amounts, statuses and times only (no names or contacts).
    evidence: Mapped[dict | None] = mapped_column(JsonType)
    # How the amount was worked out, and the items of a reshipment (code-made, never from the model).
    details: Mapped[dict | None] = mapped_column(JsonType)
    # What Commerce answered (ids, status, amount). execution_error is a short code, not text.
    commerce_result: Mapped[dict | None] = mapped_column(JsonType)
    execution_error: Mapped[str | None] = mapped_column(String(200))


class ApprovalRecord(Base):
    """A human decision on a request the Gateway sent for review (one per request)."""

    __tablename__ = "approvals"
    __table_args__ = (
        # Pending means nobody has decided; anything else must say who and when.
        CheckConstraint(
            "(status = 'PENDING' AND decided_at IS NULL AND decided_by IS NULL) OR "
            "(status <> 'PENDING' AND decided_at IS NOT NULL AND decided_by IS NOT NULL)",
            name="decision_consistent",
        ),
        Index("ix_approvals_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action_request_id: Mapped[int] = mapped_column(
        ForeignKey("agent.action_requests.id"), unique=True
    )
    status: Mapped[ApprovalStatus] = mapped_column(_enum(ApprovalStatus, "approval_status"))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[str | None] = mapped_column(String(60))  # the X-Ops-User label
    note: Mapped[str | None] = mapped_column(Text)
    # Written by code (see actions/proposals.py): codes, ids, amounts and dates only.
    case_summary: Mapped[str | None] = mapped_column(Text)


class AuditLogRecord(Base):
    """Append-only history. On Postgres a trigger blocks UPDATE, DELETE and TRUNCATE."""

    __tablename__ = "audit_log"
    __table_args__ = (
        Index("ix_audit_log_entity", "entity"),
        Index("ix_audit_log_session_id", "session_id"),
        Index("ix_audit_log_action_request_id", "action_request_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    actor: Mapped[AuditActor] = mapped_column(_enum(AuditActor, "audit_actor"))
    event: Mapped[str] = mapped_column(String(60))
    entity: Mapped[str] = mapped_column(String(80))  # for example "action_request:12"
    # PAYLOAD RULE: reason codes, ids, amounts (paise) and statuses only. Never put
    # message text or personal data (names, phones, emails, addresses) in payload.
    payload: Mapped[dict] = mapped_column(JsonType)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Optional links, so one chat session or one action can be traced end to end.
    action_request_id: Mapped[int | None] = mapped_column(
        ForeignKey("agent.action_requests.id", ondelete="RESTRICT")
    )
    session_id: Mapped[str | None] = mapped_column(String(64))
    turn_id: Mapped[str | None] = mapped_column(String(64))
    customer_id: Mapped[int | None] = mapped_column(Integer)  # no FK on purpose

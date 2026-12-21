"""Tables of the agent schema: action_requests, approvals, audit_log (M5) and the M7-1
measurement tables llm_calls, tool_calls, turns.

Money is integer paise. Timestamps are timezone-aware and set by code (the agent
clock), never by the database, so tests and the demo date stay predictable. The one
exception is created_at on the M7-1 tables: the database's insert time, kept apart from
started_at (the agent clock).
"""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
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


class OperatorRole(enum.StrEnum):
    """What an operator may do. viewer: read the queue and cases. approver: also approve and deny."""

    VIEWER = "viewer"
    APPROVER = "approver"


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
    decided_by: Mapped[str | None] = mapped_column(String(60))  # the operator's username (set by the server from the sign-in)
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


# ---------- Operator accounts (per-person ops login) ----------


class OperatorRecord(Base):
    """One person who may sign in to the ops console. The password is only stored as a scrypt hash."""

    __tablename__ = "operators"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(60), unique=True)  # stored lower-case
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[OperatorRole] = mapped_column(_enum(OperatorRole, "operator_role"))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    failed_attempts: Mapped[int] = mapped_column(Integer, default=0)  # wrong passwords since the last good login
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OperatorSessionRecord(Base):
    """A sign-in. Only the SHA-256 of the token is stored, so a database leak gives no usable token."""

    __tablename__ = "operator_sessions"
    __table_args__ = (Index("ix_operator_sessions_operator_id", "operator_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    operator_id: Mapped[int] = mapped_column(ForeignKey("agent.operators.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ---------- M7-1 LLM Ops measurements ----------
# These tables are measurements, not history: no append-only trigger and no foreign keys.
# Each column matches a key of the row mappers in services/agent/ops/rows.py (a unit test checks
# the names). Columns that can hold None there are nullable here. Ids and names are String(100)
# because the mappers accept up to 100 characters; fixed codes are at most 64.


class LlmCallRow(Base):
    """One LLM provider attempt (see rows.llm_call_row)."""

    __tablename__ = "llm_calls"
    __table_args__ = (
        Index("ix_llm_calls_session_id", "session_id"),
        Index("ix_llm_calls_turn_id", "turn_id"),
        Index("ix_llm_calls_started_at", "started_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    turn_id: Mapped[str | None] = mapped_column(String(100))
    session_id: Mapped[str | None] = mapped_column(String(100))
    node: Mapped[str | None] = mapped_column(String(64))
    provider: Mapped[str | None] = mapped_column(String(100))
    model: Mapped[str | None] = mapped_column(String(100))
    route_index: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32))
    internal_reason: Mapped[str | None] = mapped_column(String(64))
    http_status: Mapped[int | None] = mapped_column(Integer)
    provider_code: Mapped[str | None] = mapped_column(String(64))
    fallback_reason: Mapped[str | None] = mapped_column(String(32))
    attempts: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ToolCallRow(Base):
    """One tool call (see rows.tool_call_row). args holds allow-listed ids and codes only."""

    __tablename__ = "tool_calls"
    __table_args__ = (
        Index("ix_tool_calls_session_id", "session_id"),
        Index("ix_tool_calls_turn_id", "turn_id"),
        Index("ix_tool_calls_started_at", "started_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    turn_id: Mapped[str | None] = mapped_column(String(100))
    session_id: Mapped[str | None] = mapped_column(String(100))
    tool_name: Mapped[str] = mapped_column(String(64))
    args: Mapped[dict] = mapped_column(JsonType)
    status: Mapped[str] = mapped_column(String(32))
    internal_reason: Mapped[str | None] = mapped_column(String(64))
    latency_ms: Mapped[int] = mapped_column(Integer)
    http_call_count: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class TurnRow(Base):
    """One customer turn in numbers (see rows.turn_row). No message text."""

    __tablename__ = "turns"
    __table_args__ = (
        Index("ix_turns_session_id", "session_id"),
        Index("ix_turns_turn_id", "turn_id"),
        Index("ix_turns_started_at", "started_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    turn_id: Mapped[str | None] = mapped_column(String(100))
    session_id: Mapped[str | None] = mapped_column(String(100))
    ended_reason: Mapped[str | None] = mapped_column(String(64))
    llm_calls: Mapped[int] = mapped_column(Integer)
    tool_steps: Mapped[int] = mapped_column(Integer)
    tool_calls: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    promise_replaced: Mapped[bool] = mapped_column(Boolean)
    decision_made: Mapped[bool] = mapped_column(Boolean)
    provider_attempts: Mapped[int] = mapped_column(Integer)
    fallbacks: Mapped[int] = mapped_column(Integer)
    final_provider: Mapped[str | None] = mapped_column(String(100))
    final_model: Mapped[str | None] = mapped_column(String(100))
    gateway_decision: Mapped[str | None] = mapped_column(String(32))

"""Small database functions for action requests, approvals and the audit log.

No business decisions live here: the Gateway decides, the ActionService (M5-5)
calls these functions. Every function takes the Session and "now" from the
caller, and none of them commits; the caller owns the transaction.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from services.agent.db.models import (
    ACTIVE_STATUSES,
    MONEY_ACTION_TYPES,
    ActionRequestRecord,
    ActionStatus,
    ApprovalRecord,
    ApprovalStatus,
    AuditActor,
    AuditLogRecord,
)
from services.agent.gateway.models import (
    ActionRequest,
    ActiveRemedy,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
    RequestReason,
)

# What the first status is, for each Gateway decision.
_INITIAL_STATUS: dict[Decision, ActionStatus] = {
    # EXECUTING, not PROPOSED: the row takes the idempotency key before any money moves.
    Decision.EXECUTE: ActionStatus.EXECUTING,
    Decision.DENY: ActionStatus.DENIED,
    Decision.NEEDS_APPROVAL: ActionStatus.PENDING_APPROVAL,
}

# Allowed status changes. Anything not listed (including every move out of
# DENIED, REJECTED, EXECUTED and FAILED) is refused.
_TRANSITIONS: dict[ActionStatus, frozenset[ActionStatus]] = {
    ActionStatus.PENDING_APPROVAL: frozenset({ActionStatus.APPROVED, ActionStatus.REJECTED}),
    ActionStatus.APPROVED: frozenset({ActionStatus.EXECUTING}),
    ActionStatus.EXECUTING: frozenset({ActionStatus.EXECUTED, ActionStatus.FAILED}),
}

# A claim "counts" once a person or the system acted on it. A hard DENY does not
# count; a REJECTED one does (the customer did make the claim).
_CLAIM_STATUSES: tuple[ActionStatus, ...] = (
    ActionStatus.PENDING_APPROVAL,
    ActionStatus.APPROVED,
    ActionStatus.REJECTED,
    ActionStatus.EXECUTING,
    ActionStatus.EXECUTED,
)
_CLAIM_ACTION_TYPES: tuple[ActionType, ...] = (
    ActionType.REQUEST_REFUND,
    ActionType.REQUEST_RESHIPMENT,
)


class InvalidTransitionError(ValueError):
    """Raised when an action request is moved to a status it may not move to."""


# ---------- action requests ----------


def create_action_request(
    session: Session,
    *,
    customer_id: int,
    request: ActionRequest,
    decision: GatewayDecision,
    now: datetime,
    conversation_id: str | None = None,
    turn_id: str | None = None,
    session_id: str | None = None,
    policy_config_hash: str | None = None,
    evidence: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> ActionRequestRecord:
    """Store a proposal with the Gateway's decision. The first status follows the decision.

    EXECUTE -> EXECUTING, DENY -> DENIED, NEEDS_APPROVAL -> PENDING_APPROVAL.
    A reshipment must carry amount_paise (the goods value), because it counts
    towards the 30-day auto limit; otherwise a customer could avoid the limit by
    asking for reshipments. Raises ValueError for a missing or non-positive
    amount, or when the decision belongs to a different request. A repeat of an
    active request raises IntegrityError from the partial unique index; check
    find_active_by_key first.
    """
    if request.action_type == ActionType.REQUEST_RESHIPMENT and request.amount_paise is None:
        raise ValueError("REQUEST_RESHIPMENT needs amount_paise (the goods value in paise).")
    if request.amount_paise is not None and request.amount_paise <= 0:
        raise ValueError("amount_paise must be a positive whole number of paise.")
    if decision.idempotency_key != request.idempotency_key():
        raise ValueError("The Gateway decision does not belong to this request.")
    record = ActionRequestRecord(
        customer_id=customer_id,
        conversation_id=conversation_id,
        turn_id=turn_id,
        action_type=ActionType(request.action_type),
        order_id=request.order_id,
        amount_paise=request.amount_paise,
        reason=request.reason,
        refund_id=None if request.refund_id is None else str(request.refund_id),
        gateway_decision=decision.decision,
        reason_codes=[code.value for code in decision.reason_codes],
        status=_INITIAL_STATUS[decision.decision],
        idempotency_key=decision.idempotency_key,
        created_at=now,
        updated_at=now,
        session_id=session_id,
        policy_config_hash=policy_config_hash,
        evidence=evidence,
        details=details,
    )
    session.add(record)
    session.flush()  # fills in record.id and raises early if the unique index is hit
    return record


def create_refused_request(
    session: Session,
    *,
    customer_id: int,
    action_type: ActionType,
    order_id: str | None,
    reason: str | None,
    refund_id: int | None,
    reason_codes: tuple[ReasonCode, ...],
    now: datetime,
    turn_id: str | None = None,
    session_id: str | None = None,
    policy_config_hash: str | None = None,
    evidence: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> ActionRequestRecord:
    """Store a DENIED row for a proposal that code refused before the Gateway (no request exists).

    The amount is NULL. The key is built like any other, so the row looks the same to
    reports; a DENIED row never holds the key, so asking again is always possible.
    """
    key_source = ActionRequest(
        action_type=action_type, order_id=order_id, reason=reason, refund_id=refund_id
    )
    record = ActionRequestRecord(
        customer_id=customer_id,
        turn_id=turn_id,
        action_type=ActionType(action_type),
        order_id=order_id,
        amount_paise=None,
        reason=reason,
        refund_id=None if refund_id is None else str(refund_id),
        gateway_decision=Decision.DENY,
        reason_codes=[code.value for code in reason_codes],
        status=ActionStatus.DENIED,
        idempotency_key=key_source.idempotency_key(),
        created_at=now,
        updated_at=now,
        session_id=session_id,
        policy_config_hash=policy_config_hash,
        evidence=evidence,
        details=details,
    )
    session.add(record)
    session.flush()
    return record


def set_execution_result(
    session: Session,
    record: ActionRequestRecord,
    *,
    commerce_result: dict[str, Any] | None,
    execution_error: str | None,
    now: datetime,
) -> ActionRequestRecord:
    """Store what Commerce answered, or a short error code. Does not change the status."""
    record.commerce_result = commerce_result
    record.execution_error = execution_error
    record.updated_at = now
    session.flush()
    return record


def list_stuck_executing(
    session: Session, older_than: datetime, limit: int = 100
) -> list[ActionRequestRecord]:
    """Requests that have been EXECUTING since before `older_than`, oldest first.

    These are crashes or unknown results. Replaying one is safe: call
    Executor.execute(db, id) again (keyed writes reuse the same key).
    """
    stmt = (
        select(ActionRequestRecord)
        .where(
            ActionRequestRecord.status == ActionStatus.EXECUTING,
            ActionRequestRecord.updated_at < older_than,
        )
        .order_by(ActionRequestRecord.updated_at, ActionRequestRecord.id)
        .limit(limit)
    )
    return list(session.scalars(stmt))


def set_status(
    session: Session, record: ActionRequestRecord, new_status: ActionStatus, now: datetime
) -> ActionRequestRecord:
    """Move a request to a new status if the move is allowed (see _TRANSITIONS)."""
    if new_status not in _TRANSITIONS.get(record.status, frozenset()):
        raise InvalidTransitionError(f"Cannot move from {record.status} to {new_status}.")
    record.status = new_status
    record.updated_at = now
    session.flush()
    return record


def get_action_request(session: Session, action_request_id: int) -> ActionRequestRecord | None:
    """Return one request by id, or None."""
    return session.get(ActionRequestRecord, action_request_id)


def find_active_by_key(session: Session, idempotency_key: str) -> ActionRequestRecord | None:
    """Return the active request that holds this key (a repeat gets the original), or None."""
    stmt = select(ActionRequestRecord).where(
        ActionRequestRecord.idempotency_key == idempotency_key,
        ActionRequestRecord.status.in_(ACTIVE_STATUSES),
    )
    return session.scalars(stmt).first()


def list_for_customer(
    session: Session, customer_id: int, limit: int = 20
) -> list[ActionRequestRecord]:
    """Return the customer's most recent requests, newest first."""
    stmt = (
        select(ActionRequestRecord)
        .where(ActionRequestRecord.customer_id == customer_id)
        .order_by(ActionRequestRecord.created_at.desc(), ActionRequestRecord.id.desc())
        .limit(limit)
    )
    return list(session.scalars(stmt))


# ---------- numbers the Gateway needs (Evidence fields) ----------


def active_keys_for_order(
    session: Session, order_id: str, exclude_action_id: int | None = None
) -> frozenset[str]:
    """Idempotency keys of active requests on this order (Evidence.existing_idempotency_keys).

    exclude_action_id leaves one request out, so a request that is being re-checked
    (for example when a human approves it) does not collide with its own key.
    """
    stmt = select(ActionRequestRecord.idempotency_key).where(
        ActionRequestRecord.order_id == order_id,
        ActionRequestRecord.status.in_(ACTIVE_STATUSES),
    )
    stmt = _without(stmt, exclude_action_id)
    return frozenset(session.scalars(stmt))


def _without(stmt, exclude_action_id: int | None):
    """Add 'and id is not the excluded request' to a query, when there is one to exclude."""
    if exclude_action_id is None:
        return stmt
    return stmt.where(ActionRequestRecord.id != exclude_action_id)


def active_remedies_for_order(
    session: Session, order_id: str, exclude_action_id: int | None = None
) -> tuple[ActiveRemedy, ...]:
    """Active refunds and reshipments on this order (Evidence.active_remedies).

    Active means PENDING_APPROVAL, APPROVED, EXECUTING or EXECUTED. Retries, tickets and
    escalations are not remedies. exclude_action_id leaves one request out, so a request
    being re-checked does not block itself.
    """
    stmt = (
        select(ActionRequestRecord.action_type, ActionRequestRecord.reason)
        .where(
            ActionRequestRecord.order_id == order_id,
            ActionRequestRecord.action_type.in_(_CLAIM_ACTION_TYPES),
            ActionRequestRecord.status.in_(ACTIVE_STATUSES),
        )
        .order_by(ActionRequestRecord.id)
    )
    stmt = _without(stmt, exclude_action_id)
    return tuple(ActiveRemedy(str(a), r) for a, r in session.execute(stmt))


def auto_executed_total_30d(
    session: Session,
    customer_id: int,
    now: datetime,
    window_days: int = 30,
    exclude_action_id: int | None = None,
) -> int:
    """Paise the agent auto-executed for this customer in the window.

    Counts refunds, refund retries AND reshipments (by goods value) that the Gateway
    let through by itself and that are EXECUTING (in flight) or EXECUTED. Requests a
    human approved are not counted: they already had a review. exclude_action_id
    leaves one request out of the total.
    """
    stmt = select(func.coalesce(func.sum(ActionRequestRecord.amount_paise), 0)).where(
        ActionRequestRecord.customer_id == customer_id,
        ActionRequestRecord.gateway_decision == Decision.EXECUTE,
        ActionRequestRecord.status.in_((ActionStatus.EXECUTING, ActionStatus.EXECUTED)),
        ActionRequestRecord.action_type.in_(MONEY_ACTION_TYPES),
        ActionRequestRecord.created_at >= now - timedelta(days=window_days),
        ActionRequestRecord.created_at <= now,
    )
    return int(session.scalar(_without(stmt, exclude_action_id)) or 0)


def prior_not_received_claims(
    session: Session,
    customer_id: int,
    now: datetime,
    window_days: int = 90,
    exclude_action_id: int | None = None,
) -> int:
    """Count earlier NOT_RECEIVED claims by this customer in the window.

    Claims that a human REJECTED are counted too. Requests the Gateway denied
    outright, and failed ones, are not. exclude_action_id leaves one request out,
    so a request being re-checked does not count as its own prior claim.
    """
    stmt = select(func.count(ActionRequestRecord.id)).where(
        ActionRequestRecord.customer_id == customer_id,
        ActionRequestRecord.reason == RequestReason.NOT_RECEIVED,
        ActionRequestRecord.action_type.in_(_CLAIM_ACTION_TYPES),
        ActionRequestRecord.status.in_(_CLAIM_STATUSES),
        ActionRequestRecord.created_at >= now - timedelta(days=window_days),
        ActionRequestRecord.created_at <= now,
    )
    return int(session.scalar(_without(stmt, exclude_action_id)) or 0)


# ---------- approvals ----------


def create_approval(
    session: Session,
    record: ActionRequestRecord,
    now: datetime,
    case_summary: str | None = None,
) -> ApprovalRecord:
    """Open a PENDING approval for a request that is waiting for a human.

    case_summary is the code-built text the reviewer reads (no personal data).
    """
    if record.status != ActionStatus.PENDING_APPROVAL:
        raise InvalidTransitionError("Only a PENDING_APPROVAL request can have an approval.")
    approval = ApprovalRecord(
        action_request_id=record.id,
        status=ApprovalStatus.PENDING,
        requested_at=now,
        case_summary=case_summary,
    )
    session.add(approval)
    session.flush()
    return approval


def get_approval(session: Session, approval_id: int) -> ApprovalRecord | None:
    """Return one approval by id (no lock, for reading), or None."""
    return session.get(ApprovalRecord, approval_id)


def list_approvals(
    session: Session, status: ApprovalStatus | None = None, limit: int = 50
) -> list[tuple[ApprovalRecord, ActionRequestRecord]]:
    """Approvals with their action requests, newest first. status=None means every status."""
    stmt = select(ApprovalRecord, ActionRequestRecord).join(
        ActionRequestRecord, ActionRequestRecord.id == ApprovalRecord.action_request_id
    )
    if status is not None:
        stmt = stmt.where(ApprovalRecord.status == status)
    stmt = stmt.order_by(ApprovalRecord.requested_at.desc(), ApprovalRecord.id.desc()).limit(limit)
    return [(approval, record) for approval, record in session.execute(stmt)]


def get_approval_for_update(session: Session, approval_id: int) -> ApprovalRecord | None:
    """Return one approval and lock its row until the transaction ends (SELECT ... FOR UPDATE).

    The lock stops two people deciding the same approval at once. SQLite ignores it.
    """
    stmt = select(ApprovalRecord).where(ApprovalRecord.id == approval_id).with_for_update()
    return session.scalars(stmt).first()


def decide_approval(
    session: Session,
    approval: ApprovalRecord,
    *,
    status: ApprovalStatus,
    decided_by: str,
    note: str | None,
    now: datetime,
) -> ApprovalRecord:
    """Record the human decision. Only a PENDING approval can be decided (once).

    Raises InvalidTransitionError for a decided approval, or a status that is not
    APPROVED or REJECTED. Does not commit.
    """
    if approval.status != ApprovalStatus.PENDING:
        raise InvalidTransitionError("This approval has already been decided.")
    if status not in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED):
        raise InvalidTransitionError("An approval can only become APPROVED or REJECTED.")
    approval.status = status
    approval.decided_by = decided_by
    approval.decided_at = now
    approval.note = note
    session.flush()
    return approval


# ---------- audit log ----------


def append_audit(
    session: Session,
    *,
    actor: AuditActor | str,
    event: str,
    entity: str,
    payload: dict[str, Any] | None = None,
    now: datetime,
    action_request_id: int | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
    customer_id: int | None = None,
) -> AuditLogRecord:
    """Add one row to the append-only audit log.

    PAYLOAD RULE: reason codes, ids, amounts (paise) and statuses only. No message
    text and no personal data ever goes into payload.
    Raises ValueError for an actor that is not an AuditActor value.
    """
    row = AuditLogRecord(
        actor=AuditActor(actor),
        event=event,
        entity=entity,
        payload=payload or {},
        ts=now,
        action_request_id=action_request_id,
        session_id=session_id,
        turn_id=turn_id,
        customer_id=customer_id,
    )
    session.add(row)
    session.flush()
    return row


def list_audit_for_action(
    session: Session, record: ActionRequestRecord, limit: int = 200
) -> list[AuditLogRecord]:
    """The audit history of one action request, oldest first.

    Rows linked to the action, plus the same turn's earlier rows that were written before the
    action row existed (for example PROPOSAL_RECEIVED has no action id yet).
    """
    match = AuditLogRecord.action_request_id == record.id
    if record.session_id and record.turn_id:
        match = or_(
            match,
            and_(
                AuditLogRecord.action_request_id.is_(None),
                AuditLogRecord.session_id == record.session_id,
                AuditLogRecord.turn_id == record.turn_id,
            ),
        )
    stmt = select(AuditLogRecord).where(match).order_by(AuditLogRecord.ts, AuditLogRecord.id)
    return list(session.scalars(stmt.limit(limit)))


def list_audit_by_session(
    session: Session, session_id: str, limit: int = 100
) -> list[AuditLogRecord]:
    """Return the last `limit` audit rows of one session, oldest first (newest last)."""
    newest = (
        select(AuditLogRecord)
        .where(AuditLogRecord.session_id == session_id)
        .order_by(AuditLogRecord.ts.desc(), AuditLogRecord.id.desc())
        .limit(limit)
    )
    return list(reversed(list(session.scalars(newest))))

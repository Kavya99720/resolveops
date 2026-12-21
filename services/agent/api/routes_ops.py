"""Ops endpoints: list and read approvals, approve, deny, and the audit log.

Every route needs a signed-in operator (see deps.py); approve and deny need the approver role. The API never writes to
Commerce or the database itself: approve and deny call ActionService.approve / reject, which decide,
store and (after the decision is committed) execute. The routes only read, and translate results
into fixed status codes and messages. No exception text is ever returned.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session as DbSession

from services.agent.actions.outcome import ActionOutcome, OutcomeKind
from services.agent.actions.service import BLOCKED_PREFIX
from services.agent.api.deps import ApproverDep, OpsDb, OpsService, require_ops
from services.agent.api.schemas import (
    ApprovalDetailOut,
    ApprovalSummaryOut,
    AuditEntryOut,
    DecisionIn,
    DecisionOut,
)
from services.agent.db import repository
from services.agent.db.models import (
    ActionRequestRecord,
    ApprovalRecord,
    ApprovalStatus,
    AuditLogRecord,
)
from services.agent.tools.formatting import format_rupees

router = APIRouter(prefix="/api/ops", tags=["ops"], dependencies=[Depends(require_ops)])

BLOCKED_MESSAGE = "Blocked by the system rules. The request was not carried out."
UNREACHABLE_MESSAGE = (
    "The order system is not reachable. The approval is still pending. Try again."
)

StatusFilter = Literal["pending", "approved", "rejected", "all"]


def _summary(approval: ApprovalRecord, record: ActionRequestRecord) -> dict[str, object]:
    """The fields shared by the list and the detail views."""
    return {
        "approval_id": approval.id,
        "status": str(approval.status),
        "requested_at": approval.requested_at,
        "decided_at": approval.decided_at,
        "decided_by": approval.decided_by,
        "action_request_id": record.id,
        "customer_id": record.customer_id,
        "action_type": str(record.action_type),
        "order_id": record.order_id,
        "amount_paise": record.amount_paise,
        "amount": None if record.amount_paise is None else format_rupees(record.amount_paise),
        "reason": record.reason,
        "reason_codes": [str(code) for code in (record.reason_codes or [])],
        "action_status": str(record.status),
    }


def _audit_out(row: AuditLogRecord) -> AuditEntryOut:
    return AuditEntryOut(
        id=row.id,
        ts=row.ts,
        actor=str(row.actor),
        event=row.event,
        entity=row.entity,
        action_request_id=row.action_request_id,
        session_id=row.session_id,
        turn_id=row.turn_id,
        customer_id=row.customer_id,
        payload=row.payload,
    )


@router.get("/approvals", response_model=list[ApprovalSummaryOut])
def list_approvals(
    db: OpsDb,
    status: StatusFilter = "pending",
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[ApprovalSummaryOut]:
    """Approvals, newest first. Default: only the pending ones."""
    wanted = None if status == "all" else ApprovalStatus(status.upper())
    return [
        ApprovalSummaryOut(**_summary(approval, record))
        for approval, record in repository.list_approvals(db, wanted, limit)
    ]


@router.get("/approvals/{approval_id}", response_model=ApprovalDetailOut)
def get_approval(approval_id: int, db: OpsDb) -> ApprovalDetailOut:
    """One approval with its case summary, the stored evidence and the audit history."""
    approval, record = _load(db, approval_id)
    audit = [_audit_out(row) for row in repository.list_audit_for_action(db, record)]
    return ApprovalDetailOut(
        **_summary(approval, record),
        case_summary=approval.case_summary,
        note=approval.note,
        evidence=record.evidence,
        audit=audit,
    )


@router.post("/approvals/{approval_id}/approve", response_model=DecisionOut)
def approve(
    approval_id: int,
    user: ApproverDep,
    db: OpsDb,
    service: OpsService,
    body: DecisionIn | None = None,
) -> DecisionOut:
    """Approve through ActionService: fresh checks, then execution. A hard rule blocks it."""
    note = body.note if body else None
    return _decide(db, approval_id, lambda: service.approve(db, approval_id, user.username, note))


@router.post("/approvals/{approval_id}/deny", response_model=DecisionOut)
def deny(
    approval_id: int,
    user: ApproverDep,
    db: OpsDb,
    service: OpsService,
    body: DecisionIn | None = None,
) -> DecisionOut:
    """Deny through ActionService.reject. No Commerce call."""
    note = body.note if body else None
    return _decide(db, approval_id, lambda: service.reject(db, approval_id, user.username, note))


@router.get("/audit", response_model=list[AuditEntryOut])
def list_audit(
    db: OpsDb,
    session_id: Annotated[str, Query(min_length=1, max_length=64)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[AuditEntryOut]:
    """The audit rows of one chat session, oldest first."""
    return [_audit_out(row) for row in repository.list_audit_by_session(db, session_id, limit)]


# ---------- helpers ----------


def _load(db: DbSession, approval_id: int) -> tuple[ApprovalRecord, ActionRequestRecord]:
    """The approval and its action, or a 404 with a fixed message."""
    approval = repository.get_approval(db, approval_id)
    record = (
        None
        if approval is None
        else repository.get_action_request(db, approval.action_request_id)
    )
    if approval is None or record is None:
        raise HTTPException(status_code=404, detail="Approval not found")
    return approval, record


def _decide(db: DbSession, approval_id: int, call: Callable[[], ActionOutcome]) -> DecisionOut:
    """Run approve/reject, then describe what happened. Fixed messages only."""
    approval, record = _load(db, approval_id)
    already_decided = approval.status != ApprovalStatus.PENDING
    try:
        outcome: ActionOutcome = call()
    except LookupError:
        raise HTTPException(status_code=404, detail="Approval not found") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid decision input") from None
    if outcome.kind == OutcomeKind.UNAVAILABLE:  # nothing changed; the approval is still pending
        raise HTTPException(status_code=503, detail=UNREACHABLE_MESSAGE)
    approval, record = _load(db, approval_id)
    blocked = approval.status == ApprovalStatus.REJECTED and (approval.note or "").startswith(
        BLOCKED_PREFIX
    )
    return DecisionOut(
        approval_id=approval.id,
        approval_status=str(approval.status),
        action_status=str(record.status),
        already_decided=already_decided,
        blocked=blocked,
        outcome_kind=outcome.kind.value,
        reason_codes=[code.value for code in outcome.reason_codes],
        message=BLOCKED_MESSAGE if blocked else outcome.message,
    )

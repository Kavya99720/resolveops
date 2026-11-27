"""Runs an action that the Gateway (or, in M5-5b, a human) has cleared. The ONLY place that writes to Commerce.

Rules this file enforces:
- It acts only on a row whose status is EXECUTING. Any other status just returns the stored outcome.
- Before any write it re-checks, on FRESH Commerce data, that the order belongs to the action's
  customer, and (for a retry) that the refund is one of that order's refunds. If not: FAILED, no write.
- Keyed writes (refund, reshipment, ticket) always use the action's own idempotency key, so a replay
  returns the original Commerce record instead of doing it twice.
- retry_refund has no key. It is sent once, the refund is re-read first (skip if no longer FAILED),
  and after an unknown result the refund is re-read again before anything else happens.
- Texts sent to Commerce come from code-owned templates (reason code only). No model text.

Transactions: the Commerce call happens with no database transaction open for the write itself
(the EXECUTING row was committed before this runs). The final status, result and audit row are
written together and committed once at the end of execute().

CRASH RECOVERY: a row that stays EXECUTING (crash, or an unknown result) can be replayed by calling
execute(db, action_id) again. See repository.list_stuck_executing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from services.agent.actions.outcome import ActionOutcome, outcome_for_record
from services.agent.db import repository
from services.agent.db.models import ActionRequestRecord, ActionStatus, AuditActor
from services.agent.gateway.models import ActionType, RefundStatus
from services.agent.tools.api_models import ApiRefund
from services.agent.tools.commerce_client import (
    CommerceAuthError,
    CommerceClient,
    CommerceConflict,
    CommerceError,
    CommerceRejected,
    CommerceUnavailable,
    OrderNotFound,
)

# Short error codes stored in execution_error.
ERR_OWNERSHIP = "OWNERSHIP_RECHECK_FAILED"
ERR_BAD_DETAILS = "MISSING_ITEMS"
ERR_REJECTED = "COMMERCE_REJECTED"
ERR_CONFLICT = "COMMERCE_CONFLICT"
ERR_AUTH = "COMMERCE_AUTH"
ERR_NOT_FOUND = "COMMERCE_NOT_FOUND"
ERR_RETRY_NOT_APPLIED = "RETRY_NOT_APPLIED"
ERR_UNKNOWN = "RESULT_UNKNOWN"

# Step kinds (what happened), used to pick the final status and audit event.
_OK = "OK"
_SKIPPED = "SKIPPED"
_FAILED = "FAILED"
_UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class _Step:
    """The result of the Commerce part of an execution."""

    kind: str
    commerce_result: dict[str, Any] | None = None
    error: str | None = None
    stage: str | None = None  # for UNKNOWN: where it happened


def ticket_text(reason: str | None) -> str:
    """The courier-ticket text. A code-owned template: only the reason code goes in."""
    return f"Customer reports a delivery problem. Reason code: {reason or 'NOT_SPECIFIED'}."


def _refund_result(refund: ApiRefund, **extra: Any) -> dict[str, Any]:
    """What we keep of a Commerce refund: ids, status, amount."""
    return {
        "refund_id": refund.id,
        "status": refund.status,
        "amount_paise": refund.amount_paise,
        **extra,
    }


class Executor:
    """Executes EXECUTING action requests against Commerce."""

    def __init__(self, commerce: CommerceClient, clock: Callable[[], datetime]) -> None:
        """Create an executor. `clock` returns the current time and must be timezone-aware."""
        self._commerce = commerce
        self._clock = clock

    def execute(self, db: Session, action_id: int) -> ActionOutcome:
        """Run one action. Commits at the end (status, result and audit row together).

        Raises LookupError for an unknown id. For a row that is not EXECUTING nothing is
        done and the stored outcome is returned, so calling this twice never acts twice.
        """
        record = repository.get_action_request(db, action_id)
        if record is None:
            raise LookupError("unknown action request")
        if record.status != ActionStatus.EXECUTING:
            return outcome_for_record(record)
        step = self._run(record)
        return self._finish(db, record, step)

    # ---------- the Commerce part ----------

    def _run(self, record: ActionRequestRecord) -> _Step:
        """Re-check ownership, then do the one write for this action type."""
        action = ActionType(record.action_type)
        if action == ActionType.ESCALATE_TO_HUMAN:
            return _Step(_OK, {"escalation": "ACCEPTED"})  # no Commerce write exists for it
        try:
            refunds = self._recheck_ownership(record, action)
        except _OwnershipFailed:
            return _Step(_FAILED, error=ERR_OWNERSHIP)
        except OrderNotFound:
            return _Step(_FAILED, error=ERR_OWNERSHIP)
        except CommerceAuthError:
            return _Step(_FAILED, error=ERR_AUTH)
        except CommerceError:
            return _Step(_UNKNOWN, error=ERR_UNKNOWN, stage="RECHECK")  # no write was made

        try:
            if action == ActionType.RETRY_FAILED_REFUND:
                return self._retry(record, refunds)
            return self._keyed_write(record, action)
        except CommerceConflict:
            return _Step(_FAILED, error=ERR_CONFLICT)
        except CommerceRejected:
            return _Step(_FAILED, error=ERR_REJECTED)
        except CommerceAuthError:
            return _Step(_FAILED, error=ERR_AUTH)
        except OrderNotFound:
            return _Step(_FAILED, error=ERR_NOT_FOUND)
        except CommerceUnavailable:
            return _Step(_UNKNOWN, error=ERR_UNKNOWN, stage="WRITE")

    def _recheck_ownership(
        self, record: ActionRequestRecord, action: ActionType
    ) -> list[ApiRefund]:
        """Fresh reads. Raises _OwnershipFailed unless the order is this customer's.

        Returns the order's refunds for a retry (the refund id must be one of them).
        """
        order = self._commerce.get_order(record.order_id or "")
        if order.customer_id != record.customer_id or order.id != record.order_id:
            raise _OwnershipFailed
        if action != ActionType.RETRY_FAILED_REFUND:
            return []
        refunds = self._commerce.list_refunds(order.id)
        if _find_refund(refunds, record.refund_id) is None:
            raise _OwnershipFailed
        return refunds

    def _keyed_write(self, record: ActionRequestRecord, action: ActionType) -> _Step:
        """Refund, reshipment or courier ticket, always with the action's own key."""
        key, order_id = record.idempotency_key, record.order_id or ""
        if action == ActionType.REQUEST_REFUND:
            refund = self._commerce.create_refund(
                key, order_id, record.amount_paise or 0, record.reason or ""
            )
            return _Step(_OK, _refund_result(refund))
        if action == ActionType.REQUEST_RESHIPMENT:
            items = _items_from(record)
            if not items:
                return _Step(_FAILED, error=ERR_BAD_DETAILS)
            shipment = self._commerce.create_reshipment(key, order_id, items)
            return _Step(
                _OK,
                {
                    "reshipment_id": shipment.id,
                    "status": shipment.status,
                    "items": [[i.sku, i.qty] for i in shipment.items],
                },
            )
        ticket = self._commerce.create_courier_ticket(key, order_id, ticket_text(record.reason))
        return _Step(_OK, {"ticket_id": ticket.id, "status": ticket.status})

    def _retry(self, record: ActionRequestRecord, refunds: list[ApiRefund]) -> _Step:
        """Retry a failed refund once. It has no key, so the refund is re-read to learn the truth."""
        current = _find_refund(refunds, record.refund_id)
        if current is None:  # _recheck_ownership already refused this; kept for safety
            return _Step(_FAILED, error=ERR_OWNERSHIP)
        if current.status != RefundStatus.FAILED:
            return _Step(_SKIPPED, _refund_result(current, skipped="NOT_FAILED"))
        try:
            refund = self._commerce.retry_refund(current.id)
        except CommerceUnavailable:
            return self._after_unknown_retry(record, current.id)
        return _Step(_OK, _refund_result(refund))

    def _after_unknown_retry(self, record: ActionRequestRecord, refund_id: int) -> _Step:
        """The retry's result is unknown: read the refund again and go by what it says now."""
        try:
            refunds = self._commerce.list_refunds(record.order_id or "")
        except CommerceError:
            return _Step(_UNKNOWN, error=ERR_UNKNOWN, stage="RETRY_REREAD")
        current = _find_refund(refunds, refund_id)
        if current is None:
            return _Step(_FAILED, error=ERR_OWNERSHIP)
        if current.status == RefundStatus.FAILED:
            return _Step(_FAILED, error=ERR_RETRY_NOT_APPLIED)
        return _Step(_OK, _refund_result(current, recovered=True))

    # ---------- the database part ----------

    def _finish(self, db: Session, record: ActionRequestRecord, step: _Step) -> ActionOutcome:
        """Write the final status, the result and the audit row together, then commit."""
        now = self._clock()
        payload: dict[str, Any] = {"action_type": str(record.action_type)}
        if step.kind in (_OK, _SKIPPED):
            repository.set_execution_result(
                db, record, commerce_result=step.commerce_result, execution_error=None, now=now
            )
            repository.set_status(db, record, ActionStatus.EXECUTED, now)
            event = "EXECUTION_SUCCEEDED" if step.kind == _OK else "EXECUTION_SKIPPED"
            payload.update(_safe_result(step.commerce_result))
        elif step.kind == _FAILED:
            repository.set_execution_result(
                db, record, commerce_result=None, execution_error=step.error, now=now
            )
            repository.set_status(db, record, ActionStatus.FAILED, now)
            event = "EXECUTION_FAILED"
            payload["error"] = step.error
        else:  # UNKNOWN: stays EXECUTING so the same key can be replayed
            repository.set_execution_result(
                db, record, commerce_result=None, execution_error=step.error, now=now
            )
            event = "EXECUTION_UNKNOWN"
            payload.update({"error": step.error, "stage": step.stage})
        repository.append_audit(
            db,
            actor=AuditActor.EXECUTOR,
            event=event,
            entity=f"action_request:{record.id}",
            payload=payload,
            now=now,
            action_request_id=record.id,
            session_id=record.session_id,
            turn_id=record.turn_id,
            customer_id=record.customer_id,
        )
        db.commit()
        return outcome_for_record(record)


class _OwnershipFailed(Exception):
    """Internal: the order is not the action's customer's, or the refund is not the order's."""


def _find_refund(refunds: list[ApiRefund], refund_id: str | None) -> ApiRefund | None:
    """The refund with this id (stored as text), or None."""
    return next((r for r in refunds if str(r.id) == str(refund_id)), None)


def _items_from(record: ActionRequestRecord) -> list[tuple[str, int]]:
    """Reshipment items saved with the request (set by code from fresh evidence)."""
    raw = (record.details or {}).get("items") or []
    return [(str(sku), int(qty)) for sku, qty in raw]


def _safe_result(result: dict[str, Any] | None) -> dict[str, Any]:
    """Audit payload from a Commerce result: ids, status and amount only."""
    keys = ("refund_id", "reshipment_id", "ticket_id", "status", "amount_paise", "skipped")
    return {key: value for key, value in (result or {}).items() if key in keys}

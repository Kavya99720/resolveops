"""Refund write endpoints: create (idempotent) and retry a FAILED refund.

No Gateway policy rules here; those live in the agent service. These checks are
defence in depth only.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from psycopg.errors import UniqueViolation
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.commerce.app.clock import now
from services.commerce.app.deps import DbSession, require_api_key
from services.commerce.app.models import (
    Order,
    Payment,
    PaymentStatus,
    Refund,
    RefundStatus,
)
from services.commerce.app.schemas import RefundCreate, RefundOut

router = APIRouter(dependencies=[Depends(require_api_key)])

KEY_CONSTRAINT = "uq_refunds_idempotency_key"
MAX_KEY_LENGTH = 128
# FAILED refunds never moved money, so they do not count toward the cap.
COUNTED = (RefundStatus.INITIATED, RefundStatus.PROCESSED)


def clean_key(key: str | None) -> str:
    """Return the trimmed Idempotency-Key, or raise 400."""
    key = (key or "").strip()
    if not key or len(key) > MAX_KEY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail="Idempotency-Key header is required (1-128 characters)",
        )
    return key


def find_by_key(db: Session, key: str) -> Refund | None:
    """Look up an existing refund by its idempotency key."""
    return db.scalar(select(Refund).where(Refund.idempotency_key == key))


def replay(existing: Refund, body: RefundCreate, response: Response) -> Refund:
    """Return the original refund (200), unless the key was used for another request."""
    same = (
        existing.order_id == body.order_id
        and existing.amount_paise == body.amount_paise
        and existing.reason_code == body.reason_code
    )
    if not same:
        raise HTTPException(
            status_code=409,
            detail="Idempotency-Key was already used with a different request",
        )
    response.status_code = 200
    return existing


def is_key_clash(exc: IntegrityError) -> bool:
    """True only for a unique violation on the idempotency key."""
    orig = exc.orig
    return (
        isinstance(orig, UniqueViolation)
        and orig.diag.constraint_name == KEY_CONSTRAINT
    )


def check_payment(db: Session, order_id: str, payment_id: int) -> None:
    """The payment must belong to the order and be CAPTURED."""
    payment = db.get(Payment, payment_id)
    if payment is None or payment.order_id != order_id:
        raise HTTPException(status_code=404, detail="Payment not found for this order")
    if payment.status != PaymentStatus.CAPTURED:
        raise HTTPException(status_code=409, detail="Payment is not CAPTURED")


def check_cap(db: Session, order_id: str, new_amount: int) -> None:
    """Total refunds must not exceed the total captured on the order."""
    captured = int(
        db.scalar(
            select(func.coalesce(func.sum(Payment.amount_paise), 0)).where(
                Payment.order_id == order_id,
                Payment.status == PaymentStatus.CAPTURED,
            )
        )
    )
    refunded = int(
        db.scalar(
            select(func.coalesce(func.sum(Refund.amount_paise), 0)).where(
                Refund.order_id == order_id,
                Refund.status.in_(COUNTED),
            )
        )
    )
    if refunded + new_amount > captured:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Refund would exceed the captured amount: {captured} paise captured, "
                f"{refunded} already refunded, {new_amount} requested"
            ),
        )


@router.post("/refunds", response_model=RefundOut, status_code=201)
def create_refund(
    body: RefundCreate,
    response: Response,
    db: DbSession,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> Refund:
    """Create a refund (201), or return the existing one for a repeated key (200)."""
    key = clean_key(idempotency_key)

    existing = find_by_key(db, key)
    if existing is not None:
        return replay(existing, body, response)

    # Lock the order row so refunds on the same order take turns.
    if db.get(Order, body.order_id, with_for_update=True) is None:
        raise HTTPException(status_code=404, detail="Order not found")

    # An identical request may have finished while we waited for the lock.
    existing = find_by_key(db, key)
    if existing is not None:
        return replay(existing, body, response)

    if body.payment_id is not None:
        check_payment(db, body.order_id, body.payment_id)
    check_cap(db, body.order_id, body.amount_paise)

    refund = Refund(
        order_id=body.order_id,
        payment_id=body.payment_id,
        amount_paise=body.amount_paise,
        status=RefundStatus.INITIATED,
        initiated_at=now(),
        reason_code=body.reason_code,
        created_by="agent",
        idempotency_key=key,
    )
    db.add(refund)
    try:
        db.commit()
    except IntegrityError as exc:
        # Safety net: another request with this key won the race to insert.
        db.rollback()
        if not is_key_clash(exc):
            raise
        existing = find_by_key(db, key)
        if existing is None:
            raise
        return replay(existing, body, response)
    return refund


@router.post("/refunds/{refund_id}/retry", response_model=RefundOut)
def retry_refund(refund_id: int, db: DbSession) -> Refund:
    """Retry a FAILED refund to the same payment. No body: no new destination."""
    # Lock the refund so two simultaneous retries cannot both succeed.
    refund = db.get(Refund, refund_id, with_for_update=True)
    if refund is None:
        raise HTTPException(status_code=404, detail="Refund not found")
    if refund.status != RefundStatus.FAILED:
        raise HTTPException(status_code=409, detail="Only FAILED refunds can be retried")

    # Lock the order too, then re-check the cap (the refund is FAILED, so it is
    # not counted yet).
    db.get(Order, refund.order_id, with_for_update=True)
    check_cap(db, refund.order_id, refund.amount_paise)

    refund.status = RefundStatus.INITIATED
    refund.initiated_at = now()
    refund.processed_at = None
    refund.rrn = None
    db.commit()
    return refund

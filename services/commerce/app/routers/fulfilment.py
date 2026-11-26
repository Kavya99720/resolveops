"""Reshipment and courier-ticket write endpoints. Both need the API key.

Both are idempotent, like POST /refunds: an Idempotency-Key header is required.
The same key with the same body returns the original row (200); the same key
with a different body is a 409. The Commerce API is NOT customer-scoped: the
agent enforces ownership before it calls these endpoints.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.commerce.app.clock import now
from services.commerce.app.deps import DbSession, require_api_key
from services.commerce.app.idempotency import clean_key, is_key_clash, key_conflict
from services.commerce.app.models import CourierTicket, Order, OrderItem, Reshipment
from services.commerce.app.routers.orders import get_order_or_404
from services.commerce.app.schemas import (
    CourierTicketCreate,
    CourierTicketOut,
    ReshipmentCreate,
    ReshipmentOut,
)

router = APIRouter(dependencies=[Depends(require_api_key)])

RESHIPMENT_KEY_CONSTRAINT = "uq_reshipments_idempotency_key"
TICKET_KEY_CONSTRAINT = "uq_courier_tickets_idempotency_key"


def merged_items(items: list) -> dict[str, int]:
    """Total qty per sku, so item order and split lines do not matter when comparing."""
    totals: dict[str, int] = {}
    for item in items:
        sku, qty = (item["sku"], item["qty"]) if isinstance(item, dict) else (item.sku, item.qty)
        totals[sku] = totals.get(sku, 0) + qty
    return totals


def check_items(db: Session, body: ReshipmentCreate) -> None:
    """Every sku must be on the order, and qty must not exceed what was ordered."""
    rows = db.execute(
        select(OrderItem.sku, func.sum(OrderItem.qty))
        .where(OrderItem.order_id == body.order_id)
        .group_by(OrderItem.sku)
    ).all()
    ordered = {sku: int(qty) for sku, qty in rows}

    for sku, qty in merged_items(body.items).items():
        if sku not in ordered:
            raise HTTPException(
                status_code=400, detail=f"Item {sku} is not in order {body.order_id}"
            )
        if qty > ordered[sku]:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot reship {qty} of {sku}: only {ordered[sku]} ordered",
            )


def reshipment_by_key(db: Session, key: str) -> Reshipment | None:
    """Look up an existing reshipment by its idempotency key."""
    return db.scalar(select(Reshipment).where(Reshipment.idempotency_key == key))


def replay_reshipment(
    existing: Reshipment, body: ReshipmentCreate, response: Response
) -> Reshipment:
    """Return the original reshipment (200), unless the key was used for another request."""
    same = existing.order_id == body.order_id and merged_items(existing.items) == merged_items(
        body.items
    )
    if not same:
        raise key_conflict()
    response.status_code = 200
    return existing


def ticket_by_key(db: Session, key: str) -> CourierTicket | None:
    """Look up an existing courier ticket by its idempotency key."""
    return db.scalar(select(CourierTicket).where(CourierTicket.idempotency_key == key))


def replay_ticket(
    existing: CourierTicket, body: CourierTicketCreate, response: Response
) -> CourierTicket:
    """Return the original ticket (200), unless the key was used for another request."""
    if existing.order_id != body.order_id or existing.reason != body.reason:
        raise key_conflict()
    response.status_code = 200
    return existing


@router.post("/reshipments", response_model=ReshipmentOut, status_code=201)
def create_reshipment(
    body: ReshipmentCreate,
    response: Response,
    db: DbSession,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> Reshipment:
    """Open a reshipment (201), or return the existing one for a repeated key (200)."""
    key = clean_key(idempotency_key)

    existing = reshipment_by_key(db, key)
    if existing is not None:
        return replay_reshipment(existing, body, response)

    # Lock the order row so two requests with the same key take turns.
    if db.get(Order, body.order_id, with_for_update=True) is None:
        raise HTTPException(status_code=404, detail="Order not found")

    # An identical request may have finished while we waited for the lock.
    existing = reshipment_by_key(db, key)
    if existing is not None:
        return replay_reshipment(existing, body, response)

    check_items(db, body)
    reshipment = Reshipment(
        order_id=body.order_id,
        items=[item.model_dump() for item in body.items],
        status="OPEN",
        created_at=now(),
        idempotency_key=key,
    )
    db.add(reshipment)
    try:
        db.commit()
    except IntegrityError as exc:
        # Safety net: another request with this key won the race to insert.
        db.rollback()
        if not is_key_clash(exc, RESHIPMENT_KEY_CONSTRAINT):
            raise
        existing = reshipment_by_key(db, key)
        if existing is None:
            raise
        return replay_reshipment(existing, body, response)
    return reshipment


@router.post("/courier-tickets", response_model=CourierTicketOut, status_code=201)
def create_courier_ticket(
    body: CourierTicketCreate,
    response: Response,
    db: DbSession,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> CourierTicket:
    """Open a courier ticket (201), or return the existing one for a repeated key (200)."""
    key = clean_key(idempotency_key)

    existing = ticket_by_key(db, key)
    if existing is not None:
        return replay_ticket(existing, body, response)

    if db.get(Order, body.order_id, with_for_update=True) is None:
        raise HTTPException(status_code=404, detail="Order not found")

    existing = ticket_by_key(db, key)
    if existing is not None:
        return replay_ticket(existing, body, response)

    ticket = CourierTicket(
        order_id=body.order_id,
        reason=body.reason,
        status="OPEN",
        created_at=now(),
        idempotency_key=key,
    )
    db.add(ticket)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        if not is_key_clash(exc, TICKET_KEY_CONSTRAINT):
            raise
        existing = ticket_by_key(db, key)
        if existing is None:
            raise
        return replay_ticket(existing, body, response)
    return ticket

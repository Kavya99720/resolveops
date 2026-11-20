"""Reshipment and courier-ticket write endpoints. Both need the API key.

These tables have no unique key, so repeats are NOT deduplicated here; the
agent service's action_requests key will do that later.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.commerce.app.clock import now
from services.commerce.app.deps import DbSession, require_api_key
from services.commerce.app.models import CourierTicket, OrderItem, Reshipment
from services.commerce.app.routers.orders import get_order_or_404
from services.commerce.app.schemas import (
    CourierTicketCreate,
    CourierTicketOut,
    ReshipmentCreate,
    ReshipmentOut,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


def check_items(db: Session, body: ReshipmentCreate) -> None:
    """Every sku must be on the order, and qty must not exceed what was ordered."""
    rows = db.execute(
        select(OrderItem.sku, func.sum(OrderItem.qty))
        .where(OrderItem.order_id == body.order_id)
        .group_by(OrderItem.sku)
    ).all()
    ordered = {sku: int(qty) for sku, qty in rows}

    requested: dict[str, int] = {}
    for item in body.items:
        requested[item.sku] = requested.get(item.sku, 0) + item.qty

    for sku, qty in requested.items():
        if sku not in ordered:
            raise HTTPException(
                status_code=400, detail=f"Item {sku} is not in order {body.order_id}"
            )
        if qty > ordered[sku]:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot reship {qty} of {sku}: only {ordered[sku]} ordered",
            )


@router.post("/reshipments", response_model=ReshipmentOut, status_code=201)
def create_reshipment(body: ReshipmentCreate, db: DbSession) -> Reshipment:
    """Open a reshipment for items on an order."""
    get_order_or_404(db, body.order_id)
    check_items(db, body)
    reshipment = Reshipment(
        order_id=body.order_id,
        items=[item.model_dump() for item in body.items],
        status="OPEN",
        created_at=now(),
    )
    db.add(reshipment)
    db.commit()
    return reshipment


@router.post("/courier-tickets", response_model=CourierTicketOut, status_code=201)
def create_courier_ticket(body: CourierTicketCreate, db: DbSession) -> CourierTicket:
    """Open a complaint ticket with the courier for an order."""
    get_order_or_404(db, body.order_id)
    ticket = CourierTicket(
        order_id=body.order_id,
        reason=body.reason,
        status="OPEN",
        created_at=now(),
    )
    db.add(ticket)
    db.commit()
    return ticket

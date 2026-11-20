"""Read-only order endpoints. Every route here requires the API key."""

from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.commerce.app.deps import DbSession, require_api_key
from services.commerce.app.models import (
    Order,
    OrderItem,
    Payment,
    Refund,
    Shipment,
    ShipmentEvent,
)
from services.commerce.app.schemas import (
    OrderDetail,
    OrderItemOut,
    OrderSummary,
    PaymentOut,
    RefundOut,
    ShipmentEventOut,
    ShipmentOut,
)

# The key check is attached to the whole router, so no route can forget it.
router = APIRouter(dependencies=[Depends(require_api_key)])


def get_order_or_404(db: Session, order_id: str) -> Order:
    """Return the order, or raise a plain 404."""
    order = db.get(Order, order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return order


@router.get("/orders", response_model=list[OrderSummary])
def list_orders(customer_id: int, db: DbSession) -> list[Order]:
    """List a customer's orders, newest first."""
    stmt = (
        select(Order)
        .where(Order.customer_id == customer_id)
        .order_by(Order.placed_at.desc(), Order.id)
    )
    return list(db.scalars(stmt))


@router.get("/orders/{order_id}", response_model=OrderDetail)
def get_order(order_id: str, db: DbSession) -> OrderDetail:
    """Get one order with its items."""
    order = get_order_or_404(db, order_id)
    items = db.scalars(
        select(OrderItem).where(OrderItem.order_id == order_id).order_by(OrderItem.id)
    )
    return OrderDetail(
        **OrderSummary.model_validate(order).model_dump(),
        items=[OrderItemOut.model_validate(item) for item in items],
    )


@router.get("/orders/{order_id}/shipments", response_model=list[ShipmentOut])
def list_shipments(order_id: str, db: DbSession) -> list[ShipmentOut]:
    """List an order's shipments, each with its events in time order."""
    get_order_or_404(db, order_id)
    shipments = list(
        db.scalars(
            select(Shipment).where(Shipment.order_id == order_id).order_by(Shipment.id)
        )
    )
    events = db.scalars(
        select(ShipmentEvent)
        .where(ShipmentEvent.shipment_id.in_([s.id for s in shipments]))
        .order_by(ShipmentEvent.at, ShipmentEvent.id)
    )
    # Group events by shipment (the models have no relationships).
    by_shipment: dict[int, list[ShipmentEventOut]] = defaultdict(list)
    for event in events:
        by_shipment[event.shipment_id].append(ShipmentEventOut.model_validate(event))

    result: list[ShipmentOut] = []
    for shipment in shipments:
        out = ShipmentOut.model_validate(shipment)
        out.events = by_shipment[shipment.id]
        result.append(out)
    return result


@router.get("/orders/{order_id}/payments", response_model=list[PaymentOut])
def list_payments(order_id: str, db: DbSession) -> list[Payment]:
    """List an order's payments."""
    get_order_or_404(db, order_id)
    stmt = select(Payment).where(Payment.order_id == order_id).order_by(Payment.id)
    return list(db.scalars(stmt))


@router.get("/orders/{order_id}/refunds", response_model=list[RefundOut])
def list_refunds(order_id: str, db: DbSession) -> list[Refund]:
    """List an order's refunds."""
    get_order_or_404(db, order_id)
    stmt = select(Refund).where(Refund.order_id == order_id).order_by(Refund.id)
    return list(db.scalars(stmt))

"""Pure mappers from the agent's API models to the Action Gateway's own dataclasses.

No HTTP, no database, no LLM here. Money stays integer paise and every datetime
must be timezone-aware (a naive datetime raises ValueError, so a bad value can
never reach the Gateway's date maths).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from services.agent.gateway.models import (
    OrderFacts,
    OrderItemFacts,
    PaymentFacts,
    RefundFacts,
    ShipmentEventFacts,
)

from .api_models import (
    ApiOrder,
    ApiOrderItem,
    ApiPayment,
    ApiRefund,
    ApiShipment,
)


@dataclass(frozen=True)
class TimelineFacts:
    """Facts from the shipment timeline tool: items with shipment status, and all events."""

    items: tuple[OrderItemFacts, ...]
    events: tuple[ShipmentEventFacts, ...]


def _require_aware(value: datetime, name: str) -> datetime:
    """Return the datetime, or raise ValueError if it has no timezone."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value


def to_order_facts(order: ApiOrder) -> OrderFacts:
    """Map an order (list or detail) to the Gateway's OrderFacts."""
    return OrderFacts(
        id=order.id,
        customer_id=order.customer_id,
        payment_method=order.payment_method,
        total_paise=order.total_paise,
        status=order.status,
    )


def to_payment_facts(payment: ApiPayment) -> PaymentFacts:
    """Map one payment to PaymentFacts."""
    return PaymentFacts(
        id=payment.id,
        amount_paise=payment.amount_paise,
        status=payment.status,
        at=_require_aware(payment.at, "payment.at"),
    )


def to_refund_facts(refund: ApiRefund) -> RefundFacts:
    """Map one refund to RefundFacts."""
    return RefundFacts(
        id=refund.id,
        amount_paise=refund.amount_paise,
        status=refund.status,
        initiated_at=_require_aware(refund.initiated_at, "refund.initiated_at"),
    )


def to_item_facts(
    items: Iterable[ApiOrderItem], shipments: Sequence[ApiShipment]
) -> tuple[OrderItemFacts, ...]:
    """Map order lines, joining each to its shipment's status through shipment_id.

    An item with no shipment_id (or one that matches no shipment) gets None.
    """
    status_by_id = {shipment.id: shipment.status for shipment in shipments}
    return tuple(
        OrderItemFacts(
            sku=item.sku,
            qty=item.qty,
            unit_price_paise=item.unit_price_paise,
            shipment_status=(
                status_by_id.get(item.shipment_id) if item.shipment_id is not None else None
            ),
        )
        for item in items
    )


def to_event_facts(shipments: Iterable[ApiShipment]) -> tuple[ShipmentEventFacts, ...]:
    """Flatten the events of all shipments into one tuple (shipment order, then event order)."""
    return tuple(
        ShipmentEventFacts(
            type=event.type,
            at=_require_aware(event.at, "event.at"),
            otp_verified=event.otp_verified,
            gps_mismatch_m=event.gps_mismatch_m,
        )
        for shipment in shipments
        for event in shipment.events
    )

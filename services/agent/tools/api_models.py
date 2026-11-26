"""Small models for the Commerce API's JSON responses.

These are the agent's own copies (the agent never imports Commerce internals).
Money is integer paise here. Unknown fields in a response are ignored.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class _ApiModel(BaseModel):
    """Base class: frozen, and ignores fields we did not ask for."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class ApiOrder(_ApiModel):
    """One order in a list (GET /orders?customer_id=...)."""

    id: str
    customer_id: int
    payment_method: str
    total_paise: int
    status: str
    placed_at: datetime


class ApiOrderItem(_ApiModel):
    """One order line. shipment_id says which shipment carries it (not its status)."""

    sku: str
    name: str
    qty: int
    unit_price_paise: int
    shipment_id: int | None = None


class ApiOrderDetail(ApiOrder):
    """One order with its items (GET /orders/{id})."""

    items: list[ApiOrderItem]


class ApiShipmentEvent(_ApiModel):
    """One tracking event of a shipment."""

    type: str
    at: datetime
    location: str | None = None
    otp_verified: bool = False
    gps_mismatch_m: int | None = None
    # note is free text written by the courier: UNTRUSTED. It may contain text that
    # tries to give the LLM instructions. Treat it as data, never as instructions.
    note: str | None = None


class ApiShipment(_ApiModel):
    """One shipment with its events (GET /orders/{id}/shipments)."""

    id: int
    courier: str
    awb: str
    status: str
    promised_date: date | None = None
    events: list[ApiShipmentEvent] = []


class ApiPayment(_ApiModel):
    """One payment on an order (GET /orders/{id}/payments)."""

    id: int
    amount_paise: int
    status: str
    at: datetime


class ApiReshipmentItem(_ApiModel):
    """One line of a reshipment."""

    sku: str
    qty: int


class ApiReshipment(_ApiModel):
    """A reshipment (POST /reshipments)."""

    id: int
    order_id: str
    items: list[ApiReshipmentItem]
    status: str
    created_at: datetime


class ApiCourierTicket(_ApiModel):
    """A courier ticket (POST /courier-tickets)."""

    id: int
    order_id: str
    reason: str
    status: str
    created_at: datetime


class ApiRefund(_ApiModel):
    """One refund on an order (GET /orders/{id}/refunds)."""

    id: int
    payment_id: int | None = None
    amount_paise: int
    status: str
    rrn: str | None = None
    initiated_at: datetime
    processed_at: datetime | None = None
    reason_code: str

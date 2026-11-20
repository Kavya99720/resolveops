"""Pydantic response models for the Commerce API. Money is integer paise.

Internal fields (gateway_ref, created_by, idempotency_key) are left out on purpose.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from services.commerce.app.models import (
    OrderStatus,
    PaymentMethod,
    PaymentStatus,
    RefundStatus,
    ShipmentEventType,
    ShipmentStatus,
)


class _Out(BaseModel):
    """Base class: lets Pydantic read values straight from database objects."""

    model_config = ConfigDict(from_attributes=True)


class OrderSummary(_Out):
    id: str
    customer_id: int
    payment_method: PaymentMethod
    total_paise: int
    status: OrderStatus
    placed_at: datetime


class OrderItemOut(_Out):
    sku: str
    name: str
    qty: int
    unit_price_paise: int
    shipment_id: int | None


class OrderDetail(OrderSummary):
    items: list[OrderItemOut]


class ShipmentEventOut(_Out):
    type: ShipmentEventType
    at: datetime
    location: str | None
    otp_verified: bool
    gps_mismatch_m: int | None
    note: str | None


class ShipmentOut(_Out):
    id: int
    courier: str
    awb: str
    status: ShipmentStatus
    promised_date: date | None
    events: list[ShipmentEventOut] = Field(default_factory=list)


class PaymentOut(_Out):
    id: int
    amount_paise: int
    status: PaymentStatus
    at: datetime


class RefundOut(_Out):
    id: int
    payment_id: int | None
    amount_paise: int
    status: RefundStatus
    rrn: str | None
    initiated_at: datetime
    processed_at: datetime | None
    reason_code: str


# --- Request bodies (unknown fields are rejected, e.g. a new refund destination) ---
class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RefundCreate(_In):
    order_id: str = Field(min_length=1, max_length=20)
    payment_id: int | None = None
    amount_paise: int = Field(gt=0)
    reason_code: str = Field(min_length=1, max_length=50)


class ReshipmentItem(_In):
    sku: str = Field(min_length=1, max_length=40)
    qty: int = Field(ge=1)


class ReshipmentCreate(_In):
    order_id: str = Field(min_length=1, max_length=20)
    items: list[ReshipmentItem] = Field(min_length=1)


class ReshipmentOut(_Out):
    id: int
    order_id: str
    items: list[ReshipmentItem]
    status: str
    created_at: datetime


class CourierTicketCreate(_In):
    order_id: str = Field(min_length=1, max_length=20)
    reason: str = Field(min_length=1, max_length=500)


class CourierTicketOut(_Out):
    id: int
    order_id: str
    reason: str
    status: str
    created_at: datetime


class ResetResult(BaseModel):
    row_counts: dict[str, int]

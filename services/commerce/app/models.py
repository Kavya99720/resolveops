"""SQLAlchemy models for the commerce schema (see docs/SPEC.md section 7).

Money is always integer paise. Timestamps are timezone-aware.
"""

import enum
from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from services.commerce.app.db import Base


# --- Enums: stored as VARCHAR + CHECK (easy to change with Alembic) ---
class PaymentMethod(enum.StrEnum):
    UPI = "UPI"
    CARD = "CARD"
    COD = "COD"


class OrderStatus(enum.StrEnum):
    PLACED = "PLACED"
    SHIPPED = "SHIPPED"
    PARTIALLY_DELIVERED = "PARTIALLY_DELIVERED"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"
    RTO = "RTO"


class ShipmentStatus(enum.StrEnum):
    CREATED = "CREATED"
    IN_TRANSIT = "IN_TRANSIT"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    RTO = "RTO"


class ShipmentEventType(enum.StrEnum):
    PICKED_UP = "PICKED_UP"
    IN_TRANSIT = "IN_TRANSIT"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    ATTEMPT_FAILED = "ATTEMPT_FAILED"
    DELIVERED = "DELIVERED"
    RTO_INITIATED = "RTO_INITIATED"
    RTO_DELIVERED = "RTO_DELIVERED"


class PaymentStatus(enum.StrEnum):
    AUTHORIZED = "AUTHORIZED"
    CAPTURED = "CAPTURED"
    FAILED = "FAILED"
    AUTO_REVERSED = "AUTO_REVERSED"


class RefundStatus(enum.StrEnum):
    INITIATED = "INITIATED"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"


def _enum(cls: type[enum.StrEnum], name: str) -> Enum:
    """Build a string column type with a CHECK constraint (no native enum)."""
    return Enum(
        cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
    )


# --- Tables ---
class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email_masked: Mapped[str] = mapped_column(String(100))
    phone_masked: Mapped[str] = mapped_column(String(30))
    city: Mapped[str] = mapped_column(String(60))


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("total_paise >= 0", name="total_nonneg"),
    )

    id: Mapped[str] = mapped_column(String(20), primary_key=True)  # e.g. DM-10234
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("commerce.customers.id"), index=True
    )
    payment_method: Mapped[PaymentMethod] = mapped_column(
        _enum(PaymentMethod, "payment_method")
    )
    total_paise: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[OrderStatus] = mapped_column(_enum(OrderStatus, "order_status"))
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Shipment(Base):
    __tablename__ = "shipments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    courier: Mapped[str] = mapped_column(String(60))
    awb: Mapped[str] = mapped_column(String(40))
    status: Mapped[ShipmentStatus] = mapped_column(
        _enum(ShipmentStatus, "shipment_status")
    )
    promised_date: Mapped[date | None] = mapped_column(Date)


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("qty > 0", name="qty_positive"),
        CheckConstraint("unit_price_paise >= 0", name="unit_price_nonneg"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    shipment_id: Mapped[int | None] = mapped_column(
        ForeignKey("commerce.shipments.id"), index=True
    )
    sku: Mapped[str] = mapped_column(String(40))
    name: Mapped[str] = mapped_column(String(200))
    qty: Mapped[int] = mapped_column(Integer)
    unit_price_paise: Mapped[int] = mapped_column(BigInteger)


class ShipmentEvent(Base):
    __tablename__ = "shipment_events"
    __table_args__ = (
        Index("ix_shipment_events_shipment_id_at", "shipment_id", "at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    shipment_id: Mapped[int] = mapped_column(ForeignKey("commerce.shipments.id"))
    type: Mapped[ShipmentEventType] = mapped_column(
        _enum(ShipmentEventType, "shipment_event_type")
    )
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    location: Mapped[str | None] = mapped_column(String(100))
    otp_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    gps_mismatch_m: Mapped[int | None] = mapped_column(Integer)  # metres
    note: Mapped[str | None] = mapped_column(Text)


class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (
        CheckConstraint("amount_paise > 0", name="amount_positive"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    amount_paise: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[PaymentStatus] = mapped_column(
        _enum(PaymentStatus, "payment_status")
    )
    gateway_ref: Mapped[str | None] = mapped_column(String(60))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Refund(Base):
    __tablename__ = "refunds"
    __table_args__ = (
        CheckConstraint("amount_paise > 0", name="amount_positive"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    payment_id: Mapped[int | None] = mapped_column(
        ForeignKey("commerce.payments.id"), index=True
    )
    amount_paise: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[RefundStatus] = mapped_column(_enum(RefundStatus, "refund_status"))
    rrn: Mapped[str | None] = mapped_column(String(30))
    initiated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason_code: Mapped[str] = mapped_column(String(50))
    created_by: Mapped[str] = mapped_column(String(50))
    # UNIQUE: the same request can never create two refunds.
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)


class Reshipment(Base):
    __tablename__ = "reshipments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    items: Mapped[list] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(30))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # UNIQUE (many NULLs allowed): the same request can never create two reshipments.
    idempotency_key: Mapped[str | None] = mapped_column(String(128), unique=True)


class CourierTicket(Base):
    __tablename__ = "courier_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("commerce.orders.id"), index=True)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # UNIQUE (many NULLs allowed): the same request can never create two tickets.
    idempotency_key: Mapped[str | None] = mapped_column(String(128), unique=True)

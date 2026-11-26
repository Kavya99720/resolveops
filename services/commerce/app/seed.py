"""Seed the commerce schema with small, deterministic, fictional DemoMart data.

Run from the project root:  python -m services.commerce.app.seed
It deletes all commerce rows and reloads them in ONE transaction, then prints
row counts only. For the demo database only.
"""

from datetime import date, datetime, timedelta
from itertools import count
from typing import NamedTuple

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from services.commerce.app.clock import NOW
from services.commerce.app.db import SessionLocal
from services.commerce.app.models import (
    CourierTicket,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Refund,
    RefundStatus,
    Reshipment,
    Shipment,
    ShipmentEvent,
    ShipmentEventType,
    ShipmentStatus,
)

# Every date below is "NOW minus something" (NOW lives in clock.py). The seed
# always uses the fixed NOW, never now(), so it is reproducible.

COURIERS = ["SwiftKart Logistics", "BlueLine Express", "EcoShip"]
HUBS = ["Origin warehouse", "Transit hub", "Local delivery hub", "Customer address"]

# Delete children before parents; insert in the reverse (parents first).
DELETE_ORDER = [
    Refund,
    ShipmentEvent,
    OrderItem,
    Reshipment,
    CourierTicket,
    Payment,
    Shipment,
    Order,
    Customer,
]
# Tables with an integer id sequence (everything except orders, which use text ids).
SEQUENCE_TABLES = [
    Customer,
    Shipment,
    OrderItem,
    ShipmentEvent,
    Payment,
    Refund,
    Reshipment,
    CourierTicket,
]


class Item(NamedTuple):
    """One order line (quantity is always 1 in the seed)."""

    sku: str
    name: str
    price_paise: int
    shipment_id: int | None = None


class Rows:
    """Collects seed rows. IDs are explicit so the data is stable."""

    def __init__(self) -> None:
        self.customers: list[Customer] = []
        self.orders: list[Order] = []
        self.shipments: list[Shipment] = []
        self.items: list[OrderItem] = []
        self.payments: list[Payment] = []
        self.refunds: list[Refund] = []
        self.events: list[ShipmentEvent] = []
        self.shipment_ids = count(1)
        self.item_ids = count(1)
        self.payment_ids = count(1)
        self.refund_ids = count(1)
        self.event_ids = count(1)


def ago(days: int = 0, hours: int = 0) -> datetime:
    """Return NOW minus the given time."""
    return NOW - timedelta(days=days, hours=hours)


def add_shipment(
    rows: Rows, order_id: str, status: ShipmentStatus, promised: date
) -> int:
    """Add a shipment and return its id."""
    sid = next(rows.shipment_ids)
    rows.shipments.append(
        Shipment(
            id=sid,
            order_id=order_id,
            courier=COURIERS[sid % len(COURIERS)],
            awb=f"DMX{sid:07d}",
            status=status,
            promised_date=promised,
        )
    )
    return sid


def add_event(
    rows: Rows,
    shipment_id: int,
    kind: ShipmentEventType,
    at: datetime,
    location: str | None = None,
    otp: bool = False,
    note: str | None = None,
) -> None:
    """Add one tracking event to a shipment."""
    rows.events.append(
        ShipmentEvent(
            id=next(rows.event_ids),
            shipment_id=shipment_id,
            type=kind,
            at=at,
            location=location,
            otp_verified=otp,
            note=note,
        )
    )


def add_delivered_shipment(
    rows: Rows, order_id: str, days: int, otp: bool
) -> int:
    """Shipment delivered `days` ago, with the standard 4-event timeline."""
    sid = add_shipment(rows, order_id, ShipmentStatus.DELIVERED, ago(days).date())
    types = ShipmentEventType
    add_event(rows, sid, types.PICKED_UP, ago(days + 4), HUBS[0])
    add_event(rows, sid, types.IN_TRANSIT, ago(days + 3), HUBS[1])
    add_event(rows, sid, types.OUT_FOR_DELIVERY, ago(days, hours=4), HUBS[2])
    add_event(rows, sid, types.DELIVERED, ago(days), HUBS[3], otp=otp)
    return sid


def add_order(
    rows: Rows,
    order_id: str,
    customer_id: int,
    method: PaymentMethod,
    status: OrderStatus,
    placed_at: datetime,
    items: list[Item],
) -> None:
    """Add an order and its items. The total is the sum of the items."""
    total = sum(item.price_paise for item in items)
    rows.orders.append(
        Order(
            id=order_id,
            customer_id=customer_id,
            payment_method=method,
            total_paise=total,
            status=status,
            placed_at=placed_at,
        )
    )
    for item in items:
        rows.items.append(
            OrderItem(
                id=next(rows.item_ids),
                order_id=order_id,
                shipment_id=item.shipment_id,
                sku=item.sku,
                name=item.name,
                qty=1,
                unit_price_paise=item.price_paise,
            )
        )


def add_payment(
    rows: Rows,
    order_id: str,
    amount_paise: int,
    status: PaymentStatus,
    at: datetime,
) -> int:
    """Add a payment and return its id."""
    pid = next(rows.payment_ids)
    rows.payments.append(
        Payment(
            id=pid,
            order_id=order_id,
            amount_paise=amount_paise,
            status=status,
            gateway_ref=f"pay_seed_{pid:04d}",
            at=at,
        )
    )
    return pid


def add_refund(
    rows: Rows,
    order_id: str,
    payment_id: int,
    amount_paise: int,
    status: RefundStatus,
    initiated_at: datetime,
    processed_at: datetime | None = None,
    rrn: str | None = None,
) -> None:
    """Add a refund created by the system."""
    rows.refunds.append(
        Refund(
            id=next(rows.refund_ids),
            order_id=order_id,
            payment_id=payment_id,
            amount_paise=amount_paise,
            status=status,
            rrn=rrn,
            initiated_at=initiated_at,
            processed_at=processed_at,
            reason_code="RETURN_ACCEPTED",
            created_by="system",
            idempotency_key=f"seed-{order_id}-refund",
        )
    )


def add_delivered_order(
    rows: Rows,
    order_id: str,
    customer_id: int,
    item: Item,
    days: int,
    otp: bool,
) -> int:
    """UPI order delivered `days` ago and fully paid. Returns the payment id."""
    placed = ago(days + 7)
    sid = add_delivered_shipment(rows, order_id, days, otp)
    add_order(
        rows,
        order_id,
        customer_id,
        PaymentMethod.UPI,
        OrderStatus.DELIVERED,
        placed,
        [item._replace(shipment_id=sid)],
    )
    return add_payment(
        rows,
        order_id,
        item.price_paise,
        PaymentStatus.CAPTURED,
        placed + timedelta(minutes=1),
    )


def build_rows() -> Rows:
    """Build every seed row in memory (no database access)."""
    rows = Rows()
    rows.customers = [
        Customer(
            id=1,
            name="Asha Rao",
            email_masked="a***@example.com",
            phone_masked="+91 98*****21",
            city="Bengaluru",
        ),
        Customer(
            id=2,
            name="Ravi Menon",
            email_masked="r***@example.com",
            phone_masked="+91 97*****45",
            city="Kochi",
        ),
        # Added in M5-3. Existing customers and orders are never renumbered.
        Customer(
            id=3,
            name="Neha Kapoor",
            email_masked="n***@example.com",
            phone_masked="+91 96*****78",
            city="Pune",
        ),
    ]

    # Delivered but not received.
    add_delivered_order(
        rows, "DM-10001", 1, Item("EAR-101", "Wireless Earbuds", 149900), 2, False
    )
    add_delivered_order(
        rows, "DM-10002", 1, Item("SMW-201", "Smartwatch", 899900), 2, False
    )
    add_delivered_order(
        rows, "DM-10003", 1, Item("KUR-301", "Cotton Kurta Set", 129900), 3, True
    )

    # UPI refund delayed / processed / failed.
    pay = add_delivered_order(
        rows, "DM-10004", 1, Item("SHO-401", "Running Shoes", 179900), 10, True
    )
    add_refund(rows, "DM-10004", pay, 179900, RefundStatus.INITIATED, ago(3))
    pay = add_delivered_order(
        rows, "DM-10005", 1, Item("BOT-501", "Steel Water Bottle", 69900), 12, True
    )
    add_refund(
        rows,
        "DM-10005",
        pay,
        69900,
        RefundStatus.PROCESSED,
        ago(6),
        processed_at=ago(4),
        rrn="412345670005",
    )
    pay = add_delivered_order(
        rows, "DM-10006", 1, Item("SPK-601", "Bluetooth Speaker", 199900), 11, True
    )
    add_refund(rows, "DM-10006", pay, 199900, RefundStatus.FAILED, ago(5))

    add_double_charge_orders(rows)
    add_cod_return_order(rows)
    add_partial_delivery_orders(rows)

    # Ravi's order: used later to test that Asha cannot see it.
    add_delivered_order(
        rows, "DM-20001", 2, Item("BOK-701", "Paperback Novel Set", 64900), 10, True
    )

    # Added in M5-3, always LAST so every id above keeps its old value.
    add_prepaid_rto_order(rows)
    return rows


def add_prepaid_rto_order(rows: Rows) -> None:
    """DM-30001 (customer 3): UPI, paid, three failed attempts, returned to origin.

    The prepaid return-to-origin case: money was captured and no refund exists yet.
    """
    types = ShipmentEventType
    sid = add_shipment(rows, "DM-30001", ShipmentStatus.RTO, ago(9).date())
    add_event(rows, sid, types.PICKED_UP, ago(13), HUBS[0])
    add_event(rows, sid, types.IN_TRANSIT, ago(12), HUBS[1])
    attempts = [
        (8, "Customer unavailable"),
        (6, "Phone not reachable"),
        (4, "Premises closed"),
    ]
    for days, note in attempts:
        add_event(rows, sid, types.OUT_FOR_DELIVERY, ago(days, hours=4), HUBS[2])
        add_event(rows, sid, types.ATTEMPT_FAILED, ago(days), HUBS[3], note=note)
    add_event(rows, sid, types.RTO_INITIATED, ago(3), HUBS[2])
    add_event(rows, sid, types.RTO_DELIVERED, ago(1), HUBS[0])
    placed = ago(14)
    add_order(
        rows,
        "DM-30001",
        3,
        PaymentMethod.UPI,
        OrderStatus.RTO,
        placed,
        [Item("YOG-1301", "Yoga Mat Set", 129900, sid)],
    )
    add_payment(
        rows, "DM-30001", 129900, PaymentStatus.CAPTURED, placed + timedelta(minutes=1)
    )


def add_double_charge_orders(rows: Rows) -> None:
    """DM-10007: two CAPTURED payments. DM-10008: CAPTURED + AUTO_REVERSED."""
    types = ShipmentEventType
    placed = ago(2)
    sid = add_shipment(
        rows,
        "DM-10007",
        ShipmentStatus.IN_TRANSIT,
        (NOW + timedelta(days=1)).date(),
    )
    add_event(rows, sid, types.PICKED_UP, ago(1), HUBS[0])
    add_event(rows, sid, types.IN_TRANSIT, ago(0, hours=12), HUBS[1])
    add_order(
        rows,
        "DM-10007",
        1,
        PaymentMethod.UPI,
        OrderStatus.SHIPPED,
        placed,
        [Item("BAG-1001", "Laptop Backpack", 79900, sid)],
    )
    for minutes in (1, 2):
        add_payment(
            rows,
            "DM-10007",
            79900,
            PaymentStatus.CAPTURED,
            placed + timedelta(minutes=minutes),
        )

    placed = ago(3)
    sid = add_shipment(
        rows,
        "DM-10008",
        ShipmentStatus.IN_TRANSIT,
        (NOW + timedelta(days=1)).date(),
    )
    add_event(rows, sid, types.PICKED_UP, ago(2), HUBS[0])
    add_event(rows, sid, types.IN_TRANSIT, ago(1), HUBS[1])
    add_order(
        rows,
        "DM-10008",
        1,
        PaymentMethod.UPI,
        OrderStatus.SHIPPED,
        placed,
        [Item("LMP-1101", "Desk Lamp", 109900, sid)],
    )
    add_payment(
        rows,
        "DM-10008",
        109900,
        PaymentStatus.CAPTURED,
        placed + timedelta(minutes=1),
    )
    add_payment(
        rows,
        "DM-10008",
        109900,
        PaymentStatus.AUTO_REVERSED,
        placed + timedelta(minutes=2),
    )


def add_cod_return_order(rows: Rows) -> None:
    """DM-10009: COD, three failed attempts, returned to origin, nothing paid."""
    types = ShipmentEventType
    sid = add_shipment(rows, "DM-10009", ShipmentStatus.RTO, ago(9).date())
    add_event(rows, sid, types.PICKED_UP, ago(13), HUBS[0])
    add_event(rows, sid, types.IN_TRANSIT, ago(12), HUBS[1])
    attempts = [
        (8, "Customer unavailable"),
        (6, "Phone not reachable"),
        (4, "Premises closed"),
    ]
    for days, note in attempts:
        add_event(rows, sid, types.OUT_FOR_DELIVERY, ago(days, hours=4), HUBS[2])
        add_event(rows, sid, types.ATTEMPT_FAILED, ago(days), HUBS[3], note=note)
    add_event(rows, sid, types.RTO_INITIATED, ago(3), HUBS[2])
    add_event(rows, sid, types.RTO_DELIVERED, ago(1), HUBS[0])
    add_order(
        rows,
        "DM-10009",
        1,
        PaymentMethod.COD,
        OrderStatus.RTO,
        ago(14),
        [Item("SNK-1201", "Casual Sneakers", 159900, sid)],
    )
    # No payment row: nothing was captured for this COD order.


def add_partial_delivery_orders(rows: Rows) -> None:
    """DM-10010: 3 items, 2 shipments. DM-10011: 2nd item never shipped."""
    types = ShipmentEventType

    # DM-10010: shipment A delivered, shipment B still in transit.
    placed = ago(6)
    ship_a = add_shipment(rows, "DM-10010", ShipmentStatus.DELIVERED, ago(1).date())
    add_event(rows, ship_a, types.PICKED_UP, ago(5), HUBS[0])
    add_event(rows, ship_a, types.IN_TRANSIT, ago(4), HUBS[1])
    add_event(rows, ship_a, types.OUT_FOR_DELIVERY, ago(1, hours=4), HUBS[2])
    add_event(rows, ship_a, types.DELIVERED, ago(1), HUBS[3], otp=True)
    ship_b = add_shipment(
        rows,
        "DM-10010",
        ShipmentStatus.IN_TRANSIT,
        (NOW + timedelta(days=2)).date(),
    )
    add_event(rows, ship_b, types.PICKED_UP, ago(2), HUBS[0])
    add_event(rows, ship_b, types.IN_TRANSIT, ago(1), HUBS[1])
    add_order(
        rows,
        "DM-10010",
        1,
        PaymentMethod.UPI,
        OrderStatus.PARTIALLY_DELIVERED,
        placed,
        [
            Item("MUG-801", "Ceramic Mug Set", 89900, ship_a),
            Item("ORG-802", "Table Organiser", 59900, ship_a),
            Item("CLK-803", "Wall Clock", 199900, ship_b),
        ],
    )
    add_payment(
        rows, "DM-10010", 349700, PaymentStatus.CAPTURED, placed + timedelta(minutes=1)
    )

    # DM-10011: only the bedsheet was shipped; pillow covers have no shipment.
    placed = ago(7)
    sid = add_delivered_shipment(rows, "DM-10011", 2, True)
    add_order(
        rows,
        "DM-10011",
        1,
        PaymentMethod.CARD,
        OrderStatus.PARTIALLY_DELIVERED,
        placed,
        [
            Item("BED-901", "Cotton Bedsheet", 129900, sid),
            Item("PIL-902", "Pillow Covers", 49900, None),
        ],
    )
    add_payment(
        rows, "DM-10011", 179800, PaymentStatus.CAPTURED, placed + timedelta(minutes=1)
    )


def delete_all(session: Session) -> None:
    """Delete every commerce row, children first (keeps foreign keys happy)."""
    for model in DELETE_ORDER:
        session.execute(delete(model))


def insert_all(session: Session, rows: Rows) -> None:
    """Insert parents first, flushing between groups."""
    session.add_all(rows.customers)
    session.flush()
    session.add_all(rows.orders)
    session.flush()
    session.add_all(rows.shipments)
    session.flush()
    session.add_all(rows.items + rows.payments)
    session.flush()
    session.add_all(rows.refunds + rows.events)
    session.flush()


def reset_sequences(session: Session) -> None:
    """Move each id counter past the highest seeded id.

    We inserted explicit ids, so Postgres counters did not move. Without this,
    the first API-created row would try id 1 and clash with a seeded row.
    """
    for model in SEQUENCE_TABLES:
        table = model.__table__.fullname  # our own constant, not user input
        session.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                f"COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM {table}"
            )
        )


def reset_and_seed(session: Session) -> dict[str, int]:
    """Wipe and reload the commerce data. Returns row counts per table."""
    delete_all(session)
    insert_all(session, build_rows())
    reset_sequences(session)
    models = [
        Customer,
        Order,
        OrderItem,
        Shipment,
        ShipmentEvent,
        Payment,
        Refund,
        Reshipment,
        CourierTicket,
    ]
    return {
        m.__tablename__: session.scalar(select(func.count()).select_from(m)) or 0
        for m in models
    }


def main() -> None:
    """Run the seed in one transaction and print row counts only."""
    with SessionLocal.begin() as session:
        counts = reset_and_seed(session)
    for table, n in counts.items():
        print(f"{table}: {n}")


if __name__ == "__main__":
    main()

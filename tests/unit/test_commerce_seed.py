"""Seed tests: build the rows in memory (no database) and check the M5-3 additions.

The seed module imports the Commerce db module, which needs DATABASE_URL to be set
(it only reads the variable; nothing connects). Without it these tests are skipped.
"""

from __future__ import annotations

import pytest

try:
    from services.commerce.app import seed
    from services.commerce.app.models import OrderStatus, PaymentMethod, PaymentStatus, ShipmentStatus
except RuntimeError:  # DATABASE_URL is not set
    pytest.skip("DATABASE_URL is not set", allow_module_level=True)


@pytest.fixture(scope="module")
def rows() -> seed.Rows:
    """Every seed row, built once."""
    return seed.build_rows()


def test_row_counts(rows):
    assert len(rows.customers) == 3
    assert len(rows.orders) == 13
    assert len(rows.items) == 16
    assert len(rows.shipments) == 14
    assert len(rows.events) == 62
    assert len(rows.payments) == 14
    assert len(rows.refunds) == 3


def test_existing_rows_keep_their_ids_and_amounts(rows):
    orders = {order.id: order for order in rows.orders}
    old_ids = [f"DM-100{n:02d}" for n in range(1, 12)] + ["DM-20001"]
    assert all(order_id in orders for order_id in old_ids)
    assert orders["DM-10001"].total_paise == 149900
    assert orders["DM-10001"].customer_id == 1
    assert orders["DM-10002"].total_paise == 899900
    assert orders["DM-10009"].payment_method == PaymentMethod.COD
    assert orders["DM-20001"].customer_id == 2
    # Old customers are unchanged and customer 3 is new.
    assert [customer.id for customer in rows.customers] == [1, 2, 3]
    assert rows.customers[0].name == "Asha Rao"
    assert rows.customers[1].name == "Ravi Menon"


def test_new_ids_come_after_all_old_ids(rows):
    # Old maxima: shipments 13, items 15, payments 13, events 52.
    new_shipment = next(s for s in rows.shipments if s.order_id == "DM-30001")
    new_item = next(i for i in rows.items if i.order_id == "DM-30001")
    new_payment = next(p for p in rows.payments if p.order_id == "DM-30001")
    new_events = [e for e in rows.events if e.shipment_id == new_shipment.id]
    assert new_shipment.id == 14
    assert new_item.id == 16
    assert new_payment.id == 14
    assert sorted(e.id for e in new_events) == list(range(53, 63))


def test_ids_are_unique(rows):
    for group in (rows.shipments, rows.items, rows.payments, rows.events, rows.refunds):
        ids = [row.id for row in group]
        assert len(ids) == len(set(ids))


def test_prepaid_rto_order(rows):
    order = next(o for o in rows.orders if o.id == "DM-30001")
    payments = [p for p in rows.payments if p.order_id == "DM-30001"]
    shipment = next(s for s in rows.shipments if s.order_id == "DM-30001")
    assert order.customer_id == 3
    assert order.payment_method == PaymentMethod.UPI
    assert order.status == OrderStatus.RTO
    assert order.total_paise == 129900
    assert shipment.status == ShipmentStatus.RTO
    assert len(payments) == 1
    assert payments[0].status == PaymentStatus.CAPTURED
    assert payments[0].amount_paise == order.total_paise
    # Nothing has been refunded yet: the customer still needs the refund.
    assert not [r for r in rows.refunds if r.order_id == "DM-30001"]

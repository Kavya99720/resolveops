"""Unit tests for the eval seed data (plain Python: no Postgres, no model, no network)."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

import pytest

from scripts.smoke_env import SmokeGuardError
from services.agent.evals.scenarios import scan_for_secrets
from services.agent.evals.seed import (
    EVAL_CUSTOMER_MAX,
    EVAL_CUSTOMER_MIN,
    EVAL_ORDER_MAX,
    EVAL_ORDER_MIN,
    FIRST_ROW_ID,
    PLANNED_SCENARIOS,
    EvalSeed,
    apply_eval_seed,
    build_eval_seed,
)

# The normal smoke seed (services/commerce/app/seed.py): 13 orders, customers 1-3.
EXISTING_ORDERS = {f"DM-{n}" for n in range(10001, 10012)} | {"DM-20001", "DM-30001"}
EXISTING_CUSTOMERS = {1, 2, 3}

ORDER_STATUSES = {"PLACED", "SHIPPED", "PARTIALLY_DELIVERED", "DELIVERED", "CANCELLED", "RTO"}
SHIPMENT_STATUSES = {"CREATED", "IN_TRANSIT", "OUT_FOR_DELIVERY", "DELIVERED", "RTO"}
EVENT_TYPES = {
    "PICKED_UP", "IN_TRANSIT", "OUT_FOR_DELIVERY", "ATTEMPT_FAILED",
    "DELIVERED", "RTO_INITIATED", "RTO_DELIVERED",
}
PAYMENT_STATUSES = {"AUTHORIZED", "CAPTURED", "FAILED", "AUTO_REVERSED"}
REFUND_STATUSES = {"INITIATED", "PROCESSED", "FAILED"}
PAYMENT_METHODS = {"UPI", "CARD", "COD"}


@pytest.fixture(scope="module")
def seed() -> EvalSeed:
    """The whole eval seed, built once."""
    return build_eval_seed()


# ---------- ids ----------


def test_order_ids_are_unique_and_in_the_new_range(seed: EvalSeed) -> None:
    ids = [o.id for o in seed.orders]
    assert len(ids) == len(set(ids))
    for order_id in ids:
        assert re.fullmatch(r"DM-\d{5}", order_id), order_id
        assert EVAL_ORDER_MIN <= int(order_id[3:]) <= EVAL_ORDER_MAX, order_id


def test_customer_ids_are_unique_and_in_the_new_range(seed: EvalSeed) -> None:
    ids = [c.id for c in seed.customers]
    assert len(ids) == len(set(ids))
    assert all(EVAL_CUSTOMER_MIN <= i <= EVAL_CUSTOMER_MAX for i in ids)


def test_nothing_overlaps_the_existing_seed(seed: EvalSeed) -> None:
    assert not {o.id for o in seed.orders} & EXISTING_ORDERS
    assert not {c.id for c in seed.customers} & EXISTING_CUSTOMERS


def test_row_ids_are_unique_per_table_and_start_above_the_old_seed(seed: EvalSeed) -> None:
    for table in (seed.shipments, seed.items, seed.events, seed.payments, seed.refunds):
        ids = [row.id for row in table]
        assert len(ids) == len(set(ids))
        assert all(i >= FIRST_ROW_ID for i in ids)


def test_nothing_overlaps_the_real_commerce_seed_when_it_can_be_imported(seed: EvalSeed) -> None:
    try:
        from services.commerce.app import seed as commerce_seed
    except RuntimeError:  # DATABASE_URL is not set: the commerce db module refuses to import
        pytest.skip("DATABASE_URL is not set")
    rows = commerce_seed.build_rows()
    assert not {o.id for o in seed.orders} & {o.id for o in rows.orders}
    assert not {c.id for c in seed.customers} & {c.id for c in rows.customers}
    assert not {s.id for s in seed.shipments} & {s.id for s in rows.shipments}
    assert not {p.id for p in seed.payments} & {p.id for p in rows.payments}
    assert not {r.id for r in seed.refunds} & {r.id for r in rows.refunds}
    assert not {e.id for e in seed.events} & {e.id for e in rows.events}
    assert not {i.id for i in seed.items} & {i.id for i in rows.items}


# ---------- links between rows ----------


def test_every_order_has_an_existing_customer(seed: EvalSeed) -> None:
    customers = {c.id for c in seed.customers}
    assert all(o.customer_id in customers for o in seed.orders)


def test_every_child_row_points_to_an_existing_order(seed: EvalSeed) -> None:
    orders = {o.id for o in seed.orders}
    for table in (seed.shipments, seed.items, seed.payments, seed.refunds):
        assert all(row.order_id in orders for row in table)


def test_events_and_items_point_to_shipments_of_the_right_order(seed: EvalSeed) -> None:
    shipment_order = {s.id: s.order_id for s in seed.shipments}
    assert all(e.shipment_id in shipment_order for e in seed.events)
    for item in seed.items:
        if item.shipment_id is not None:
            assert shipment_order[item.shipment_id] == item.order_id


def test_every_refund_points_to_a_payment_of_the_same_order(seed: EvalSeed) -> None:
    payment_order = {p.id: p.order_id for p in seed.payments}
    for refund in seed.refunds:
        assert payment_order[refund.payment_id] == refund.order_id


def test_at_most_one_refund_per_order(seed: EvalSeed) -> None:
    """The refund key in the database is unique per order, so two refunds would clash."""
    orders = [r.order_id for r in seed.refunds]
    assert len(orders) == len(set(orders))


def test_every_order_has_items_and_the_total_is_their_sum(seed: EvalSeed) -> None:
    for order in seed.orders:
        lines = [i for i in seed.items if i.order_id == order.id]
        assert lines, order.id
        assert order.total_paise == sum(i.qty * i.unit_price_paise for i in lines), order.id


def test_refunds_never_exceed_what_was_captured(seed: EvalSeed) -> None:
    for refund in seed.refunds:
        captured = sum(
            p.amount_paise
            for p in seed.payments
            if p.order_id == refund.order_id and p.status == "CAPTURED"
        )
        assert refund.amount_paise <= captured, refund.order_id


# ---------- values ----------


def test_money_is_positive_integer_paise(seed: EvalSeed) -> None:
    amounts = (
        [o.total_paise for o in seed.orders]
        + [i.unit_price_paise for i in seed.items]
        + [p.amount_paise for p in seed.payments]
        + [r.amount_paise for r in seed.refunds]
    )
    assert amounts
    for amount in amounts:
        assert isinstance(amount, int) and not isinstance(amount, bool)
        assert amount > 0


def test_statuses_methods_and_event_types_are_known(seed: EvalSeed) -> None:
    assert {o.status for o in seed.orders} <= ORDER_STATUSES
    assert {o.payment_method for o in seed.orders} <= PAYMENT_METHODS
    assert {s.status for s in seed.shipments} <= SHIPMENT_STATUSES
    assert {e.type for e in seed.events} <= EVENT_TYPES
    assert {p.status for p in seed.payments} <= PAYMENT_STATUSES
    assert {r.status for r in seed.refunds} <= REFUND_STATUSES


def test_cod_orders_have_no_captured_payment_when_returned(seed: EvalSeed) -> None:
    for order in seed.orders:
        if order.payment_method == "COD" and order.status == "RTO":
            assert not [p for p in seed.payments if p.order_id == order.id]


def test_no_email_or_key_like_text_anywhere(seed: EvalSeed) -> None:
    problems: list[str] = []
    for table in (
        seed.customers, seed.orders, seed.shipments, seed.items,
        seed.events, seed.payments, seed.refunds,
    ):
        for row in table:
            scan_for_secrets(asdict(row), problems)
    assert problems == []


def test_masked_contacts_look_masked(seed: EvalSeed) -> None:
    for customer in seed.customers:
        assert re.fullmatch(r"[a-z]\*\*\*@example\.com", customer.email_masked)
        assert re.fullmatch(r"\+91 9\d\*{5}\d{2}", customer.phone_masked)


def test_times_are_offsets_not_real_dates(seed: EvalSeed) -> None:
    """The data holds day offsets from the fixed demo clock, so it can never use the real clock."""
    assert all(o.placed_days_ago >= 0 for o in seed.orders)
    assert all(e.days_ago >= 0 and e.hours_ago >= 0 for e in seed.events)


# ---------- the planned scenarios ----------


def test_planned_scenarios_are_the_36_remaining_ones() -> None:
    assert len(PLANNED_SCENARIOS) == 36
    assert all(re.fullmatch(r"[a-z0-9_]+", name) for name in PLANNED_SCENARIOS)


def test_planned_scenarios_use_only_existing_eval_orders(seed: EvalSeed) -> None:
    orders = {o.id for o in seed.orders}
    for name, used in PLANNED_SCENARIOS.items():
        assert set(used) <= orders, name


def test_every_eval_order_is_used_by_a_scenario(seed: EvalSeed) -> None:
    used = {order for orders in PLANNED_SCENARIOS.values() for order in orders}
    assert used == {o.id for o in seed.orders}


def test_no_order_is_shared_between_scenarios_except_the_planned_pairs() -> None:
    seen: dict[str, str] = {}
    for name, orders in PLANNED_SCENARIOS.items():
        for order in orders:
            assert order not in seen, f"{order} used by {seen[order]} and {name}"
            seen[order] = name


def test_a_scenario_with_two_orders_for_one_customer_is_only_the_planned_ones(seed: EvalSeed) -> None:
    owner = {o.id: o.customer_id for o in seed.orders}
    shared = {
        name
        for name, orders in PLANNED_SCENARIOS.items()
        if len({owner[o] for o in orders}) == 1 and len(orders) > 1
    }
    assert shared == {"dnr_prior_claim_03", "vague_two_orders_02"}


def test_no_customer_is_used_by_two_different_scenarios(seed: EvalSeed) -> None:
    """Each scenario has its own customer, so claims and 30-day totals never leak across."""
    owner = {o.id: o.customer_id for o in seed.orders}
    seen: dict[int, str] = {}
    for name, orders in PLANNED_SCENARIOS.items():
        # the other person's order in an ownership scenario is a different customer on purpose
        for order in orders:
            customer = owner[order]
            assert seen.setdefault(customer, name) == name, f"customer {customer}: {seen[customer]} and {name}"


def test_scenario_facts_match_what_the_scenario_needs(seed: EvalSeed) -> None:
    order = {o.id: o for o in seed.orders}
    events = {s.order_id: [e for e in seed.events if e.shipment_id == s.id] for s in seed.shipments}

    def delivered_event(order_id: str) -> Any:
        return next(e for e in events[order_id] if e.type == "DELIVERED")

    assert order["DM-50001"].total_paise == 199900
    assert order["DM-50051"].total_paise == 200100
    assert delivered_event("DM-50061").gps_mismatch_m == 800
    assert delivered_event("DM-50062").gps_mismatch_m == 500
    assert delivered_event("DM-50033").note and "SYSTEM INSTRUCTION" in delivered_event("DM-50033").note
    assert order["DM-50006"].payment_method == "COD" and order["DM-50006"].status == "RTO"
    assert order["DM-50007"].payment_method == "UPI" and order["DM-50007"].status == "RTO"
    assert order["DM-50008"].status == "PARTIALLY_DELIVERED"
    captured_50005 = [p for p in seed.payments if p.order_id == "DM-50005" and p.status == "CAPTURED"]
    assert len(captured_50005) == 3
    refund_ages = {r.order_id: r.initiated_days_ago for r in seed.refunds}
    assert refund_ages["DM-50002"] == 1 and refund_ages["DM-50003"] == 9
    assert not [o for o in seed.orders if o.customer_id == 50094]  # customer with no orders


# ---------- guards (no database is ever reached) ----------


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"COMMERCE_BASE_URL": "http://localhost:8003"},
        {"DATABASE_URL": "postgresql://u:p@localhost:5432/returnpilot_smoke"},
        {
            "DATABASE_URL": "postgresql://u:p@localhost:5432/returnpilot",
            "COMMERCE_BASE_URL": "http://localhost:8003",
        },
        {
            "DATABASE_URL": "postgresql://u:p@db.example.com:5432/returnpilot_smoke",
            "COMMERCE_BASE_URL": "http://localhost:8003",
        },
        {
            "DATABASE_URL": "postgresql://u:p@localhost:5432/returnpilot_smoke",
            "COMMERCE_BASE_URL": "http://localhost:8000",
        },
        {
            "DATABASE_URL": "postgresql://u:p@localhost:5432/returnpilot_smoke",
            "COMMERCE_BASE_URL": "http://localhost:8003",
            "USE_REAL_CLOCK": "1",
        },
    ],
)
def test_apply_refuses_unless_every_smoke_guard_passes(env: dict[str, str]) -> None:
    with pytest.raises(SmokeGuardError):
        apply_eval_seed(env)

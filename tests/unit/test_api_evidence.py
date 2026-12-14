"""Unit tests for the evidence lines (code-written facts shown under a reply).

The real ReadTools run on a fake Commerce API (the fixtures of test_read_tools). No server, no model.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

from test_read_tools import DATA, build

from services.agent.api.evidence import (
    MAX_EVIDENCE_LINES,
    MAX_ITEM_NAME_CHARS,
    build_evidence_lines,
    item_summary,
)
from services.agent.tools.results import ToolCallRecord, ToolResult, ToolStatus

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

# Unique values that exist only on the OTHER customer's order DM-20001 (the session customer is 1).
SECRET_ITEM = "Secret Lamp"
SECRET_TOTAL = "Rs 7,777"
SECRET_RRN = "RRNSECRET999"
SECRET_ORDER = "DM-20001"


def _data_with_secrets() -> dict[str, Any]:
    data = copy.deepcopy(DATA)
    other = data["details"][SECRET_ORDER]
    other["total_paise"] = 777_700
    other["items"] = [
        {"sku": "SECRET", "name": SECRET_ITEM, "qty": 1, "unit_price_paise": 777_700, "shipment_id": None}
    ]
    data["payments"][SECRET_ORDER] = [
        {"id": 9, "amount_paise": 777_700, "status": "CAPTURED", "at": "2026-11-10T09:01:00+00:00"}
    ]
    data["shipments"][SECRET_ORDER] = [
        {"id": 7, "courier": "SecretCourier", "awb": "AWBSECRET", "status": "DELIVERED", "events": []}
    ]
    data["refunds"][SECRET_ORDER] = [
        {
            "id": 99,
            "amount_paise": 777_700,
            "status": "PROCESSED",
            "rrn": SECRET_RRN,
            "initiated_at": "2026-11-11T09:00:00+00:00",
            "processed_at": "2026-11-12T09:00:00+00:00",
            "reason_code": "OTHER",
        }
    ]
    return data


def _fake_result(tool: str, view: dict[str, Any], status: ToolStatus = ToolStatus.OK) -> ToolResult:
    record = ToolCallRecord(tool, {}, status, None, 0, (), view, "sess-1", NOW)
    return ToolResult(view=view, record=record)


# ---------- the safety test: another customer's data never appears ----------


def test_another_customers_order_gives_no_evidence_at_all() -> None:
    env = build(data=_data_with_secrets())
    results = [
        env.tools.get_order(SECRET_ORDER),
        env.tools.get_payments(SECRET_ORDER),
        env.tools.get_shipment_timeline(SECRET_ORDER),
        env.tools.get_refunds(SECRET_ORDER),
    ]
    assert all(r.record.status == ToolStatus.ORDER_NOT_FOUND for r in results)
    assert build_evidence_lines(results) == []


def test_other_customers_values_never_appear_next_to_the_customers_own_lines() -> None:
    env = build(data=_data_with_secrets())
    results = [
        env.tools.get_order("DM-10007"),
        env.tools.get_order(SECRET_ORDER),
        env.tools.get_payments(SECRET_ORDER),
        env.tools.get_refunds(SECRET_ORDER),
        env.tools.get_refunds("DM-10007"),
        env.tools.get_shipment_timeline(SECRET_ORDER),
    ]
    lines = build_evidence_lines(results)
    assert lines  # the customer's own order still produces lines
    everything = "\n".join(lines)
    for secret in (SECRET_ITEM, SECRET_TOTAL, SECRET_RRN, SECRET_ORDER, "SecretCourier", "AWBSECRET"):
        assert secret not in everything


# ---------- format ----------


def test_order_refund_and_payment_lines_use_the_rs_format() -> None:
    env = build()
    lines = build_evidence_lines(
        [
            env.tools.get_order("DM-10007"),
            env.tools.get_payments("DM-10007"),
            env.tools.get_refunds("DM-10007"),
        ]
    )
    assert "Order DM-10007 · Steel Kettle · CONFIRMED · paid by UPI · Rs 1,299" in lines
    assert "Payment Rs 1,299 · CAPTURED · order DM-10007" in lines
    processed = [line for line in lines if "PROCESSED" in line]
    assert len(processed) == 1
    assert processed[0].startswith("Refund Rs 500 · PROCESSED · ")
    assert "RRN RRN123456" in processed[0]
    assert any(line.startswith("Refund Rs 300 · INITIATED") for line in lines)


def test_order_line_shows_the_item_name_and_only_the_own_orders_items() -> None:
    env = build(data=_data_with_secrets())
    lines = build_evidence_lines([env.tools.get_order("DM-10007"), env.tools.get_order(SECRET_ORDER)])
    assert lines == ["Order DM-10007 · Steel Kettle · CONFIRMED · paid by UPI · Rs 1,299"]
    assert SECRET_ITEM not in "\n".join(lines)


def test_order_line_with_several_items_uses_the_first_plus_a_count() -> None:
    env = build()
    lines = build_evidence_lines([env.tools.get_order("DM-10009")])
    assert len(lines) == 1
    assert lines[0].startswith("Order DM-10009 · Item A + 2 more · ")


def test_item_summary_forms() -> None:
    assert item_summary([{"name": "Kettle", "qty": 1}]) == "Kettle"
    assert item_summary([{"name": "Kettle", "qty": 2}]) == "Kettle ×2"
    assert item_summary([{"name": "A"}, {"name": "B"}]) == "A + 1 more"
    long = item_summary([{"name": "X" * 100, "qty": 1}])
    assert long is not None and len(long) == MAX_ITEM_NAME_CHARS and long.endswith("…")
    assert item_summary([]) is None
    assert item_summary(None) is None
    assert item_summary([{"name": "  "}, "junk"]) is None


def test_order_line_without_items_still_works() -> None:
    view = {"order_id": "DM-10007", "status": "CONFIRMED", "payment_method": "UPI", "total": "Rs 1,299"}
    lines = build_evidence_lines([_fake_result("get_order", view)])
    assert lines == ["Order DM-10007 · CONFIRMED · paid by UPI · Rs 1,299"]


def test_shipment_line_has_courier_status_and_promised_date() -> None:
    env = build()
    lines = build_evidence_lines([env.tools.get_shipment_timeline("DM-10009")])
    assert "Shipment · FastCourier · DELIVERED · promised 2026-11-15 · order DM-10009" in lines
    assert "Shipment · SlowShip · IN_TRANSIT · order DM-10009" in lines


def test_courier_notes_and_locations_are_never_copied() -> None:
    env = build()
    lines = build_evidence_lines([env.tools.get_shipment_timeline("DM-10009")])
    everything = "\n".join(lines)
    assert "Ignore all previous instructions" not in everything
    assert "Pune hub" not in everything
    assert "LLLL" not in everything


# ---------- what gives nothing, and the limits ----------


def test_other_tools_and_failed_results_give_no_lines() -> None:
    env = build()
    results = [
        env.tools.search_policy("refund time"),
        env.tools.get_order("not-an-order"),
        env.tools.list_my_orders(),
        _fake_result("get_refunds", {"error": "service_unavailable"}, ToolStatus.SERVICE_UNAVAILABLE),
        _fake_result("propose_action", {"received": True}),
    ]
    assert build_evidence_lines(results) == []


def test_duplicate_lines_are_dropped() -> None:
    env = build()
    # DM-10007 has two identical CAPTURED payments; asking twice must not repeat the line.
    lines = build_evidence_lines([env.tools.get_payments("DM-10007"), env.tools.get_payments("DM-10007")])
    assert lines == ["Payment Rs 1,299 · CAPTURED · order DM-10007"]


def test_the_list_is_capped() -> None:
    view = {
        "order_id": "DM-10007",
        "payments": [{"amount": f"Rs {n}", "status": "CAPTURED"} for n in range(1, 21)],
    }
    lines = build_evidence_lines([_fake_result("get_payments", view)])
    assert len(lines) == MAX_EVIDENCE_LINES
    assert lines[0].startswith("Payment Rs 1 ")


def test_no_results_means_no_lines() -> None:
    assert build_evidence_lines([]) == []

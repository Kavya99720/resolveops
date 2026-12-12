"""Evidence lines: short facts shown under a reply, written by code from this turn's tool results.

The model's text is never used here. The read tools only return data of the session customer's own
orders (the ownership gate answers "not found" for anyone else's), so a failed result gives no line.
Free text from outside (courier notes, locations) is never copied.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from services.agent.tools.results import ToolResult, ToolStatus

MAX_EVIDENCE_LINES = 8


def _order_line(view: dict[str, Any]) -> str:
    parts = [
        f"Order {view.get('order_id')}",
        str(view.get("status")),
        f"paid by {view.get('payment_method')}",
        str(view.get("total")),
    ]
    return " · ".join(parts)


def _payment_lines(view: dict[str, Any]) -> list[str]:
    return [
        f"Payment {p.get('amount')} · {p.get('status')} · order {view.get('order_id')}"
        for p in view.get("payments", [])
    ]


def _shipment_lines(view: dict[str, Any]) -> list[str]:
    lines = []
    for shipment in view.get("shipments", []):
        parts = [f"Shipment · {shipment.get('courier')} · {shipment.get('status')}"]
        if shipment.get("promised_date"):
            parts.append(f"promised {shipment['promised_date']}")
        parts.append(f"order {view.get('order_id')}")
        lines.append(" · ".join(parts))
    return lines


def _refund_lines(view: dict[str, Any]) -> list[str]:
    lines = []
    for refund in view.get("refunds", []):
        parts = [f"Refund {refund.get('amount')} · {refund.get('status')}"]
        when = refund.get("processed_at") or refund.get("initiated_at")
        if when:
            parts.append(str(when))
        if refund.get("rrn"):
            parts.append(f"RRN {refund['rrn']}")
        parts.append(f"order {view.get('order_id')}")
        lines.append(" · ".join(parts))
    return lines


def build_evidence_lines(results: Iterable[ToolResult]) -> list[str]:
    """Fixed-format lines from the successful order, payment, shipment and refund results.

    Duplicates are dropped and the list is capped at MAX_EVIDENCE_LINES. Any other tool result
    (policy search, proposals, requests, failures) gives nothing.
    """
    lines: list[str] = []
    for result in results:
        if result.record.status != ToolStatus.OK:
            continue
        name, view = result.record.tool_name, result.view
        if name == "get_order":
            new = [_order_line(view)]
        elif name == "get_payments":
            new = _payment_lines(view)
        elif name == "get_shipment_timeline":
            new = _shipment_lines(view)
        elif name == "get_refunds":
            new = _refund_lines(view)
        else:
            continue
        for line in new:
            if line not in lines:
                lines.append(line)
    return lines[:MAX_EVIDENCE_LINES]

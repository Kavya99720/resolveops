"""A fake Commerce API for the action tests: reads AND writes, with failure switches.

Used with httpx.MockTransport, so there is no server and no Postgres. It records every
request so tests can check what was written, with which Idempotency-Key, and what was NOT.
Fictional data only.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Callable

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from services.agent.db.base import Base
from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import CommerceClient

ORDER_ID = "DM-10001"
OTHER_ORDER_ID = "DM-20001"  # belongs to customer 2
STAMP = "2026-11-20T12:00:00+00:00"


def order_json(order_id: str = ORDER_ID, customer_id: int = 1) -> dict[str, Any]:
    """One delivered order with one item carried by shipment 1."""
    return {
        "id": order_id,
        "customer_id": customer_id,
        "payment_method": "UPI",
        "total_paise": 149900,
        "status": "DELIVERED",
        "placed_at": "2026-11-10T09:00:00+00:00",
        "items": [
            {
                "sku": "EAR-101",
                "name": "Wireless Earbuds",
                "qty": 1,
                "unit_price_paise": 149900,
                "shipment_id": 1,
            }
        ],
    }


def shipment_json(delivered_at: str = "2026-11-18T10:00:00+00:00") -> dict[str, Any]:
    """A delivered shipment (GPS 120 m from the address, no OTP)."""
    return {
        "id": 1,
        "courier": "SwiftKart Logistics",
        "awb": "DMX0000001",
        "status": "DELIVERED",
        "promised_date": "2026-11-18",
        "events": [
            {
                "type": "DELIVERED",
                "at": delivered_at,
                "location": "Customer address",
                "otp_verified": False,
                "gps_mismatch_m": 120,
                "note": None,
            }
        ],
    }


PAYMENT = {"id": 1, "amount_paise": 149900, "status": "CAPTURED", "at": "2026-11-10T09:01:00+00:00"}


def refund_json(refund_id: int = 5, status: str = "FAILED", amount: int = 49900) -> dict[str, Any]:
    """A refund row as Commerce returns it."""
    return {
        "id": refund_id,
        "payment_id": 1,
        "amount_paise": amount,
        "status": status,
        "rrn": None,
        "initiated_at": STAMP,
        "processed_at": None,
        "reason_code": "NOT_RECEIVED",
    }


class Shop:
    """A fake Commerce API. Serves reads, applies writes (idempotently), records everything.

    Failure switches (all default off):
    - down: every request answers 503.
    - fail_writes: the next N writes answer 503 WITHOUT being applied.
    - lose_replies: the next N writes ARE applied but answer 503 (the reply is lost).
    - force_write_status: the next write answers this status (for example 409 or 422), not applied.
    - down_after_write: after any write is handled, every later request answers 503.
    - on_write: a callback run when a write arrives, before it is handled.
    """

    def __init__(self) -> None:
        self.orders = {
            ORDER_ID: order_json(),
            OTHER_ORDER_ID: order_json(OTHER_ORDER_ID, customer_id=2),
        }
        self.payments: list[dict[str, Any]] = [PAYMENT]
        self.refunds: list[dict[str, Any]] = []
        self.shipments: list[dict[str, Any]] = [shipment_json()]
        self.paths: list[str] = []
        self.writes: list[dict[str, Any]] = []  # {"path", "key", "body"}
        self.down = False
        self.fail_writes = 0
        self.lose_replies = 0
        self.force_write_status: int | None = None
        self.down_after_write = False
        self.on_write: Callable[[], None] | None = None
        self._replies: dict[str, dict[str, Any]] = {}  # idempotency key -> stored reply
        self._next_id = 100

    # ---------- helpers for tests ----------

    def writes_to(self, path_start: str) -> list[dict[str, Any]]:
        """Recorded writes whose path starts with this text."""
        return [w for w in self.writes if w["path"].startswith(path_start)]

    # ---------- the transport ----------

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if self.down:
            return httpx.Response(503)
        if request.method == "POST":
            return self._write(request)
        return self._read(request)

    def _read(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")  # ["orders", "DM-10001", "payments"]
        order = self.orders.get(parts[1]) if len(parts) >= 2 and parts[0] == "orders" else None
        if order is None:
            return httpx.Response(404)
        if len(parts) == 2:
            return httpx.Response(200, json=order)
        data = {"payments": self.payments, "refunds": self.refunds, "shipments": self.shipments}
        return httpx.Response(200, json=data[parts[2]])

    def _write(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        key = request.headers.get("Idempotency-Key")
        self.writes.append({"path": request.url.path, "key": key, "body": body})
        if self.on_write is not None:
            self.on_write()
        response = self._handle_write(request.url.path, key, body)
        if self.down_after_write:
            self.down = True
        return response

    def _handle_write(self, path: str, key: str | None, body: dict[str, Any]) -> httpx.Response:
        if self.force_write_status is not None:
            status, self.force_write_status = self.force_write_status, None
            return httpx.Response(status)
        if self.fail_writes > 0:
            self.fail_writes -= 1
            return httpx.Response(503)
        reply = self._apply(path, key, body)
        if reply is None:
            return httpx.Response(404)
        if self.lose_replies > 0:
            self.lose_replies -= 1
            return httpx.Response(503)
        return httpx.Response(201, json=reply)

    def _apply(self, path: str, key: str | None, body: dict[str, Any]) -> dict[str, Any] | None:
        """Do the write. The same key returns the stored reply instead of doing it again."""
        if key is not None and key in self._replies:
            return self._replies[key]
        reply: dict[str, Any] | None
        if path == "/refunds":
            reply = refund_json(self._take_id(), "INITIATED", body["amount_paise"])
            reply["reason_code"] = body["reason_code"]
            self.refunds.append(reply)
        elif path == "/reshipments":
            reply = {
                "id": self._take_id(),
                "order_id": body["order_id"],
                "items": body["items"],
                "status": "CREATED",
                "created_at": STAMP,
            }
        elif path == "/courier-tickets":
            reply = {
                "id": self._take_id(),
                "order_id": body["order_id"],
                "reason": body["reason"],
                "status": "OPEN",
                "created_at": STAMP,
            }
        elif path.startswith("/refunds/") and path.endswith("/retry"):
            refund_id = int(path.split("/")[2])
            reply = next((r for r in self.refunds if r["id"] == refund_id), None)
            if reply is not None:
                reply["status"] = "INITIATED"
        else:
            reply = None
        if reply is not None and key is not None:
            self._replies[key] = reply
        return reply

    def _take_id(self) -> int:
        self._next_id += 1
        return self._next_id


def make_commerce(shop: Shop) -> CommerceClient:
    """A CommerceClient wired to the fake shop (no sleeping between retries)."""
    settings = AgentSettings(commerce_base_url="http://commerce.test", commerce_api_key="k")
    return CommerceClient(settings, transport=httpx.MockTransport(shop), sleep=lambda _s: None)


def make_db() -> Iterator[Session]:
    """A fresh in-memory agent database ("agent" schema dropped for SQLite)."""
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session

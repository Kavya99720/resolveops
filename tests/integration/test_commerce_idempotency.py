"""Integration tests: idempotent reshipments and courier tickets (real Postgres).

Each test creates rows with a unique key; the `key` fixture deletes them afterwards.
Order DM-10001 (one item, EAR-101, quantity 1) is only read, never changed.
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
if not os.getenv("DATABASE_URL"):  # db.py needs it at import time
    pytest.skip("DATABASE_URL is not set", allow_module_level=True)

from sqlalchemy import func, select  # noqa: E402

from services.commerce.app.db import SessionLocal  # noqa: E402
from services.commerce.app.models import CourierTicket, Reshipment  # noqa: E402

ORDER = "DM-10001"
ITEMS = [{"sku": "EAR-101", "qty": 1}]


def count(model, key: str) -> int:
    """How many rows carry this idempotency key."""
    with SessionLocal() as db:
        return db.scalar(
            select(func.count()).select_from(model).where(model.idempotency_key == key)
        )


# ---------- reshipments ----------


def test_reshipment_first_call_creates_and_repeat_replays(client, key):
    body = {"order_id": ORDER, "items": ITEMS}
    first = client.post("/reshipments", json=body, headers={"Idempotency-Key": key})
    again = client.post("/reshipments", json=body, headers={"Idempotency-Key": key})
    assert first.status_code == 201
    assert again.status_code == 200
    assert again.json()["id"] == first.json()["id"]
    assert count(Reshipment, key) == 1


def test_reshipment_same_key_different_order_is_409(client, key):
    first = client.post(
        "/reshipments",
        json={"order_id": ORDER, "items": ITEMS},
        headers={"Idempotency-Key": key},
    )
    assert first.status_code == 201
    other = client.post(
        "/reshipments",
        json={"order_id": "DM-10002", "items": [{"sku": "SMW-201", "qty": 1}]},
        headers={"Idempotency-Key": key},
    )
    assert other.status_code == 409
    assert count(Reshipment, key) == 1


def test_reshipment_same_key_different_qty_is_409(client, key):
    client.post(
        "/reshipments",
        json={"order_id": ORDER, "items": ITEMS},
        headers={"Idempotency-Key": key},
    )
    other = client.post(
        "/reshipments",
        json={"order_id": ORDER, "items": [{"sku": "EAR-101", "qty": 2}]},
        headers={"Idempotency-Key": key},
    )
    # The replay check runs before item validation, so a changed body is a 409
    # (even though qty 2 would also be invalid for this one-item order).
    assert other.status_code == 409


def test_reshipment_item_order_and_split_lines_do_not_matter(client, key):
    items = [{"sku": "MUG-801", "qty": 1}, {"sku": "ORG-802", "qty": 1}]
    first = client.post(
        "/reshipments",
        json={"order_id": "DM-10010", "items": items},
        headers={"Idempotency-Key": key},
    )
    reordered = client.post(
        "/reshipments",
        json={"order_id": "DM-10010", "items": list(reversed(items))},
        headers={"Idempotency-Key": key},
    )
    assert first.status_code == 201
    assert reordered.status_code == 200
    assert reordered.json()["id"] == first.json()["id"]


def test_reshipment_different_keys_create_different_rows(client, key):
    body = {"order_id": ORDER, "items": ITEMS}
    one = client.post("/reshipments", json=body, headers={"Idempotency-Key": key})
    two = client.post("/reshipments", json=body, headers={"Idempotency-Key": f"{key}-b"})
    assert one.status_code == two.status_code == 201
    assert one.json()["id"] != two.json()["id"]


def test_reshipment_requires_a_key(client):
    body = {"order_id": ORDER, "items": ITEMS}
    assert client.post("/reshipments", json=body).status_code == 400
    assert client.post("/reshipments", json=body, headers={"Idempotency-Key": " "}).status_code == 400
    too_long = {"Idempotency-Key": "k" * 129}
    assert client.post("/reshipments", json=body, headers=too_long).status_code == 400


def test_reshipment_unknown_order_is_404_and_creates_nothing(client, key):
    response = client.post(
        "/reshipments",
        json={"order_id": "DM-99999", "items": ITEMS},
        headers={"Idempotency-Key": key},
    )
    assert response.status_code == 404
    assert count(Reshipment, key) == 0


def test_reshipment_bad_item_is_400_and_creates_nothing(client, key):
    response = client.post(
        "/reshipments",
        json={"order_id": ORDER, "items": [{"sku": "NOT-ON-ORDER", "qty": 1}]},
        headers={"Idempotency-Key": key},
    )
    assert response.status_code == 400
    assert count(Reshipment, key) == 0


# ---------- courier tickets ----------


def test_ticket_first_call_creates_and_repeat_replays(client, key):
    body = {"order_id": ORDER, "reason": "Marked delivered but not received"}
    first = client.post("/courier-tickets", json=body, headers={"Idempotency-Key": key})
    again = client.post("/courier-tickets", json=body, headers={"Idempotency-Key": key})
    assert first.status_code == 201
    assert again.status_code == 200
    assert again.json()["id"] == first.json()["id"]
    assert count(CourierTicket, key) == 1


def test_ticket_same_key_different_reason_is_409(client, key):
    first = client.post(
        "/courier-tickets",
        json={"order_id": ORDER, "reason": "reason one"},
        headers={"Idempotency-Key": key},
    )
    other = client.post(
        "/courier-tickets",
        json={"order_id": ORDER, "reason": "reason two"},
        headers={"Idempotency-Key": key},
    )
    assert first.status_code == 201
    assert other.status_code == 409
    assert count(CourierTicket, key) == 1


def test_ticket_same_key_different_order_is_409(client, key):
    client.post(
        "/courier-tickets",
        json={"order_id": ORDER, "reason": "same reason"},
        headers={"Idempotency-Key": key},
    )
    other = client.post(
        "/courier-tickets",
        json={"order_id": "DM-10002", "reason": "same reason"},
        headers={"Idempotency-Key": key},
    )
    assert other.status_code == 409


def test_ticket_requires_a_key(client):
    body = {"order_id": ORDER, "reason": "x"}
    assert client.post("/courier-tickets", json=body).status_code == 400


def test_ticket_unknown_order_is_404_and_creates_nothing(client, key):
    response = client.post(
        "/courier-tickets",
        json={"order_id": "DM-99999", "reason": "x"},
        headers={"Idempotency-Key": key},
    )
    assert response.status_code == 404
    assert count(CourierTicket, key) == 0


def test_a_key_used_for_a_reshipment_does_not_clash_with_a_ticket(client, key):
    """Keys are unique per table, so the same key may exist in both tables."""
    shipment = client.post(
        "/reshipments",
        json={"order_id": ORDER, "items": ITEMS},
        headers={"Idempotency-Key": key},
    )
    ticket = client.post(
        "/courier-tickets",
        json={"order_id": ORDER, "reason": "x"},
        headers={"Idempotency-Key": key},
    )
    assert shipment.status_code == ticket.status_code == 201


def test_endpoints_still_need_the_api_key(anonymous_client):
    response = anonymous_client.post(
        "/courier-tickets",
        json={"order_id": ORDER, "reason": "x"},
        headers={"Idempotency-Key": "k"},
    )
    assert response.status_code == 401

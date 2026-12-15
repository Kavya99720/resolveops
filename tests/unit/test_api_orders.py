"""Unit tests for GET /api/sessions/{id}/orders (the "your recent orders" list).

The real ReadTools run on a fake Commerce API. No server, no model, no Postgres.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from api_world import build_world
from fake_shop import ORDER_ID, OTHER_ORDER_ID, Shop
from fastapi.testclient import TestClient
from test_read_tools import CUSTOMER, DATA, OTHER_CUSTOMER, _order, build

from services.agent.api.orders_list import OrdersUnavailable, build_order_rows

OLD = "2026-11-01T09:00:00+00:00"
MID = "2026-11-05T09:00:00+00:00"
NEW = "2026-11-10T09:00:00+00:00"


def _listing() -> list[dict[str, Any]]:
    return [
        _order("DM-10007", CUSTOMER, OLD),
        _order("DM-10009", CUSTOMER, NEW),
        _order("DM-10008", CUSTOMER, MID),
    ]


# ---------- build_order_rows ----------


def test_rows_are_newest_first_with_item_summary_and_item_name() -> None:
    rows = build_order_rows(build(orders_response=_listing()).tools)
    assert [r.order_id for r in rows] == ["DM-10009", "DM-10008", "DM-10007"]
    assert rows[0].summary == "Item A + 2 more" and rows[0].item_name == "Item A"
    assert rows[2].summary == "Steel Kettle" and rows[2].item_name == "Steel Kettle"
    assert rows[2].status == "CONFIRMED" and rows[2].total == "Rs 1,299"


def test_a_failing_get_order_keeps_its_row_with_no_summary() -> None:
    data = copy.deepcopy(DATA)
    del data["details"]["DM-10008"]  # the detail answers 404; the list still has the order
    rows = build_order_rows(build(data=data, orders_response=_listing()).tools)
    broken = next(r for r in rows if r.order_id == "DM-10008")
    assert broken.summary is None and broken.item_name is None
    assert broken.status == "CONFIRMED"
    assert len(rows) == 3


def test_at_most_ten_rows() -> None:
    many = [_order(f"DM-{10100 + n}", CUSTOMER, NEW) for n in range(15)]
    assert len(build_order_rows(build(orders_response=many).tools)) == 10


def test_another_customers_order_never_appears() -> None:
    listing = [*_listing(), _order("DM-20001", OTHER_CUSTOMER, NEW)]
    rows = build_order_rows(build(orders_response=listing).tools)
    assert "DM-20001" not in [r.order_id for r in rows]


def test_a_failing_list_raises_orders_unavailable() -> None:
    env = build(orders_response=_listing(), status_for={"/orders": 503})
    with pytest.raises(OrdersUnavailable):
        build_order_rows(env.tools)


def test_no_orders_gives_an_empty_list() -> None:
    assert build_order_rows(build(orders_response=[]).tools) == []


# ---------- the route ----------


class ListingShop(Shop):
    """The fake shop plus GET /orders?customer_id=..., which the plain fake does not serve."""

    def _read(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/orders":
            customer = int(request.url.params["customer_id"])
            mine = [o for o in self.orders.values() if o["customer_id"] == customer]
            return httpx.Response(200, json=mine)
        return super()._read(request)


@pytest.fixture
def world(cfg) -> SimpleNamespace:
    return build_world(cfg, shop=ListingShop())


@pytest.fixture
def client(world) -> Iterator[TestClient]:
    with TestClient(world.app, raise_server_exceptions=False) as test_client:
        yield test_client


def _session(client: TestClient, customer_id: int) -> str:
    response = client.post("/api/sessions", json={"customer_id": customer_id})
    assert response.status_code == 201
    return str(response.json()["session_id"])


def test_route_returns_only_the_session_customers_orders(client) -> None:
    first = client.get(f"/api/sessions/{_session(client, 1)}/orders")
    assert first.status_code == 200
    body = first.json()
    assert [r["order_id"] for r in body] == [ORDER_ID]
    assert body[0]["item_name"] == "Wireless Earbuds"
    assert set(body[0]) == {"order_id", "status", "placed_on", "total", "summary", "item_name"}
    second = client.get(f"/api/sessions/{_session(client, 2)}/orders")
    assert [r["order_id"] for r in second.json()] == [OTHER_ORDER_ID]


def test_route_unknown_session_is_404(client) -> None:
    assert client.get("/api/sessions/not-a-session/orders").status_code == 404


def test_route_commerce_down_is_503_with_fixed_text(client, world) -> None:
    session_id = _session(client, 1)
    world.shop.down = True
    response = client.get(f"/api/sessions/{session_id}/orders")
    assert response.status_code == 503
    assert response.json() == {"detail": "Your orders cannot be loaded right now"}


def test_route_closes_its_commerce_client(client, world) -> None:
    client.get(f"/api/sessions/{_session(client, 1)}/orders")
    assert len(world.clients) == 1
    assert world.clients[0]._http.is_closed

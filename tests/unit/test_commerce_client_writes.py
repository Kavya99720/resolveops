"""Unit tests for the CommerceClient write methods. A fake HTTP transport is used: no server."""

from __future__ import annotations

import json

import httpx
import pytest

from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import (
    CommerceAuthError,
    CommerceClient,
    CommerceConflict,
    CommerceRejected,
    CommerceUnavailable,
    OrderNotFound,
)

BASE_URL = "http://commerce.test"
API_KEY = "test-key-123"
KEY = "key-abc-123"

REFUND = {
    "id": 9,
    "payment_id": 1,
    "amount_paise": 49900,
    "status": "INITIATED",
    "rrn": None,
    "initiated_at": "2026-11-20T12:00:00+00:00",
    "processed_at": None,
    "reason_code": "NOT_RECEIVED",
}
RESHIPMENT = {
    "id": 3,
    "order_id": "DM-10001",
    "items": [{"sku": "EAR-101", "qty": 1}],
    "status": "OPEN",
    "created_at": "2026-11-20T12:00:00+00:00",
}
TICKET = {
    "id": 4,
    "order_id": "DM-10001",
    "reason": "Marked delivered but not received",
    "status": "OPEN",
    "created_at": "2026-11-20T12:00:00+00:00",
}


class Script:
    """A fake Commerce server: plays the given steps in order and records requests."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.steps:
            raise AssertionError("the client made more requests than the test expected")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def make_client(*steps, **changes):
    """Return (client, script, sleeps). sleeps records the backoff waits (no real waiting)."""
    script = Script(*steps)
    sleeps: list[float] = []
    settings = AgentSettings(commerce_base_url=BASE_URL, commerce_api_key=API_KEY, **changes)
    client = CommerceClient(settings, transport=httpx.MockTransport(script), sleep=sleeps.append)
    return client, script, sleeps


def created(data) -> httpx.Response:
    """A 201 response with JSON."""
    return httpx.Response(201, json=data)


def body_of(request: httpx.Request) -> dict:
    """The JSON body the client sent."""
    return json.loads(request.content)


# ---------- requests: path, header, body ----------


def test_create_refund_sends_key_and_body():
    client, script, _ = make_client(created(REFUND))
    refund = client.create_refund(KEY, "DM-10001", 49900, "NOT_RECEIVED", payment_id=1)
    request = script.requests[0]
    assert (request.method, request.url.path) == ("POST", "/refunds")
    assert request.headers["Idempotency-Key"] == KEY
    assert request.headers["X-API-Key"] == API_KEY
    assert body_of(request) == {
        "order_id": "DM-10001",
        "amount_paise": 49900,
        "reason_code": "NOT_RECEIVED",
        "payment_id": 1,
    }
    assert refund.id == 9 and refund.amount_paise == 49900


def test_create_refund_omits_payment_id_when_none():
    client, script, _ = make_client(created(REFUND))
    client.create_refund(KEY, "DM-10001", 49900, "NOT_RECEIVED")
    assert "payment_id" not in body_of(script.requests[0])


def test_create_reshipment_sends_items():
    client, script, _ = make_client(created(RESHIPMENT))
    result = client.create_reshipment(KEY, "DM-10001", [("EAR-101", 1), ("CASE-1", 2)])
    request = script.requests[0]
    assert (request.method, request.url.path) == ("POST", "/reshipments")
    assert request.headers["Idempotency-Key"] == KEY
    assert body_of(request) == {
        "order_id": "DM-10001",
        "items": [{"sku": "EAR-101", "qty": 1}, {"sku": "CASE-1", "qty": 2}],
    }
    assert result.id == 3 and result.items[0].sku == "EAR-101"


def test_create_courier_ticket_sends_reason():
    client, script, _ = make_client(created(TICKET))
    result = client.create_courier_ticket(KEY, "DM-10001", "Marked delivered but not received")
    request = script.requests[0]
    assert (request.method, request.url.path) == ("POST", "/courier-tickets")
    assert request.headers["Idempotency-Key"] == KEY
    assert body_of(request) == {
        "order_id": "DM-10001",
        "reason": "Marked delivered but not received",
    }
    assert result.id == 4


def test_replay_200_is_accepted_like_201():
    client, _, _ = make_client(httpx.Response(200, json=TICKET))
    assert client.create_courier_ticket(KEY, "DM-10001", "x").id == 4


def test_key_is_trimmed():
    client, script, _ = make_client(created(TICKET))
    client.create_courier_ticket(f"  {KEY}  ", "DM-10001", "x")
    assert script.requests[0].headers["Idempotency-Key"] == KEY


@pytest.mark.parametrize("bad_key", ["", "   ", "k" * 129])
def test_bad_key_is_refused_before_any_request(bad_key):
    client, script, _ = make_client()
    with pytest.raises(ValueError):
        client.create_refund(bad_key, "DM-10001", 100, "X")
    assert script.requests == []


# ---------- retries: only with the same key ----------


@pytest.mark.parametrize(
    "first", [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), httpx.Response(503)]
)
def test_keyed_write_is_retried_with_the_same_key_and_body(first):
    client, script, sleeps = make_client(first, created(REFUND))
    refund = client.create_refund(KEY, "DM-10001", 49900, "NOT_RECEIVED")
    assert refund.id == 9
    assert len(script.requests) == 2
    assert script.requests[0].headers["Idempotency-Key"] == KEY
    assert script.requests[1].headers["Idempotency-Key"] == KEY
    assert script.requests[0].content == script.requests[1].content
    assert sleeps == [0.3]


def test_keyed_write_gives_up_after_the_configured_retries():
    client, script, _ = make_client(httpx.ReadTimeout("a"), httpx.ReadTimeout("b"))
    with pytest.raises(CommerceUnavailable):
        client.create_reshipment(KEY, "DM-10001", [("EAR-101", 1)])
    assert len(script.requests) == 2


def test_write_retries_zero_means_one_attempt():
    client, script, _ = make_client(httpx.ReadTimeout("a"), write_retries=0)
    with pytest.raises(CommerceUnavailable):
        client.create_courier_ticket(KEY, "DM-10001", "x")
    assert len(script.requests) == 1


def test_read_retries_do_not_change_write_retries():
    client, script, _ = make_client(httpx.ReadTimeout("a"), read_retries=5, write_retries=0)
    with pytest.raises(CommerceUnavailable):
        client.create_refund(KEY, "DM-10001", 100, "X")
    assert len(script.requests) == 1


@pytest.mark.parametrize(
    "first", [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), httpx.Response(503)]
)
def test_retry_refund_is_never_retried(first):
    client, script, sleeps = make_client(first, httpx.Response(200, json=REFUND))
    with pytest.raises(CommerceUnavailable):
        client.retry_refund(5)
    assert len(script.requests) == 1
    assert sleeps == []


def test_retry_refund_sends_no_key_and_no_body():
    client, script, _ = make_client(httpx.Response(200, json=REFUND))
    refund = client.retry_refund(5)
    request = script.requests[0]
    assert (request.method, request.url.path) == ("POST", "/refunds/5/retry")
    assert "Idempotency-Key" not in request.headers
    assert request.content == b""
    assert refund.id == 9


# ---------- error mapping ----------


def test_409_is_a_conflict_and_not_retried():
    client, script, _ = make_client(httpx.Response(409, json={"detail": "secret detail"}))
    with pytest.raises(CommerceConflict):
        client.create_refund(KEY, "DM-10001", 100, "X")
    assert len(script.requests) == 1


@pytest.mark.parametrize("status", [400, 422])
def test_400_and_422_are_rejected_and_not_retried(status):
    client, script, _ = make_client(httpx.Response(status, json={"detail": "bad"}))
    with pytest.raises(CommerceRejected):
        client.create_reshipment(KEY, "DM-10001", [("NOPE", 1)])
    assert len(script.requests) == 1


def test_404_and_auth_errors_reuse_the_read_errors():
    client, _, _ = make_client(httpx.Response(404), httpx.Response(401))
    with pytest.raises(OrderNotFound):
        client.create_courier_ticket(KEY, "DM-99999", "x")
    with pytest.raises(CommerceAuthError):
        client.create_courier_ticket(KEY, "DM-10001", "x")


def test_retry_refund_409_is_a_conflict():
    client, _, _ = make_client(httpx.Response(409, json={"detail": "Only FAILED refunds"}))
    with pytest.raises(CommerceConflict):
        client.retry_refund(5)


def test_bad_json_and_wrong_shape_are_unavailable():
    client, _, _ = make_client(
        httpx.Response(201, content=b"not json"), created({"unexpected": True})
    )
    with pytest.raises(CommerceUnavailable):
        client.create_courier_ticket(KEY, "DM-10001", "x")
    with pytest.raises(CommerceUnavailable):
        client.create_courier_ticket(KEY, "DM-10001", "x")


def test_errors_and_call_log_never_contain_secrets():
    client, _, _ = make_client(httpx.Response(409, json={"detail": f"{KEY} {API_KEY}"}))
    with pytest.raises(CommerceConflict) as info:
        client.create_refund(KEY, "DM-10001", 100, "X")
    text = str(info.value) + repr(info.value) + repr(client.calls)
    for secret in (KEY, API_KEY, "commerce.test", "secret"):
        assert secret not in text


def test_call_log_records_method_path_and_status():
    client, _, _ = make_client(created(TICKET))
    client.create_courier_ticket(KEY, "DM-10001", "x")
    call = client.calls[0]
    assert (call.method, call.path, call.status_code) == ("POST", "/courier-tickets", 201)

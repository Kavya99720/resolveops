"""Unit tests for the Commerce client and settings. A fake HTTP transport is used: no server."""

from __future__ import annotations

import httpx
import pytest

from services.agent import settings as settings_module
from services.agent.settings import DEFAULT_COMMERCE_BASE_URL, AgentSettings, load_settings
from services.agent.tools.commerce_client import (
    CommerceAuthError,
    CommerceClient,
    CommerceUnavailable,
    OrderNotFound,
)

BASE_URL = "http://commerce.test"
API_KEY = "test-key-123"

ORDER = {
    "id": "DM-10001",
    "customer_id": 1,
    "payment_method": "UPI",
    "total_paise": 149900,
    "status": "DELIVERED",
    "placed_at": "2026-11-10T09:00:00+00:00",
}
ORDER_DETAIL = {
    **ORDER,
    "internal_secret": "must be ignored",
    "items": [
        {"sku": "SKU-1", "name": "Kettle", "qty": 1, "unit_price_paise": 149900, "shipment_id": 1}
    ],
}
SHIPMENT = {
    "id": 1,
    "courier": "FastCourier",
    "awb": "AWB1",
    "status": "DELIVERED",
    "promised_date": "2026-11-15",
    "events": [
        {
            "type": "DELIVERED",
            "at": "2026-11-18T10:00:00+00:00",
            "location": "Pune",
            "otp_verified": True,
            "gps_mismatch_m": 300,
            "note": "Left at door",
        }
    ],
}
PAYMENT = {"id": 1, "amount_paise": 149900, "status": "CAPTURED", "at": "2026-11-10T09:01:00+00:00"}
REFUND = {
    "id": 5,
    "payment_id": 1,
    "amount_paise": 49900,
    "status": "PROCESSED",
    "rrn": "RRN123",
    "initiated_at": "2026-11-19T09:00:00+00:00",
    "processed_at": "2026-11-19T12:00:00+00:00",
    "reason_code": "NOT_RECEIVED",
}


class Script:
    """A fake Commerce server: plays the given steps in order and records requests.

    A step is an httpx.Response to return, or an exception to raise.
    """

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


def make_settings(**changes) -> AgentSettings:
    """Settings for tests: fake URL and key, defaults for the rest."""
    return AgentSettings(commerce_base_url=BASE_URL, commerce_api_key=API_KEY, **changes)


def make_client(*steps, **changes):
    """Return (client, script, sleeps). sleeps records the backoff waits (no real waiting)."""
    script = Script(*steps)
    sleeps: list[float] = []
    client = CommerceClient(
        make_settings(**changes), transport=httpx.MockTransport(script), sleep=sleeps.append
    )
    return client, script, sleeps


def ok(data) -> httpx.Response:
    """A 200 response with JSON."""
    return httpx.Response(200, json=data)


class TestSettings:
    """Settings: the API key is a secret."""

    def test_key_is_hidden_from_repr_and_str(self):
        settings = make_settings()
        assert API_KEY not in repr(settings) and API_KEY not in str(settings)

    def test_load_settings_without_key_raises(self, monkeypatch):
        monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
        monkeypatch.delenv("COMMERCE_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="COMMERCE_API_KEY"):
            load_settings()

    def test_load_settings_reads_key_and_default_url(self, monkeypatch):
        monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
        monkeypatch.setenv("COMMERCE_API_KEY", "from-env-key")
        monkeypatch.delenv("COMMERCE_BASE_URL", raising=False)
        loaded = load_settings()
        assert (loaded.commerce_api_key, loaded.commerce_base_url) == (
            "from-env-key",
            DEFAULT_COMMERCE_BASE_URL,
        )

    def test_default_url_uses_port_8001(self):
        assert DEFAULT_COMMERCE_BASE_URL == "http://localhost:8001"

    def test_load_settings_url_can_be_overridden(self, monkeypatch):
        monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
        monkeypatch.setenv("COMMERCE_API_KEY", "k")
        monkeypatch.setenv("COMMERCE_BASE_URL", "http://other.test:9000")
        assert load_settings().commerce_base_url == "http://other.test:9000"


class TestRequests:
    """What the client sends."""

    def test_api_key_header_is_sent(self):
        client, script, _ = make_client(ok([]))
        client.list_orders(1)
        assert script.requests[0].headers["x-api-key"] == API_KEY

    def test_base_url_is_used(self):
        client, script, _ = make_client(ok([]))
        client.list_orders(1)
        assert script.requests[0].url.host == "commerce.test"

    def test_list_orders_sends_the_given_customer_id(self):
        client, script, _ = make_client(ok([]))
        client.list_orders(7)
        assert script.requests[0].url.params["customer_id"] == "7"

    def test_timeouts_come_from_settings(self):
        client, _, _ = make_client()
        timeout = client._http.timeout
        assert (timeout.connect, timeout.read) == (2.0, 5.0)

    def test_key_is_not_in_the_client_repr(self):
        client, _, _ = make_client()
        assert API_KEY not in repr(client) and API_KEY not in str(client)


class TestRetries:
    """Reads retry once on trouble that may pass; never on 4xx."""

    def test_timeout_then_success(self):
        client, script, sleeps = make_client(httpx.ReadTimeout("slow"), ok([ORDER]))
        orders = client.list_orders(1)
        assert ([o.id for o in orders], len(script.requests), sleeps) == (["DM-10001"], 2, [0.3])

    def test_connect_error_then_success(self):
        client, script, _ = make_client(httpx.ConnectError("down"), ok([]))
        assert (client.list_orders(1), len(script.requests)) == ([], 2)

    def test_server_error_then_success(self):
        client, script, _ = make_client(httpx.Response(503), ok([]))
        assert (client.list_orders(1), len(script.requests)) == ([], 2)

    def test_two_server_errors_raise_unavailable(self):
        client, script, _ = make_client(httpx.Response(503), httpx.Response(500))
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)
        assert len(script.requests) == 2

    def test_two_timeouts_raise_unavailable(self):
        client, _, _ = make_client(httpx.ReadTimeout("a"), httpx.ReadTimeout("b"))
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)

    def test_no_retry_when_retries_is_zero(self):
        client, script, sleeps = make_client(httpx.ReadTimeout("slow"), read_retries=0)
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)
        assert (len(script.requests), sleeps) == (1, [])

    def test_404_is_not_retried(self):
        client, script, _ = make_client(httpx.Response(404, json={"detail": "Order not found"}))
        with pytest.raises(OrderNotFound):
            client.get_order("DM-99999")
        assert len(script.requests) == 1

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_failure_is_not_retried(self, status):
        client, script, _ = make_client(httpx.Response(status))
        with pytest.raises(CommerceAuthError):
            client.list_orders(1)
        assert len(script.requests) == 1

    def test_unexpected_4xx_raises_unavailable(self):
        client, _, _ = make_client(httpx.Response(418))
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)


class TestBadResponses:
    """A response we cannot use counts as the service being unavailable."""

    def test_invalid_json(self):
        client, _, _ = make_client(httpx.Response(200, content=b"not json"))
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)

    def test_list_endpoint_returns_an_object(self):
        client, _, _ = make_client(ok({"oops": 1}))
        with pytest.raises(CommerceUnavailable):
            client.list_orders(1)

    def test_order_with_missing_fields(self):
        client, _, _ = make_client(ok({"id": "DM-10001"}))
        with pytest.raises(CommerceUnavailable):
            client.get_order("DM-10001")


class TestSafeErrors:
    """Error messages never contain the URL, the key or the cause."""

    def test_timeout_error_has_no_url_or_key(self):
        client, _, _ = make_client(httpx.ReadTimeout("a"), httpx.ReadTimeout("b"))
        with pytest.raises(CommerceUnavailable) as caught:
            client.list_orders(1)
        text = str(caught.value)
        assert API_KEY not in text and "commerce.test" not in text

    def test_timeout_error_hides_the_original_exception(self):
        client, _, _ = make_client(httpx.ReadTimeout("a"), httpx.ReadTimeout("b"))
        with pytest.raises(CommerceUnavailable) as caught:
            client.list_orders(1)
        assert caught.value.__cause__ is None

    def test_auth_error_has_no_key(self):
        client, _, _ = make_client(httpx.Response(401))
        with pytest.raises(CommerceAuthError) as caught:
            client.list_orders(1)
        assert API_KEY not in str(caught.value)


class TestParsing:
    """Responses become small typed objects; unknown fields are ignored."""

    def test_get_order_with_items(self):
        client, script, _ = make_client(ok(ORDER_DETAIL))
        order = client.get_order("DM-10001")
        assert (order.id, order.items[0].shipment_id, script.requests[0].url.path) == (
            "DM-10001",
            1,
            "/orders/DM-10001",
        )

    def test_unknown_fields_are_ignored(self):
        client, _, _ = make_client(ok(ORDER_DETAIL))
        assert not hasattr(client.get_order("DM-10001"), "internal_secret")

    def test_shipments_come_with_events(self):
        client, script, _ = make_client(ok([SHIPMENT]))
        shipments = client.list_shipments("DM-10001")
        event = shipments[0].events[0]
        assert (event.otp_verified, event.gps_mismatch_m, event.note) == (True, 300, "Left at door")
        assert script.requests[0].url.path == "/orders/DM-10001/shipments"

    def test_payments(self):
        client, script, _ = make_client(ok([PAYMENT]))
        payments = client.list_payments("DM-10001")
        assert (payments[0].status, script.requests[0].url.path) == (
            "CAPTURED",
            "/orders/DM-10001/payments",
        )

    def test_refunds(self):
        client, script, _ = make_client(ok([REFUND]))
        refunds = client.list_refunds("DM-10001")
        assert (refunds[0].rrn, script.requests[0].url.path) == (
            "RRN123",
            "/orders/DM-10001/refunds",
        )

    def test_refund_without_rrn(self):
        pending = {**REFUND, "status": "INITIATED", "rrn": None, "processed_at": None}
        client, _, _ = make_client(ok([pending]))
        assert client.list_refunds("DM-10001")[0].rrn is None


class TestCallLog:
    """Every HTTP attempt is logged without headers or the key."""

    def test_each_attempt_is_logged(self):
        client, _, _ = make_client(httpx.ReadTimeout("slow"), ok([]))
        client.list_orders(1)
        assert [(c.method, c.path, c.status_code) for c in client.calls] == [
            ("GET", "/orders", None),
            ("GET", "/orders", 200),
        ]

    def test_latency_is_a_non_negative_int(self):
        client, _, _ = make_client(ok([]))
        client.list_orders(1)
        assert isinstance(client.calls[0].latency_ms, int) and client.calls[0].latency_ms >= 0

    def test_log_holds_no_key(self):
        client, _, _ = make_client(ok([]))
        client.list_orders(1)
        assert API_KEY not in repr(client.calls)

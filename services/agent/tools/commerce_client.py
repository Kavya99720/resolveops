"""HTTP client for the Commerce API (the store's systems). Read endpoints only.

It knows nothing about customers or ownership: the Commerce API is not
customer-scoped, so the tools above this client enforce ownership.

Errors are short, fixed messages. They never contain a URL, a header, a response
body or the API key.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from services.agent.settings import AgentSettings

from .api_models import (
    ApiOrder,
    ApiOrderDetail,
    ApiPayment,
    ApiRefund,
    ApiShipment,
)
from .results import HttpCall

ModelT = TypeVar("ModelT", bound=BaseModel)


class CommerceError(Exception):
    """Base class for Commerce client errors. Messages are safe to log."""


class OrderNotFound(CommerceError):
    """The Commerce API answered 404."""


class CommerceUnavailable(CommerceError):
    """No usable answer: timeout, connection error, 5xx, bad JSON or odd status."""


class CommerceAuthError(CommerceError):
    """The Commerce API rejected our API key (401 or 403). A configuration problem."""


class CommerceClient:
    """Talks to the Commerce API with an API key, timeouts and one read retry."""

    def __init__(
        self,
        settings: AgentSettings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the client. Tests pass an httpx.MockTransport and a fake sleep."""
        self._retries = settings.read_retries
        self._backoff_s = settings.retry_backoff_s
        self._sleep = sleep
        self._base_url = settings.commerce_base_url
        self._http = httpx.Client(
            base_url=settings.commerce_base_url,
            headers={"X-API-Key": settings.commerce_api_key},
            timeout=httpx.Timeout(settings.read_timeout_s, connect=settings.connect_timeout_s),
            transport=transport,
        )
        # Every HTTP attempt is logged here (no headers, no key) for tool call records.
        self.calls: list[HttpCall] = []

    def __repr__(self) -> str:
        """Show the base URL only; never the API key."""
        return f"CommerceClient(base_url={self._base_url!r})"

    def close(self) -> None:
        """Close the underlying HTTP connections."""
        self._http.close()

    # ---------- public read methods ----------

    def list_orders(self, customer_id: int) -> list[ApiOrder]:
        """GET /orders?customer_id=... (the caller must pass the SESSION customer id)."""
        data = self._get_json("/orders", {"customer_id": customer_id})
        return _parse_list(ApiOrder, data)

    def get_order(self, order_id: str) -> ApiOrderDetail:
        """GET /orders/{id}. Raises OrderNotFound on 404."""
        return _parse(ApiOrderDetail, self._get_json(f"/orders/{_quote(order_id)}"))

    def list_shipments(self, order_id: str) -> list[ApiShipment]:
        """GET /orders/{id}/shipments (each shipment comes with its events)."""
        data = self._get_json(f"/orders/{_quote(order_id)}/shipments")
        return _parse_list(ApiShipment, data)

    def list_payments(self, order_id: str) -> list[ApiPayment]:
        """GET /orders/{id}/payments."""
        data = self._get_json(f"/orders/{_quote(order_id)}/payments")
        return _parse_list(ApiPayment, data)

    def list_refunds(self, order_id: str) -> list[ApiRefund]:
        """GET /orders/{id}/refunds."""
        data = self._get_json(f"/orders/{_quote(order_id)}/refunds")
        return _parse_list(ApiRefund, data)

    # ---------- internals ----------

    def _log_call(self, path: str, status_code: int | None, started: float) -> None:
        """Remember one HTTP attempt."""
        latency_ms = int((time.perf_counter() - started) * 1000)
        self.calls.append(HttpCall("GET", path, status_code, latency_ms))

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET a path and return the parsed JSON, retrying reads that may be transient."""
        attempts = self._retries + 1
        for attempt in range(attempts):
            last_try = attempt == attempts - 1
            started = time.perf_counter()
            try:
                response = self._http.get(path, params=params)
            except httpx.TransportError:
                self._log_call(path, None, started)
                if last_try:
                    raise CommerceUnavailable("Commerce API did not answer") from None
                self._sleep(self._backoff_s * (2**attempt))
                continue

            status = response.status_code
            self._log_call(path, status, started)
            if status >= 500:
                if last_try:
                    raise CommerceUnavailable("Commerce API server error")
                self._sleep(self._backoff_s * (2**attempt))
                continue
            if status == 404:
                raise OrderNotFound("not found")
            if status in (401, 403):
                raise CommerceAuthError("Commerce API rejected the API key")
            if status >= 400:
                raise CommerceUnavailable("Commerce API returned an unexpected status")
            try:
                return response.json()
            except ValueError:
                raise CommerceUnavailable("Commerce API returned invalid JSON") from None
        raise CommerceUnavailable("Commerce API did not answer")  # not reachable; keeps typing happy


def _quote(order_id: str) -> str:
    """Make an order id safe to put in a URL path (no slashes or dots tricks)."""
    return quote(order_id, safe="")


def _parse(model: type[ModelT], data: Any) -> ModelT:
    """Validate one JSON object. A wrong shape counts as the service being unavailable."""
    try:
        return model.model_validate(data)
    except ValidationError:
        raise CommerceUnavailable("Commerce API returned an unexpected response") from None


def _parse_list(model: type[ModelT], data: Any) -> list[ModelT]:
    """Validate a JSON list of objects."""
    if not isinstance(data, list):
        raise CommerceUnavailable("Commerce API returned an unexpected response")
    return [_parse(model, item) for item in data]

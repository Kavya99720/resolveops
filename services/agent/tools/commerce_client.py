"""HTTP client for the Commerce API (the store's systems): reads, plus the write methods
that only the executor may call (never exposed as LLM tools).

It knows nothing about customers or ownership: the Commerce API is not
customer-scoped, so the tools above this client enforce ownership.

Errors are short, fixed messages. They never contain a URL, a header, a response
body or the API key.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from services.agent.settings import AgentSettings

from .api_models import (
    ApiCourierTicket,
    ApiOrder,
    ApiOrderDetail,
    ApiPayment,
    ApiRefund,
    ApiReshipment,
    ApiShipment,
)
from .results import HttpCall

ModelT = TypeVar("ModelT", bound=BaseModel)
MAX_KEY_LENGTH = 128  # same limit as the Commerce API


class CommerceError(Exception):
    """Base class for Commerce client errors. Messages are safe to log."""


class OrderNotFound(CommerceError):
    """The Commerce API answered 404."""


class CommerceUnavailable(CommerceError):
    """No usable answer: timeout, connection error, 5xx, bad JSON or odd status."""


class CommerceAuthError(CommerceError):
    """The Commerce API rejected our API key (401 or 403). A configuration problem."""


class CommerceConflict(CommerceError):
    """A write got 409: the key was used for another request, or a Commerce rule said no."""


class CommerceRejected(CommerceError):
    """A write got 400 or 422: Commerce says the request itself is invalid."""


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
        self._write_retries = settings.write_retries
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

    # ---------- public write methods ----------
    # NOT exposed as LLM tools. Only the executor (after the Gateway said EXECUTE or a
    # human approved) may call these. A repeated call with the same key returns the
    # original record; the same key with a different request raises CommerceConflict.

    def create_refund(
        self,
        idempotency_key: str,
        order_id: str,
        amount_paise: int,
        reason_code: str,
        payment_id: int | None = None,
    ) -> ApiRefund:
        """POST /refunds. Retried (same key) on timeouts, connection errors and 5xx."""
        body: dict[str, Any] = {
            "order_id": order_id,
            "amount_paise": amount_paise,
            "reason_code": reason_code,
        }
        if payment_id is not None:
            body["payment_id"] = payment_id
        return _parse(ApiRefund, self._post_keyed("/refunds", idempotency_key, body))

    def retry_refund(self, refund_id: int) -> ApiRefund:
        """POST /refunds/{id}/retry. Sent ONCE: it has no key, so it is never retried.

        After a timeout the outcome is unknown (CommerceUnavailable). The executor must
        re-read the refund before doing anything else.
        """
        data = self._request_json(
            "POST", f"/refunds/{_quote(str(refund_id))}/retry", retries=0, is_write=True
        )
        return _parse(ApiRefund, data)

    def create_reshipment(
        self, idempotency_key: str, order_id: str, items: Sequence[tuple[str, int]]
    ) -> ApiReshipment:
        """POST /reshipments. items is a list of (sku, qty). Retried with the same key."""
        body = {
            "order_id": order_id,
            "items": [{"sku": sku, "qty": qty} for sku, qty in items],
        }
        return _parse(ApiReshipment, self._post_keyed("/reshipments", idempotency_key, body))

    def create_courier_ticket(
        self, idempotency_key: str, order_id: str, reason: str
    ) -> ApiCourierTicket:
        """POST /courier-tickets. Retried with the same key."""
        body = {"order_id": order_id, "reason": reason}
        return _parse(ApiCourierTicket, self._post_keyed("/courier-tickets", idempotency_key, body))

    # ---------- internals ----------

    def _log_call(self, method: str, path: str, status_code: int | None, started: float) -> None:
        """Remember one HTTP attempt (method and path only; never headers or body)."""
        latency_ms = int((time.perf_counter() - started) * 1000)
        self.calls.append(HttpCall(method, path, status_code, latency_ms))

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET a path and return the parsed JSON, retrying reads that may be transient."""
        return self._request_json("GET", path, retries=self._retries, params=params)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        retries: int,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        is_write: bool = False,
    ) -> Any:
        """Send one request (retrying timeouts, connection errors and 5xx) and return the JSON.

        The caller decides `retries`: reads use read_retries; writes with an idempotency
        key use write_retries and resend the SAME headers and body; writes without a key
        pass 0. For writes, 409 and 400/422 get their own errors (reads never see them).
        """
        attempts = retries + 1
        for attempt in range(attempts):
            last_try = attempt == attempts - 1
            started = time.perf_counter()
            try:
                response = self._http.request(
                    method, path, params=params, json=body, headers=headers
                )
            except httpx.TransportError:
                self._log_call(method, path, None, started)
                if last_try:
                    raise CommerceUnavailable("Commerce API did not answer") from None
                self._sleep(self._backoff_s * (2**attempt))
                continue

            status = response.status_code
            self._log_call(method, path, status, started)
            if status >= 500:
                if last_try:
                    raise CommerceUnavailable("Commerce API server error")
                self._sleep(self._backoff_s * (2**attempt))
                continue
            if status == 404:
                raise OrderNotFound("not found")
            if status in (401, 403):
                raise CommerceAuthError("Commerce API rejected the API key")
            if is_write and status == 409:
                raise CommerceConflict("Commerce API refused the request (conflict)")
            if is_write and status in (400, 422):
                raise CommerceRejected("Commerce API rejected the request as invalid")
            if status >= 400:
                raise CommerceUnavailable("Commerce API returned an unexpected status")
            try:
                return response.json()
            except ValueError:
                raise CommerceUnavailable("Commerce API returned invalid JSON") from None
        raise CommerceUnavailable("Commerce API did not answer")  # not reachable; keeps typing happy

    def _post_keyed(self, path: str, key: str, body: dict[str, Any]) -> Any:
        """POST with an Idempotency-Key. Retries resend the same key and body."""
        key = key.strip() if isinstance(key, str) else ""
        if not key or len(key) > MAX_KEY_LENGTH:
            raise ValueError(f"idempotency_key must be 1-{MAX_KEY_LENGTH} characters")
        return self._request_json(
            "POST",
            path,
            retries=self._write_retries,
            body=body,
            headers={"Idempotency-Key": key},
            is_write=True,
        )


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

"""Build the Gateway's Evidence from fresh Commerce reads plus the agent database.

Rules this file enforces:
- The customer id is a parameter from the server session; the model never supplies it.
- Every build does FRESH reads. Nothing is cached, because money depends on it.
- An order that does not exist, has a bad id, or belongs to another customer gives
  the same empty Evidence (order=None): no facts, no history, nothing to leak. The
  Gateway then answers ORDER_NOT_FOUND for all three.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from sqlalchemy.orm import Session

from services.agent.db import repository
from services.agent.gateway.models import Evidence, PolicyConfig
from services.agent.tools.commerce_client import CommerceClient, OrderNotFound
from services.agent.tools.facts import (
    to_event_facts,
    to_item_facts,
    to_order_facts,
    to_payment_facts,
    to_refund_facts,
)
from services.agent.tools.formatting import normalize_order_id


class EvidenceBuilder:
    """Reads the order, its payments, refunds and shipments, and the customer's history."""

    def __init__(
        self,
        commerce: CommerceClient,
        config: PolicyConfig,
        clock: Callable[[], datetime],
    ) -> None:
        """Create a builder. `clock` returns the current time and must be timezone-aware."""
        self._commerce = commerce
        self._config = config
        self._clock = clock

    def build(
        self,
        db: Session,
        customer_id: int,
        order_id: str,
        exclude_action_id: int | None = None,
    ) -> Evidence:
        """Return the Evidence for one order of the session customer.

        customer_id comes from the server Session. exclude_action_id is for a request
        that is being re-checked (for example on approval): it does not count itself,
        its own idempotency key or its own claim. A Commerce outage (CommerceUnavailable,
        CommerceAuthError) is NOT caught here; the caller decides what to do.
        """
        not_found = Evidence(session_customer_id=customer_id, order=None)
        clean_id = normalize_order_id(order_id)
        if clean_id is None:
            return not_found
        try:
            order = self._commerce.get_order(clean_id)
            if order.customer_id != customer_id or order.id != clean_id:
                return not_found  # another customer's order: read nothing else
            payments = self._commerce.list_payments(clean_id)
            refunds = self._commerce.list_refunds(clean_id)
            shipments = self._commerce.list_shipments(clean_id)
        except OrderNotFound:
            return not_found

        now = self._clock()
        return Evidence(
            session_customer_id=customer_id,
            order=to_order_facts(order),
            items=to_item_facts(order.items, shipments),
            payments=tuple(to_payment_facts(p) for p in payments),
            refunds=tuple(to_refund_facts(r) for r in refunds),
            shipment_events=to_event_facts(shipments),
            auto_executed_refund_total_30d_paise=repository.auto_executed_total_30d(
                db,
                customer_id,
                now,
                self._config.customer_window_days,
                exclude_action_id,
            ),
            prior_not_received_claims_90d=repository.prior_not_received_claims(
                db,
                customer_id,
                now,
                self._config.prior_claims_window_days,
                exclude_action_id,
            ),
            existing_idempotency_keys=repository.active_keys_for_order(
                db, clean_id, exclude_action_id
            ),
            active_remedies=repository.active_remedies_for_order(
                db, clean_id, exclude_action_id
            ),
        )

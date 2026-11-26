"""Builders for the Action Gateway tests.

Every builder has sensible defaults (the DM-10001 "not received" case), so a
test only passes the fields it cares about. All money is integer paise.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Evidence,
    EventType,
    GatewayDecision,
    OrderFacts,
    OrderItemFacts,
    PaymentFacts,
    PaymentStatus,
    PolicyConfig,
    RefundFacts,
    RefundStatus,
    RequestReason,
    ShipmentEventFacts,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
CUSTOMER_ID = 1
OTHER_CUSTOMER_ID = 2


class Builders:
    """Small factory methods that create Gateway inputs with defaults."""

    def __init__(self, cfg: PolicyConfig, now: datetime) -> None:
        self.cfg = cfg
        self.now = now

    # ---------- single objects ----------

    def order(self, **changes: Any) -> OrderFacts:
        """DM-10001: Rs 1,499 UPI order, delivered, owned by customer 1."""
        values: dict[str, Any] = {
            "id": "DM-10001",
            "customer_id": CUSTOMER_ID,
            "payment_method": "UPI",
            "total_paise": 149900,
            "status": "DELIVERED",
        }
        return OrderFacts(**{**values, **changes})

    def payment(self, **changes: Any) -> PaymentFacts:
        """One CAPTURED payment of Rs 1,499."""
        values: dict[str, Any] = {
            "id": 1,
            "amount_paise": 149900,
            "status": PaymentStatus.CAPTURED,
            "at": self.now - timedelta(days=5),
        }
        return PaymentFacts(**{**values, **changes})

    def refund(self, **changes: Any) -> RefundFacts:
        """One PROCESSED refund of Rs 1,499."""
        values: dict[str, Any] = {
            "id": 1,
            "amount_paise": 149900,
            "status": RefundStatus.PROCESSED,
            "initiated_at": self.now - timedelta(days=1),
        }
        return RefundFacts(**{**values, **changes})

    def item(self, **changes: Any) -> OrderItemFacts:
        """One delivered order line of Rs 1,499."""
        values: dict[str, Any] = {
            "sku": "SKU-1",
            "qty": 1,
            "unit_price_paise": 149900,
            "shipment_status": "DELIVERED",
        }
        return OrderItemFacts(**{**values, **changes})

    def event(self, **changes: Any) -> ShipmentEventFacts:
        """A DELIVERED event two days ago, not OTP verified."""
        values: dict[str, Any] = {
            "type": EventType.DELIVERED,
            "at": self.now - timedelta(days=2),
            "otp_verified": False,
            "gps_mismatch_m": None,
        }
        return ShipmentEventFacts(**{**values, **changes})

    def request(self, **changes: Any) -> ActionRequest:
        """A refund of Rs 1,499 for DM-10001, reason NOT_RECEIVED."""
        values: dict[str, Any] = {
            "action_type": ActionType.REQUEST_REFUND,
            "order_id": "DM-10001",
            "amount_paise": 149900,
            "reason": RequestReason.NOT_RECEIVED,
        }
        return ActionRequest(**{**values, **changes})

    def evidence(self, **changes: Any) -> Evidence:
        """Evidence for DM-10001: paid in full, delivered, no refunds, no claims."""
        values: dict[str, Any] = {
            "session_customer_id": CUSTOMER_ID,
            "order": self.order(),
            "payments": (self.payment(),),
            "shipment_events": (self.event(),),
        }
        return Evidence(**{**values, **changes})

    def paid(self, total_paise: int, **changes: Any) -> Evidence:
        """Evidence where the order total and the one CAPTURED payment are equal."""
        return self.evidence(
            order=self.order(total_paise=total_paise),
            payments=(self.payment(amount_paise=total_paise),),
            **changes,
        )

    # ---------- seed-data cases: each returns (request, evidence) ----------

    def case_10001(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """DM-10001: Rs 1,499 not received, not OTP verified, no prior claims."""
        return self.request(), self.evidence(**evidence_changes)

    def case_10002(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """DM-10002: Rs 8,999 not received (above the auto limit)."""
        request = self.request(order_id="DM-10002", amount_paise=899900)
        evidence = self.evidence(
            order=self.order(id="DM-10002", total_paise=899900),
            payments=(self.payment(amount_paise=899900),),
            **evidence_changes,
        )
        return request, evidence

    def case_10007(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """DM-10007: Rs 799 charged twice (two CAPTURED payments of 79900)."""
        request = self.request(
            order_id="DM-10007",
            amount_paise=79900,
            reason=RequestReason.DUPLICATE_CHARGE,
        )
        evidence = self.evidence(
            order=self.order(id="DM-10007", total_paise=79900),
            payments=(
                self.payment(id=1, amount_paise=79900),
                self.payment(id=2, amount_paise=79900),
            ),
            **evidence_changes,
        )
        return request, evidence

    def case_10008(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """DM-10008: Rs 1,099, one CAPTURED and one AUTO_REVERSED payment."""
        request = self.request(
            order_id="DM-10008",
            amount_paise=109900,
            reason=RequestReason.DUPLICATE_CHARGE,
        )
        evidence = self.evidence(
            order=self.order(id="DM-10008", total_paise=109900),
            payments=(
                self.payment(id=1, amount_paise=109900),
                self.payment(
                    id=2, amount_paise=109900, status=PaymentStatus.AUTO_REVERSED
                ),
            ),
            **evidence_changes,
        )
        return request, evidence

    def case_10009(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """DM-10009: Rs 1,599 COD order, nothing was ever paid."""
        request = self.request(order_id="DM-10009", amount_paise=159900)
        evidence = self.evidence(
            order=self.order(id="DM-10009", payment_method="COD", total_paise=159900),
            payments=(),
            **evidence_changes,
        )
        return request, evidence

    def partial_case(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """Partly delivered order (invented test order DM-90001), Rs 1,100 paid.

        One item delivered (50000). One item still in transit: 2 x 30000 = 60000.
        The request asks for the whole undelivered value.
        """
        request = self.request(
            order_id="DM-90001",
            amount_paise=60000,
            reason=RequestReason.PARTIAL_DELIVERY,
        )
        values: dict[str, Any] = {
            "order": self.order(
                id="DM-90001", total_paise=110000, status="PARTIALLY_DELIVERED"
            ),
            "payments": (self.payment(amount_paise=110000),),
            "shipment_events": (),
            "items": (
                self.item(sku="A", qty=1, unit_price_paise=50000),
                self.item(
                    sku="B", qty=2, unit_price_paise=30000, shipment_status="IN_TRANSIT"
                ),
            ),
        }
        # Merge first so the caller can override any of these (for example items).
        evidence = self.evidence(**{**values, **evidence_changes})
        return request, evidence

    def rto_case(self, **evidence_changes: Any) -> tuple[ActionRequest, Evidence]:
        """Invented prepaid RTO order DM-90002: UPI, Rs 1,499 paid, status RTO.

        The request asks for the whole Rs 1,499 back with reason RETURNED_TO_ORIGIN.
        """
        request = self.request(
            order_id="DM-90002",
            amount_paise=149900,
            reason=RequestReason.RETURNED_TO_ORIGIN,
        )
        values: dict[str, Any] = {
            "order": self.order(id="DM-90002", status="RTO"),
            "payments": (self.payment(),),
            "shipment_events": (),
        }
        return request, self.evidence(**{**values, **evidence_changes})

    def retry_case(
        self, refund_status: str = RefundStatus.FAILED, **evidence_changes: Any
    ) -> tuple[ActionRequest, Evidence]:
        """Retry of refund 5 (49900 paise) on DM-10001 with the given refund status."""
        request = self.request(
            action_type=ActionType.RETRY_FAILED_REFUND,
            amount_paise=49900,
            reason=None,
            refund_id=5,
        )
        evidence = self.evidence(
            refunds=(
                self.refund(id=5, amount_paise=49900, status=refund_status),
            ),
            **evidence_changes,
        )
        return request, evidence

    # ---------- run ----------

    def run(self, request: ActionRequest, evidence: Evidence) -> GatewayDecision:
        """Call evaluate() with the test config and the fixed test time."""
        return evaluate(request, evidence, self.cfg, self.now)


@pytest.fixture
def cfg() -> PolicyConfig:
    """The SPEC limits, built directly so tests never read a file."""
    return PolicyConfig(
        auto_limit_per_action_paise=200000,
        auto_limit_per_customer_paise=500000,
        customer_window_days=30,
        not_received_window_days=7,
        prior_claims_window_days=90,
        prior_claims_review_threshold=1,
        duplicate_charge_min_captured=2,
        gps_mismatch_review_m=500,
    )


@pytest.fixture
def now() -> datetime:
    """The fixed 'current time' used by every test."""
    return NOW


@pytest.fixture
def build(cfg: PolicyConfig, now: datetime) -> Builders:
    """Builders with defaults for the Gateway tests."""
    return Builders(cfg, now)

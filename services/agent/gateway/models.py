"""Plain data types for the Action Gateway.

No database, HTTP or LLM code lives here. The tools layer builds these objects
from the Commerce API and the agent database, then hands them to evaluate().
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import NamedTuple

# Ids of payments, refunds and customers (type depends on the database).
RecordId = int | str

# Plain-string values used by the rules.
ORDER_PARTIALLY_DELIVERED = "PARTIALLY_DELIVERED"
SHIPMENT_DELIVERED = "DELIVERED"
PAYMENT_METHOD_COD = "COD"
ORDER_RTO = "RTO"  # order status: returned to origin


class Decision(StrEnum):
    """The three possible outcomes of the Gateway."""

    EXECUTE = "EXECUTE"
    NEEDS_APPROVAL = "NEEDS_APPROVAL"
    DENY = "DENY"


class ActionType(StrEnum):
    """Actions the agent may propose (the five action tools)."""

    REQUEST_REFUND = "REQUEST_REFUND"
    RETRY_FAILED_REFUND = "RETRY_FAILED_REFUND"
    REQUEST_RESHIPMENT = "REQUEST_RESHIPMENT"
    CREATE_COURIER_TICKET = "CREATE_COURIER_TICKET"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"


class RequestReason(StrEnum):
    """Why a refund or reshipment is requested. Only some have their own rule."""

    NOT_RECEIVED = "NOT_RECEIVED"
    DUPLICATE_CHARGE = "DUPLICATE_CHARGE"
    PARTIAL_DELIVERY = "PARTIAL_DELIVERY"
    RETURNED_TO_ORIGIN = "RETURNED_TO_ORIGIN"  # prepaid order the courier brought back
    OTHER = "OTHER"


class ReasonCode(StrEnum):
    """Why the Gateway decided what it decided (internal; never shown raw to customers)."""

    OK = "OK"
    INVALID_REQUEST = "INVALID_REQUEST"
    ORDER_NOT_FOUND = "ORDER_NOT_FOUND"
    DUPLICATE_ACTION = "DUPLICATE_ACTION"
    REFUND_EXCEEDS_CAPTURED = "REFUND_EXCEEDS_CAPTURED"
    COD_NOT_PAID = "COD_NOT_PAID"
    NOT_A_DUPLICATE_CHARGE = "NOT_A_DUPLICATE_CHARGE"
    AMOUNT_EXCEEDS_DUPLICATE = "AMOUNT_EXCEEDS_DUPLICATE"
    NO_DELIVERY_EVENT = "NO_DELIVERY_EVENT"
    CLAIM_WINDOW_EXPIRED = "CLAIM_WINDOW_EXPIRED"
    NOT_PARTIAL_DELIVERY = "NOT_PARTIAL_DELIVERY"
    AMOUNT_EXCEEDS_UNDELIVERED = "AMOUNT_EXCEEDS_UNDELIVERED"
    RETRY_NOT_FAILED = "RETRY_NOT_FAILED"
    ALREADY_REFUNDED = "ALREADY_REFUNDED"
    RETRY_NEW_DESTINATION = "RETRY_NEW_DESTINATION"
    OTP_VERIFIED_DELIVERY = "OTP_VERIFIED_DELIVERY"
    PRIOR_CLAIMS = "PRIOR_CLAIMS"
    OVER_ACTION_LIMIT = "OVER_ACTION_LIMIT"
    OVER_CUSTOMER_LIMIT_30D = "OVER_CUSTOMER_LIMIT_30D"
    REASON_NEEDS_REVIEW = "REASON_NEEDS_REVIEW"
    AGENT_ESCALATION = "AGENT_ESCALATION"
    NOT_RETURNED_TO_ORIGIN = "NOT_RETURNED_TO_ORIGIN"
    GPS_MISMATCH = "GPS_MISMATCH"
    REMEDY_ALREADY_EXISTS = "REMEDY_ALREADY_EXISTS"


# Which reasons a human may waive. A later approval step uses this: an approval can
# only waive review-only reasons; a hard deny can never be overridden by a person.
HARD_DENY_REASONS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.INVALID_REQUEST,
        ReasonCode.ORDER_NOT_FOUND,  # ownership failures use this same code
        ReasonCode.DUPLICATE_ACTION,
        ReasonCode.REFUND_EXCEEDS_CAPTURED,
        ReasonCode.COD_NOT_PAID,
        ReasonCode.NOT_A_DUPLICATE_CHARGE,
        ReasonCode.AMOUNT_EXCEEDS_DUPLICATE,
        ReasonCode.NO_DELIVERY_EVENT,
        ReasonCode.CLAIM_WINDOW_EXPIRED,
        ReasonCode.NOT_PARTIAL_DELIVERY,
        ReasonCode.AMOUNT_EXCEEDS_UNDELIVERED,
        ReasonCode.RETRY_NOT_FAILED,
        ReasonCode.ALREADY_REFUNDED,
        ReasonCode.RETRY_NEW_DESTINATION,
        ReasonCode.NOT_RETURNED_TO_ORIGIN,
        ReasonCode.REMEDY_ALREADY_EXISTS,
    }
)
REVIEW_ONLY_REASONS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.OK,  # not a blocking reason: there is nothing to waive
        ReasonCode.OTP_VERIFIED_DELIVERY,
        ReasonCode.PRIOR_CLAIMS,
        ReasonCode.OVER_ACTION_LIMIT,
        ReasonCode.OVER_CUSTOMER_LIMIT_30D,
        ReasonCode.REASON_NEEDS_REVIEW,
        ReasonCode.AGENT_ESCALATION,
        ReasonCode.GPS_MISMATCH,
    }
)


def is_waivable(reasons: Iterable[ReasonCode]) -> bool:
    """True only if every reason is review-only, so a human approval may waive them all."""
    return all(reason in REVIEW_ONLY_REASONS for reason in reasons)


class PaymentStatus(StrEnum):
    """Payment states from the commerce schema."""

    AUTHORIZED = "AUTHORIZED"
    CAPTURED = "CAPTURED"
    FAILED = "FAILED"
    AUTO_REVERSED = "AUTO_REVERSED"


class RefundStatus(StrEnum):
    """Refund states from the commerce schema."""

    INITIATED = "INITIATED"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"


class EventType(StrEnum):
    """Shipment event types from the commerce schema."""

    PICKED_UP = "PICKED_UP"
    IN_TRANSIT = "IN_TRANSIT"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    ATTEMPT_FAILED = "ATTEMPT_FAILED"
    DELIVERED = "DELIVERED"
    RTO_INITIATED = "RTO_INITIATED"
    RTO_DELIVERED = "RTO_DELIVERED"


@dataclass(frozen=True)
class PolicyConfig:
    """Limits and windows loaded from policies/policy_config.yaml."""

    auto_limit_per_action_paise: int
    auto_limit_per_customer_paise: int
    customer_window_days: int
    not_received_window_days: int
    prior_claims_window_days: int
    prior_claims_review_threshold: int
    duplicate_charge_min_captured: int
    # A DELIVERED event further than this many metres from the address goes to human
    # review (NOT_RECEIVED claims only). The default keeps older code working.
    gps_mismatch_review_m: int = 500


@dataclass(frozen=True)
class ActionRequest:
    """What the agent proposes. Built by the action tools, never by the LLM directly.

    There is deliberately no customer_id and no role field: identity comes
    from the server session (see Evidence), never from chat text.

    amount_paise for RETRY_FAILED_REFUND and REQUEST_RESHIPMENT must be read by
    the tools layer from stored records (the failed refund, the item prices),
    never from LLM arguments.
    """

    action_type: str
    order_id: str | None  # only ESCALATE_TO_HUMAN may omit it
    amount_paise: int | None = None
    reason: str | None = None
    refund_id: RecordId | None = None  # retry only
    to_original_source: bool = True  # retry only; set by code, the LLM cannot choose

    def idempotency_key(self) -> str:
        """Return hash(order, action, reason, amount, refund) used for duplicate detection.

        The refund id is an empty value when there is none (only retries have one),
        so two retries of different refunds never share a key.
        """
        parts = (self.order_id, self.action_type, self.reason, self.amount_paise)
        refund = "" if self.refund_id is None else str(self.refund_id)
        raw = "|".join([*(str(part) for part in parts), refund])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OrderFacts:
    """The order, as read from the Commerce API."""

    id: str
    customer_id: RecordId
    payment_method: str
    total_paise: int
    status: str


@dataclass(frozen=True)
class OrderItemFacts:
    """One order line with the status of the shipment that carries it."""

    sku: str
    qty: int
    unit_price_paise: int
    shipment_status: str | None  # None means not assigned to any shipment yet


@dataclass(frozen=True)
class PaymentFacts:
    """One payment attempt on the order."""

    id: RecordId
    amount_paise: int
    status: str
    at: datetime


@dataclass(frozen=True)
class RefundFacts:
    """One refund on the order."""

    id: RecordId
    amount_paise: int
    status: str
    initiated_at: datetime


@dataclass(frozen=True)
class ShipmentEventFacts:
    """One shipment tracking event."""

    type: str
    at: datetime
    otp_verified: bool = False
    gps_mismatch_m: int | None = None


class ActiveRemedy(NamedTuple):
    """An earlier refund or reshipment on the order that is still active."""

    action_type: str
    reason: str | None


@dataclass(frozen=True)
class Evidence:
    """Everything the Gateway may look at. Plain data, filled in by the tools layer.

    existing_idempotency_keys holds keys of active actions (PENDING_APPROVAL, APPROVED,
    EXECUTING, EXECUTED), not denied, rejected or failed ones. active_remedies lists the
    active refunds and reshipments on this order (never the request being checked).
    """

    session_customer_id: RecordId
    order: OrderFacts | None
    items: tuple[OrderItemFacts, ...] = ()
    payments: tuple[PaymentFacts, ...] = ()
    refunds: tuple[RefundFacts, ...] = ()
    shipment_events: tuple[ShipmentEventFacts, ...] = ()
    auto_executed_refund_total_30d_paise: int = 0
    prior_not_received_claims_90d: int = 0
    existing_idempotency_keys: frozenset[str] = frozenset()
    active_remedies: tuple[ActiveRemedy, ...] = ()


@dataclass(frozen=True)
class GatewayDecision:
    """The Gateway's answer: a decision, the reasons, and the idempotency key."""

    decision: Decision
    reason_codes: tuple[ReasonCode, ...]
    idempotency_key: str

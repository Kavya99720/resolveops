"""Customer-safe wording for a DENY decision.

One fixed sentence per hard-deny ReasonCode. The sentences use plain words only: no
internal code names, no ids, nothing about other customers. ORDER_NOT_FOUND is the one
code used both for a missing order and for someone else's order, so both give exactly
the same sentence and the customer cannot tell which orders exist.

Pure code: no database, HTTP, LLM or clock.
"""

from __future__ import annotations

from collections.abc import Iterable

from .models import HARD_DENY_REASONS, ReasonCode

NOT_FOUND_MESSAGE = "I can't find that order on your account."
GENERIC_DENY_MESSAGE = "I can't go ahead with this request."

_MESSAGES: dict[ReasonCode, str] = {
    ReasonCode.INVALID_REQUEST: (
        "I couldn't use that request. Please check the order number and try again."
    ),
    ReasonCode.ORDER_NOT_FOUND: NOT_FOUND_MESSAGE,
    ReasonCode.DUPLICATE_ACTION: (
        "This request was already made, so I haven't created a new one."
    ),
    ReasonCode.REFUND_EXCEEDS_CAPTURED: (
        "The amount requested is more than was paid for this order."
    ),
    ReasonCode.COD_NOT_PAID: (
        "This was a cash-on-delivery order and no payment was collected, "
        "so there is nothing to refund."
    ),
    ReasonCode.NOT_A_DUPLICATE_CHARGE: (
        "The records don't show a duplicate charge for this order."
    ),
    ReasonCode.AMOUNT_EXCEEDS_DUPLICATE: (
        "The amount requested is more than the duplicate charge shown in the records."
    ),
    ReasonCode.NO_DELIVERY_EVENT: (
        "The records don't show this order as delivered, so this request can't go ahead."
    ),
    ReasonCode.CLAIM_WINDOW_EXPIRED: (
        "This request is outside the time limit set in the policy."
    ),
    ReasonCode.NOT_PARTIAL_DELIVERY: (
        "The records don't show this order as partly delivered."
    ),
    ReasonCode.AMOUNT_EXCEEDS_UNDELIVERED: (
        "The amount requested is more than the value of the items that were not delivered."
    ),
    ReasonCode.RETRY_NOT_FAILED: (
        "This refund is not in a state where it can be retried."
    ),
    ReasonCode.ALREADY_REFUNDED: (
        "A refund for this order has already been completed."
    ),
    ReasonCode.RETRY_NEW_DESTINATION: (
        "Refunds can only go back to the original payment method."
    ),
    ReasonCode.NOT_RETURNED_TO_ORIGIN: (
        "The records don't show this order as returned to the seller."
    ),
    ReasonCode.REMEDY_ALREADY_EXISTS: (
        "A request for this order is already in progress."
    ),
}

# When a DENY has several reasons, the customer gets ONE sentence: the first of these
# that applies, then the rest in enum order.
_PRIORITY: tuple[ReasonCode, ...] = (
    ReasonCode.INVALID_REQUEST,
    ReasonCode.ORDER_NOT_FOUND,
    ReasonCode.DUPLICATE_ACTION,
)


def message_for(reason: ReasonCode) -> str:
    """The customer-safe sentence for one DENY reason.

    Raises ValueError for a reason that is not a hard deny (a review-only reason never
    produces a DENY, so it has no denial sentence).
    """
    if reason not in HARD_DENY_REASONS:
        raise ValueError("not a DENY reason")
    return _MESSAGES[reason]


def deny_message(reasons: Iterable[ReasonCode]) -> str:
    """ONE customer-safe sentence for a DENY with these reason codes.

    Gate failures (invalid request, not found, repeat) come first. Review-only reasons
    are ignored. With no usable reason a generic sentence is returned.
    """
    present = {reason for reason in reasons if reason in HARD_DENY_REASONS}
    ordered = [*_PRIORITY, *(r for r in ReasonCode if r not in _PRIORITY)]
    for reason in ordered:
        if reason in present:
            return _MESSAGES[reason]
    return GENERIC_DENY_MESSAGE

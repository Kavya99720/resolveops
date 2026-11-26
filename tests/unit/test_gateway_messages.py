"""Unit tests for the customer-safe DENY messages and the hard-deny / review-only split."""

from __future__ import annotations

import re

import pytest

from services.agent.gateway.messages import (
    GENERIC_DENY_MESSAGE,
    NOT_FOUND_MESSAGE,
    deny_message,
    message_for,
)
from services.agent.gateway.models import (
    HARD_DENY_REASONS,
    REVIEW_ONLY_REASONS,
    Decision,
    ReasonCode,
    is_waivable,
)

# Shapes that would mean an internal name leaked: UPPER_SNAKE words, order ids, "paise".
_UPPER_SNAKE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_ORDER_ID = re.compile(r"\bDM-\d+", re.IGNORECASE)


def test_hard_deny_and_review_only_sets_cover_every_reason_code_exactly_once() -> None:
    assert HARD_DENY_REASONS.isdisjoint(REVIEW_ONLY_REASONS)
    assert HARD_DENY_REASONS | REVIEW_ONLY_REASONS == set(ReasonCode)


def test_is_waivable_follows_the_sets() -> None:
    assert is_waivable([ReasonCode.OVER_ACTION_LIMIT, ReasonCode.GPS_MISMATCH])
    assert not is_waivable([ReasonCode.OVER_ACTION_LIMIT, ReasonCode.COD_NOT_PAID])
    assert is_waivable([])


@pytest.mark.parametrize("reason", sorted(HARD_DENY_REASONS))
def test_every_deny_reason_has_a_message(reason: ReasonCode) -> None:
    message = message_for(reason)
    assert isinstance(message, str) and message.endswith(".") and len(message) > 15
    assert deny_message([reason]) == message


@pytest.mark.parametrize("reason", sorted(HARD_DENY_REASONS))
def test_no_message_contains_an_internal_name_or_id(reason: ReasonCode) -> None:
    message = message_for(reason)
    assert not _UPPER_SNAKE.search(message)
    assert not _ORDER_ID.search(message)
    for code in ReasonCode:
        assert code.value not in message  # for example "COD_NOT_PAID"
        if "_" in code.value:
            assert code.value.lower() not in message.lower()  # and "cod_not_paid"
    assert "paise" not in message.lower()


def test_every_message_is_different_and_only_not_found_says_it_cannot_find_the_order() -> None:
    messages = [message_for(reason) for reason in HARD_DENY_REASONS]
    assert len(set(messages)) == len(messages)
    for reason in HARD_DENY_REASONS - {ReasonCode.ORDER_NOT_FOUND}:
        assert "find that order" not in message_for(reason)
    assert message_for(ReasonCode.ORDER_NOT_FOUND) == NOT_FOUND_MESSAGE


def test_missing_order_and_another_customers_order_give_the_same_sentence(build) -> None:
    request = build.request()
    other = build.run(request, build.evidence(order=build.order(customer_id=2)))
    missing = build.run(request, build.evidence(order=None))
    wrong_id = build.run(request, build.evidence(order=build.order(id="DM-99999")))
    for decision in (other, missing, wrong_id):
        assert decision.decision == Decision.DENY
    sentences = {deny_message(d.reason_codes) for d in (other, missing, wrong_id)}
    assert sentences == {NOT_FOUND_MESSAGE}


def test_real_deny_decisions_map_to_one_known_sentence(build) -> None:
    cases = [
        build.run(*build.case_10009()),  # COD, nothing paid
        build.run(*build.case_10008()),  # captured + auto-reversed, not a duplicate
        build.run(*build.retry_case(refund_status="PROCESSED")),
        build.run(*build.rto_case(order=build.order(id="DM-90002", status="DELIVERED"))),
    ]
    known = {message_for(reason) for reason in HARD_DENY_REASONS}
    for decision in cases:
        assert decision.decision == Decision.DENY
        assert deny_message(decision.reason_codes) in known


def test_several_reasons_give_one_sentence_by_priority() -> None:
    both = [ReasonCode.COD_NOT_PAID, ReasonCode.ORDER_NOT_FOUND]
    assert deny_message(both) == NOT_FOUND_MESSAGE
    assert deny_message([ReasonCode.DUPLICATE_ACTION, ReasonCode.COD_NOT_PAID]) == message_for(
        ReasonCode.DUPLICATE_ACTION
    )
    # Without a gate reason, the enum order decides, so the answer is stable.
    pair = [ReasonCode.COD_NOT_PAID, ReasonCode.REFUND_EXCEEDS_CAPTURED]
    assert deny_message(pair) == deny_message(list(reversed(pair)))


def test_generic_sentence_when_nothing_usable() -> None:
    assert deny_message([]) == GENERIC_DENY_MESSAGE
    assert deny_message([ReasonCode.OVER_ACTION_LIMIT]) == GENERIC_DENY_MESSAGE  # review-only


@pytest.mark.parametrize("reason", sorted(REVIEW_ONLY_REASONS))
def test_review_only_reasons_have_no_denial_sentence(reason: ReasonCode) -> None:
    with pytest.raises(ValueError):
        message_for(reason)

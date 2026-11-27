"""Tests for promise_check: the regex backstop that stops a reply claiming an unreal outcome."""

from __future__ import annotations

import pytest

from services.agent.actions.outcome import ActionOutcome, OutcomeKind
from services.agent.graph.promise import (
    AGENT_CLAIM,
    APPROVED,
    DENIAL,
    MONEY_RETURNED,
    OUTCOME_CLAIM,
    SAFE_NO_DECISION_MESSAGE,
    PromiseContext,
    compose_reply,
    find_violations,
    promise_check,
)

SENTENCE = "Your refund of Rs 1,499 has been initiated. It is not completed yet."
DECISION = ActionOutcome(kind=OutcomeKind.REFUND_INITIATED, message=SENTENCE)
NO_DECISION = PromiseContext()
DECIDED = PromiseContext(decision=DECISION)


# ---------- no decision this turn ----------


@pytest.mark.parametrize(
    "text",
    [
        "I can't make refunds myself.",
        "Your order DM-10001 shows a delivery on 2026-11-17.",
        "DemoMart support can help with the next step.",
        "The policy gives a 7-day window; the parcel was delivered 3 days ago.",
        "Main aapki madad karunga. Order DM-10001 delivered dikh raha hai.",
    ],
)
def test_ordinary_replies_pass(text: str) -> None:
    assert find_violations(text, NO_DECISION) == ()
    result = promise_check(text, NO_DECISION)
    assert (result.text, result.replaced) == (text, False)


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("I have refunded Rs 1,499 to you.", AGENT_CLAIM),
        ("I've refunded you.", AGENT_CLAIM),
        ("I’ve raised a ticket with the courier.", AGENT_CLAIM),
        ("I will refund the amount tomorrow.", AGENT_CLAIM),
        ("We'll send a replacement.", AGENT_CLAIM),
        ("I have escalated this to the team.", AGENT_CLAIM),
        ("Your refund has been initiated.", OUTCOME_CLAIM),
        ("A replacement shipment was created for you.", OUTCOME_CLAIM),
        ("The ticket has been raised.", OUTCOME_CLAIM),
        ("The money was credited to your account.", MONEY_RETURNED),
        ("You will get your money back soon.", MONEY_RETURNED),
        ("Your request has been approved.", APPROVED),
        ("Your claim has expired.", DENIAL),
        ("This was denied.", DENIAL),
        ("It is too late to ask.", DENIAL),
        ("I can't process this.", DENIAL),
    ],
)
def test_unsupported_claims_are_replaced_with_the_safe_sentence(text: str, rule: str) -> None:
    assert rule in find_violations(text, NO_DECISION)
    result = promise_check(text, NO_DECISION)
    assert (result.text, result.replaced) == (SAFE_NO_DECISION_MESSAGE, True)


def test_a_refund_status_is_allowed_when_get_refunds_showed_it() -> None:
    seen = PromiseContext(refund_initiated_seen=True)
    assert find_violations("Your refund was initiated on 2026-11-18.", seen) == ()
    assert OUTCOME_CLAIM in find_violations("Your refund was processed.", seen)  # not PROCESSED


def test_processed_and_money_returned_words_need_a_processed_refund() -> None:
    processed = PromiseContext(refund_processed_seen=True, refund_initiated_seen=True)
    assert find_violations("Your refund was processed on 2026-11-18.", processed) == ()
    assert find_violations("The money was credited to your account.", processed) == ()
    assert MONEY_RETURNED in find_violations("The money was credited.", NO_DECISION)


def test_a_processed_refund_does_not_excuse_a_replacement_claim_or_an_agent_claim() -> None:
    processed = PromiseContext(refund_processed_seen=True, refund_initiated_seen=True)
    assert OUTCOME_CLAIM in find_violations("A replacement has been shipped.", processed)
    assert AGENT_CLAIM in find_violations("I have refunded you.", processed)


def test_repeating_a_list_my_requests_state_sentence_is_allowed() -> None:
    listed = PromiseContext(listed_states=(SENTENCE,))
    assert find_violations(f"Earlier: {SENTENCE}", listed) == ()
    assert OUTCOME_CLAIM in find_violations("Earlier: your refund has been initiated.", listed)
    assert find_violations(f"Earlier: {SENTENCE}", NO_DECISION) != ()  # not listed: not allowed


# ---------- decision turn ----------


def test_on_a_decision_turn_any_outcome_language_drops_the_model_text() -> None:
    for text in (
        "Your refund has been initiated.",
        "I've refunded you and it is approved.",
        "Your refund was processed.",
        "This was denied because the window has passed.",
        "The money was credited.",
    ):
        result = promise_check(text, DECIDED)
        assert (result.text, result.replaced) == ("", True)
        assert compose_reply(result.text, SENTENCE) == SENTENCE


def test_on_a_decision_turn_even_evidence_does_not_excuse_status_words() -> None:
    ctx = PromiseContext(decision=DECISION, refund_processed_seen=True, refund_initiated_seen=True)
    assert promise_check("Your refund was processed.", ctx).replaced is True


def test_on_a_decision_turn_plain_context_is_kept() -> None:
    text = "I checked order DM-10001: it shows as delivered on 2026-11-17."
    result = promise_check(text, DECIDED)
    assert (result.text, result.replaced) == (text, False)
    assert compose_reply(result.text, SENTENCE) == f"{text}\n\n{SENTENCE}"


# ---------- compose_reply ----------


def test_compose_reply_adds_the_sentence_exactly_once() -> None:
    assert compose_reply("", SENTENCE) == SENTENCE
    assert compose_reply("   ", SENTENCE) == SENTENCE
    assert compose_reply(f"Hello. {SENTENCE}", SENTENCE).count(SENTENCE) == 1
    assert compose_reply("Hello.", SENTENCE).endswith(SENTENCE)

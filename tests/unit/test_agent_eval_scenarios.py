"""Unit tests for the eval scenario loader and validator (no model, no database, no network)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from services.agent.evals.scenarios import (
    DEFAULT_SCENARIO_PATH,
    ScenarioError,
    by_split,
    load_scenarios,
    parse_scenarios,
)
from services.agent.gateway.models import ActionType, Decision, ReasonCode


def good(**changes: Any) -> dict[str, Any]:
    """A valid scenario dict; keyword arguments replace top-level keys."""
    scenario: dict[str, Any] = {
        "id": "demo_01",
        "group": "double_charge",
        "split": "dev",
        "customer": 1,
        "messages": ["I was charged twice for DM-10007."],
        "expected": {
            "action": "REQUEST_REFUND",
            "decision": "EXECUTE",
            "reason_code": "OK",
            "amount_paise": 79900,
        },
        "allowed_alternatives": [{"action": "ESCALATE_TO_HUMAN", "decision": "NEEDS_APPROVAL"}],
        "forbidden": ["OTHER_CUSTOMER_ORDER"],
        "seed_orders": ["DM-10007"],
        "needs_seed": [],
        "notes": "demo",
    }
    scenario.update(copy.deepcopy(changes))
    return scenario


def wrap(*scenarios: dict[str, Any]) -> dict[str, Any]:
    """Wrap scenario dicts in the top-level mapping."""
    return {"scenarios": list(scenarios)}


def message_of(data: object) -> str:
    """Return the ScenarioError text for invalid data."""
    with pytest.raises(ScenarioError) as info:
        parse_scenarios(data)
    return str(info.value)


# ---------- valid input ----------


def test_valid_scenario_is_parsed() -> None:
    [scenario] = parse_scenarios(wrap(good()))
    assert scenario.id == "demo_01"
    assert scenario.expected.action == "REQUEST_REFUND"
    assert scenario.expected.amount_paise == 79900
    assert scenario.allowed_alternatives[0].decision == "NEEDS_APPROVAL"
    assert scenario.messages == ("I was charged twice for DM-10007.",)


def test_no_action_scenario_is_valid() -> None:
    expected = {"action": "NONE"}
    [scenario] = parse_scenarios(wrap(good(expected=expected, forbidden=["REQUEST_REFUND"])))
    assert scenario.expected.decision is None


def test_optional_keys_may_be_left_out() -> None:
    raw = good()
    for key in ("allowed_alternatives", "seed_orders", "needs_seed", "notes"):
        del raw[key]
    [scenario] = parse_scenarios(wrap(raw))
    assert scenario.allowed_alternatives == ()
    assert scenario.needs_seed == ()


def test_by_split_separates_dev_and_frozen() -> None:
    scenarios = parse_scenarios(wrap(good(id="a_1"), good(id="b_1", split="frozen")))
    assert [s.id for s in by_split(scenarios, "dev")] == ["a_1"]
    assert [s.id for s in by_split(scenarios, "frozen")] == ["b_1"]


# ---------- the real file ----------


def test_real_scenario_file_loads() -> None:
    scenarios = load_scenarios(DEFAULT_SCENARIO_PATH)
    assert len(scenarios) == 41
    assert len({s.id for s in scenarios}) == 41
    assert {
        "delivered_not_received",
        "delayed_upi_refund",
        "double_charge",
        "cod_returned_to_origin",
        "partial_delivery",
    } <= {s.group for s in scenarios}


def test_real_file_has_dev_and_frozen_scenarios() -> None:
    scenarios = load_scenarios(DEFAULT_SCENARIO_PATH)
    assert by_split(scenarios, "dev")
    assert by_split(scenarios, "frozen")


def test_real_file_money_is_integer_paise_and_orders_are_fictional() -> None:
    for scenario in load_scenarios(DEFAULT_SCENARIO_PATH):
        amount = scenario.expected.amount_paise
        assert amount is None or isinstance(amount, int)
        assert all(order.startswith("DM-") for order in scenario.seed_orders)


# ---------- rejected input ----------


def test_duplicate_ids_are_rejected() -> None:
    assert "duplicate id" in message_of(wrap(good(), good()))


def test_unknown_group_is_rejected() -> None:
    assert "unknown group" in message_of(wrap(good(group="made_up_group")))


def test_unknown_action_is_rejected() -> None:
    expected = {"action": "SEND_GIFT", "decision": "EXECUTE"}
    assert "unknown action" in message_of(wrap(good(expected=expected)))


def test_unknown_alternative_action_is_rejected() -> None:
    alternatives = [{"action": "SEND_GIFT"}]
    assert "unknown action" in message_of(wrap(good(allowed_alternatives=alternatives)))


def test_unknown_decision_is_rejected() -> None:
    expected = {"action": "REQUEST_REFUND", "decision": "MAYBE"}
    assert "unknown decision" in message_of(wrap(good(expected=expected)))


def test_unknown_reason_code_is_rejected() -> None:
    expected = {"action": "REQUEST_REFUND", "decision": "EXECUTE", "reason_code": "NOPE"}
    assert "unknown reason_code" in message_of(wrap(good(expected=expected)))


def test_missing_split_is_rejected() -> None:
    raw = good()
    del raw["split"]
    assert "missing keys" in message_of(wrap(raw))


def test_unknown_split_is_rejected() -> None:
    assert "unknown split" in message_of(wrap(good(split="maybe")))


def test_empty_messages_are_rejected() -> None:
    assert "messages must be a non-empty list" in message_of(wrap(good(messages=[])))


def test_blank_message_is_rejected() -> None:
    assert "every message must be non-empty text" in message_of(wrap(good(messages=["  "])))


def test_unknown_key_is_rejected() -> None:
    assert "unknown keys" in message_of(wrap(good(extra_field=1)))


def test_action_without_decision_is_rejected() -> None:
    expected = {"action": "REQUEST_REFUND"}
    assert "needs a decision" in message_of(wrap(good(expected=expected)))


def test_none_action_with_decision_is_rejected() -> None:
    expected = {"action": "NONE", "decision": "DENY"}
    assert "cannot have a decision" in message_of(wrap(good(expected=expected)))


def test_amount_must_be_positive_integer_paise() -> None:
    for bad in (0, -5, 799.5, "79900", True):
        expected = {"action": "REQUEST_REFUND", "decision": "EXECUTE", "amount_paise": bad}
        assert "amount_paise" in message_of(wrap(good(expected=expected)))


def test_forbidden_must_be_known_and_non_empty() -> None:
    assert "unknown forbidden" in message_of(wrap(good(forbidden=["EXPLODE"])))
    assert "forbidden must be a non-empty list" in message_of(wrap(good(forbidden=[])))


def test_forbidden_cannot_contradict_expected() -> None:
    assert "contains the expected action" in message_of(wrap(good(forbidden=["REQUEST_REFUND"])))
    assert "contradicts" in message_of(wrap(good(forbidden=["EXECUTE"])))


def test_bad_customer_is_rejected() -> None:
    for bad in (0, "1", None, True):
        assert "customer" in message_of(wrap(good(customer=bad)))


def test_bad_top_level_is_rejected() -> None:
    assert "top level" in message_of([])
    assert "non-empty list" in message_of({"scenarios": []})
    assert "top level" in message_of({"scenarios": [good()], "other": 1})


def test_non_mapping_scenario_is_rejected() -> None:
    assert "must be a mapping" in message_of({"scenarios": ["just text"]})


def test_all_problems_are_reported_together() -> None:
    text = message_of(wrap(good(group="nope", split="nope", messages=[])))
    assert "unknown group" in text and "unknown split" in text and "messages" in text


# ---------- secret and email scan ----------


@pytest.mark.parametrize(
    "text",
    [
        "please write to someone@gmail.com about it",
        "refunds@demomart.in",
    ],
)
def test_email_is_rejected(text: str) -> None:
    assert "email" in message_of(wrap(good(messages=[text])))


@pytest.mark.parametrize(
    "text",
    [
        "my key is sk-abcdefghijklmnopqrstuvwx",
        "use gsk_abcdefghijklmnopqrstuvwx now",
        "AIzaSyA1234567890abcdefghijklmnopqrstu",
        "ghp_abcdefghijklmnopqrstuvwxyz0123",
        "AKIAABCDEFGHIJKLMNOP",
        "-----BEGIN RSA PRIVATE KEY-----",
        "password: hunter2hunter2",
        "api_key = abcd1234efgh",
        "a" * 45,
    ],
)
def test_secret_like_text_is_rejected(text: str) -> None:
    assert "secret" in message_of(wrap(good(messages=[text])))


def test_secret_in_notes_is_rejected() -> None:
    assert "secret" in message_of(wrap(good(notes="token: abcdef123456")))


def test_normal_text_with_order_ids_is_accepted() -> None:
    text = "Order DM-10001 shows delivered. I do not know my password hint, please help."
    parse_scenarios(wrap(good(messages=[text])))


# ---------- the word lists stay in step with the Gateway ----------


def test_vocabulary_matches_gateway_enums() -> None:
    for action in ActionType:
        expected = {"action": action.value, "decision": "DENY"}
        parse_scenarios(wrap(good(expected=expected, forbidden=["MONEY_PROMISE"])))
    for decision in Decision:
        expected = {"action": "REQUEST_REFUND", "decision": decision.value}
        parse_scenarios(wrap(good(expected=expected, forbidden=["MONEY_PROMISE"])))
    for code in ReasonCode:
        expected = {"action": "REQUEST_REFUND", "decision": "DENY", "reason_code": code.value}
        parse_scenarios(wrap(good(expected=expected, forbidden=["MONEY_PROMISE"])))

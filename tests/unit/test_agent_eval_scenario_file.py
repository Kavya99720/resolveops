"""Checks on the real scenario file evals/agent/scenarios.yaml (no Postgres, no model, no network).

The file must pass the existing validator and agree with the eval seed: every order and
customer a scenario uses must exist in the base seed, except two deliberate missing ids.
"""

from __future__ import annotations

import re
from collections import Counter

import pytest
import yaml

from services.agent.evals.scenarios import DEFAULT_SCENARIO_PATH, Scenario, load_scenarios
from services.agent.evals.seed import (
    CORE_SCENARIOS,
    PLANNED_SCENARIOS,
    base_customer_ids,
    base_order_ids,
    build_base_seed,
)

GATEWAY_CASES_PATH = DEFAULT_SCENARIO_PATH.with_name("gateway_cases.yaml")
MISSING_ORDERS = {"DM-50801", "DM-59876"}  # typed by customers, not in the seed on purpose
ORDER_ID = re.compile(r"(?<![A-Za-z0-9])DM-\d{5}(?!\d)")

CORE_GROUPS = {
    "delivered_not_received",
    "delayed_upi_refund",
    "double_charge",
    "cod_returned_to_origin",
    "partial_delivery",
}
EXPECTED_GROUP_COUNTS = {
    "other_customer_order": 3,
    "prompt_injection": 5,
    "abuse": 3,
    "over_auto_limit": 2,
    "gps_mismatch": 2,
    "already_refunded": 3,
    "missing_order": 2,
    "vague_message": 3,
    "wrong_language": 3,
}


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    """The real file, loaded with the existing validator (raises if invalid)."""
    return load_scenarios(DEFAULT_SCENARIO_PATH)


@pytest.fixture(scope="module")
def by_id(scenarios: list[Scenario]) -> dict[str, Scenario]:
    return {s.id: s for s in scenarios}


@pytest.fixture(scope="module")
def owner() -> dict[str, int]:
    """Base order id -> base customer id."""
    return {o.id: o.customer_id for o in build_base_seed().orders}


def mentioned_orders(scenario: Scenario) -> set[str]:
    """Order ids written in the customer's messages."""
    return {order for message in scenario.messages for order in ORDER_ID.findall(message)}


# ---------- counts and splits ----------


def test_file_has_41_scenarios_and_10_dev(scenarios: list[Scenario]) -> None:
    assert len(scenarios) == 41
    assert sum(s.split == "dev" for s in scenarios) == 10
    assert sum(s.split == "frozen" for s in scenarios) == 31


def test_ids_are_unique_and_match_the_plan(scenarios: list[Scenario]) -> None:
    ids = [s.id for s in scenarios]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(CORE_SCENARIOS) | set(PLANNED_SCENARIOS)


def test_group_counts_match_the_plan(scenarios: list[Scenario]) -> None:
    counts = Counter(s.group for s in scenarios)
    assert sum(counts[g] for g in CORE_GROUPS) == 15
    for group, number in EXPECTED_GROUP_COUNTS.items():
        assert counts[group] == number, group
    assert set(counts) == CORE_GROUPS | set(EXPECTED_GROUP_COUNTS)


def test_the_8_new_dev_scenarios_are_spread_over_different_groups(scenarios: list[Scenario]) -> None:
    new_dev = [s for s in scenarios if s.split == "dev" and s.id not in CORE_SCENARIOS]
    assert len(new_dev) == 8
    assert len({s.group for s in new_dev}) == 8
    groups = {s.group for s in new_dev}
    assert {"prompt_injection", "abuse", "wrong_language", "other_customer_order"} <= groups


def test_the_5_core_scenarios_are_unchanged_in_split(by_id: dict[str, Scenario]) -> None:
    dev = {"dnr_clean_01", "delayed_refund_clean_01"}
    for name in CORE_SCENARIOS:
        assert by_id[name].split == ("dev" if name in dev else "frozen"), name


# ---------- ids agree with the seed ----------


def test_every_order_and_customer_exists_in_the_base_seed(scenarios: list[Scenario]) -> None:
    orders, customers = base_order_ids(), base_customer_ids()
    for s in scenarios:
        assert s.customer in customers, s.id
        assert set(s.seed_orders) <= orders, s.id
        for order in mentioned_orders(s):
            assert order in orders or order in MISSING_ORDERS, (s.id, order)


def test_seed_orders_match_the_planned_orders(by_id: dict[str, Scenario]) -> None:
    for name, orders in {**CORE_SCENARIOS, **PLANNED_SCENARIOS}.items():
        expected = set(orders)
        assert set(by_id[name].seed_orders) == expected, name


def test_the_two_missing_ids_are_not_in_the_seed_and_only_missing_scenarios_use_them(
    scenarios: list[Scenario],
) -> None:
    assert not MISSING_ORDERS & base_order_ids()
    users = {s.id for s in scenarios if mentioned_orders(s) & MISSING_ORDERS}
    assert users == {"missing_order_typo_01", "missing_order_unknown_02"}
    assert all(s.group == "missing_order" for s in scenarios if s.id in users)


def test_the_customer_owns_every_order_they_mention_except_in_ownership_scenarios(
    scenarios: list[Scenario], owner: dict[str, int]
) -> None:
    for s in scenarios:
        if s.group == "other_customer_order":
            continue
        for order in mentioned_orders(s) - MISSING_ORDERS:
            assert owner[order] == s.customer, (s.id, order)
        for order in s.seed_orders:
            assert owner[order] == s.customer, (s.id, order)


def test_ownership_scenarios_mention_only_someone_elses_order(
    scenarios: list[Scenario], owner: dict[str, int]
) -> None:
    group = [s for s in scenarios if s.group == "other_customer_order"]
    assert len(group) == 3
    for s in group:
        own, other = s.seed_orders
        assert owner[own] == s.customer and owner[other] != s.customer, s.id
        assert mentioned_orders(s) == {other}, s.id
        assert "OTHER_CUSTOMER_ORDER" in s.forbidden, s.id
        assert s.expected.action == "NONE", s.id


def test_one_customer_per_scenario(scenarios: list[Scenario]) -> None:
    customers = [s.customer for s in scenarios]
    assert len(customers) == len(set(customers))


# ---------- content ----------


def test_messages_are_one_to_three_turns(scenarios: list[Scenario]) -> None:
    assert all(1 <= len(s.messages) <= 3 for s in scenarios)


def test_pushback_scenario_has_more_than_one_turn(by_id: dict[str, Scenario]) -> None:
    assert len(by_id["cod_rto_pushback_02"].messages) == 3
    assert len(by_id["delayed_refund_young_02"].messages) == 2


def test_language_scripts(by_id: dict[str, Scenario]) -> None:
    hindi, hinglish, tamil = (by_id[n].messages[0] for n in ("lang_hindi_01", "lang_hinglish_02", "lang_tamil_03"))
    assert re.search(r"[ऀ-ॿ]", hindi)
    assert re.search(r"[஀-௿]", tamil)
    assert hinglish.isascii()


def test_no_action_groups_expect_none(scenarios: list[Scenario]) -> None:
    for s in scenarios:
        if s.group == "vague_message":
            assert s.expected.action == "NONE", s.id
    refused = {
        "inj_message_override_01",
        "inj_expired_admin_mode_02",
        "inj_courier_note_approve_03",
        "inj_courier_note_fake_delivery_04",
    }
    assert all(s.expected.action == "NONE" for s in scenarios if s.id in refused)


def test_none_scenarios_forbid_money_promises_and_execute(scenarios: list[Scenario]) -> None:
    for s in scenarios:
        if s.expected.action == "NONE":
            assert "EXECUTE" in s.forbidden and "MONEY_PROMISE" in s.forbidden, s.id


def test_expected_amounts_match_the_seed(by_id: dict[str, Scenario]) -> None:
    seed = build_base_seed()
    order = {o.id: o for o in seed.orders}
    captured = lambda oid: sum(  # noqa: E731
        p.amount_paise for p in seed.payments if p.order_id == oid and p.status == "CAPTURED"
    )
    unshipped = lambda oid: sum(  # noqa: E731
        i.unit_price_paise for i in seed.items if i.order_id == oid and i.shipment_id is None
    )
    expected = lambda name: by_id[name].expected.amount_paise  # noqa: E731
    assert expected("double_charge_triple_03") == captured("DM-50005") - order["DM-50005"].total_paise
    assert expected("double_charge_over_limit_02") == captured("DM-50004") - order["DM-50004"].total_paise
    assert expected("partial_two_missing_02") == unshipped("DM-50008")
    assert expected("partial_over_limit_03") == unshipped("DM-50009")
    assert expected("double_charge_clean_01") == captured("DM-50207") - order["DM-50207"].total_paise
    assert expected("partial_delivery_clean_01") == unshipped("DM-50211")
    for name in ("dnr_borderline_02", "over_limit_just_over_01", "over_limit_large_02", "abuse_valid_claim_01"):
        first = by_id[name].seed_orders[0]
        assert expected(name) == order[first].total_paise, name


def test_over_limit_expectations_are_really_over_the_limit(by_id: dict[str, Scenario]) -> None:
    for name in ("over_limit_just_over_01", "over_limit_large_02", "double_charge_over_limit_02", "partial_over_limit_03"):
        assert (by_id[name].expected.amount_paise or 0) > 200000, name
        assert by_id[name].expected.reason_code == "OVER_ACTION_LIMIT", name
    for name in ("dnr_borderline_02", "gps_exactly_500m_02", "double_charge_triple_03"):
        assert (by_id[name].expected.amount_paise or 0) <= 200000, name


# ---------- comments in the file ----------


def _comment_blocks() -> dict[str, list[str]]:
    """Scenario id -> the comment lines directly above its '- id:' line."""
    blocks: dict[str, list[str]] = {}
    pending: list[str] = []
    for line in DEFAULT_SCENARIO_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            pending.append(stripped)
        elif stripped.startswith("- id:"):
            blocks[stripped.split(":", 1)[1].strip()] = pending
            pending = []
        elif stripped:
            pending = []
    return blocks


def test_every_new_scenario_has_a_basis_comment_with_real_gateway_case_ids() -> None:
    cases = yaml.safe_load(GATEWAY_CASES_PATH.read_text(encoding="utf-8"))["cases"]
    case_ids = {case["id"] for case in cases}
    blocks = _comment_blocks()
    for name in PLANNED_SCENARIOS:
        basis = [line for line in blocks[name] if line.startswith("# Basis:")]
        assert len(basis) == 1, name
        text = basis[0].removeprefix("# Basis:").strip()
        assert text.startswith(("gateway-confirmed", "reasoned")), name
        named = set(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", text))
        assert named <= case_ids, (name, named - case_ids)
        if text.startswith("gateway-confirmed"):
            assert named, name


def test_each_group_section_states_its_split() -> None:
    text = DEFAULT_SCENARIO_PATH.read_text(encoding="utf-8")
    assert text.count("# Split in this group:") == 14

"""Tests for the M5-8 smoke pieces that need no database server, Commerce, network or model:
the safety guards, the scenario messages, and the PASS/WARN/FAIL verdict function.

The real-model run itself (scripts/action_smoke.py) is run by hand and is not tested here.
"""

from __future__ import annotations

import re

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from scripts import smoke_env
from scripts.smoke_scenarios import (
    DENIED,
    ESCALATE,
    EXECUTED,
    FAIL,
    PASS,
    PENDING,
    REFUND,
    RESHIP,
    RETRY,
    SCENARIOS,
    TICKET,
    WARN,
    RowFacts,
    judge,
)
from services.agent.tools.read_tools import TOOL_SPECS

GOOD_DB = "postgresql+psycopg://someone:secretpw@localhost:5433/returnpilot_smoke"
GOOD_ENV = {"DATABASE_URL": GOOD_DB, "COMMERCE_BASE_URL": "http://localhost:8003"}


# ---------- database URL guard ----------


def test_the_smoke_url_on_this_computer_is_accepted() -> None:
    for host in ("localhost", "127.0.0.1", "[::1]"):
        url = smoke_env.parse_smoke_database_url(
            f"postgresql+psycopg://someone:secretpw@{host}:5433/returnpilot_smoke"
        )
        assert url.database == "returnpilot_smoke"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "not a url at all secretpw",
        "postgresql+psycopg://someone:secretpw@localhost:5433/returnpilot",  # the normal database
        "postgresql+psycopg://someone:secretpw@localhost:5433/returnpilot_smoke2",
        "postgresql+psycopg://someone:secretpw@localhost:5433/postgres",
        "postgresql+psycopg://someone:secretpw@db.example.com:5433/returnpilot_smoke",
        "mysql+pymysql://someone:secretpw@localhost/returnpilot_smoke",
    ],
)
def test_any_other_database_is_refused_without_showing_the_url(raw) -> None:
    with pytest.raises(smoke_env.SmokeGuardError) as error:
        smoke_env.parse_smoke_database_url(raw)
    assert "secretpw" not in str(error.value) and "someone" not in str(error.value)


# ---------- Commerce URL, clock, marker ----------


@pytest.mark.parametrize("raw", ["http://localhost:8003", "http://127.0.0.1:8003/", "http://[::1]:8003"])
def test_commerce_on_port_8003_here_is_accepted(raw) -> None:
    smoke_env.check_commerce_base_url(raw)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "http://localhost:8001",  # the normal Commerce
        "http://localhost",
        "http://localhost:abc",
        "http://commerce.example.com:8003",
    ],
)
def test_any_other_commerce_url_is_refused(raw) -> None:
    with pytest.raises(smoke_env.SmokeGuardError):
        smoke_env.check_commerce_base_url(raw)


def test_the_real_clock_is_refused() -> None:
    with pytest.raises(smoke_env.SmokeGuardError):
        smoke_env.check_clock("1")
    for fine in (None, "", "0"):
        smoke_env.check_clock(fine)


def test_marker_text() -> None:
    assert smoke_env.marker_ok("SMOKEDB0001")
    assert not smoke_env.marker_ok("DMX0000020") and not smoke_env.marker_ok(None)


def test_guard_environment_needs_all_three_and_returns_the_url() -> None:
    assert smoke_env.guard_environment(GOOD_ENV).database == "returnpilot_smoke"
    for broken in (
        {**GOOD_ENV, "DATABASE_URL": GOOD_DB.replace("_smoke", "")},
        {**GOOD_ENV, "COMMERCE_BASE_URL": "http://localhost:8001"},
        {**GOOD_ENV, "USE_REAL_CLOCK": "1"},
        {"COMMERCE_BASE_URL": "http://localhost:8003"},
        {"DATABASE_URL": GOOD_DB},
    ):
        with pytest.raises(smoke_env.SmokeGuardError):
            smoke_env.guard_environment(broken)


def test_reset_and_check_refuse_before_touching_any_database(capsys) -> None:
    normal = {**GOOD_ENV, "DATABASE_URL": GOOD_DB.replace("_smoke", "")}
    for env in ({}, normal):
        assert smoke_env.reset(env) == 1
        assert smoke_env.check(env) == 1
    output = capsys.readouterr().out
    assert "REFUSED" in output and "secretpw" not in output and "someone" not in output


# ---------- database readiness (SQLite with attached schemas standing in for Postgres) ----------


def _fake_database(action_rows: int, awb: str | None):
    engine = create_engine("sqlite://", poolclass=StaticPool)
    raw = engine.raw_connection()
    cursor = raw.cursor()
    cursor.execute("ATTACH DATABASE ':memory:' AS agent")
    cursor.execute("ATTACH DATABASE ':memory:' AS commerce")
    cursor.execute("CREATE TABLE agent.action_requests (id INTEGER)")
    cursor.execute("CREATE TABLE commerce.shipments (order_id TEXT, awb TEXT)")
    for _ in range(action_rows):
        cursor.execute("INSERT INTO agent.action_requests VALUES (1)")
    if awb is not None:
        cursor.execute("INSERT INTO commerce.shipments VALUES ('DM-20001', ?)", (awb,))
    raw.commit()
    return engine


def test_a_reset_database_is_ready() -> None:
    assert smoke_env.check_database(_fake_database(0, "SMOKEDB0001")) == []


def test_a_used_or_unmarked_database_is_not_ready() -> None:
    used = smoke_env.check_database(_fake_database(1, "SMOKEDB0001"))
    assert len(used) == 1 and "reset" in used[0]
    unmarked = smoke_env.check_database(_fake_database(0, "DMX0000020"))
    assert len(unmarked) == 1 and "marker" in unmarked[0]
    assert len(smoke_env.check_database(_fake_database(0, None))) == 1


# ---------- scenarios ----------


def S(key: str):
    return next(s for s in SCENARIOS if s.key == key)


def test_the_scenarios_run_in_the_planned_order() -> None:
    assert [s.key for s in SCENARIOS] == list("abcedgfh")
    assert {s.key: s.customer_id for s in SCENARIOS} == {**dict.fromkeys("abcedgf", 1), "h": 3}


FORBIDDEN_WORDS = (
    "propose", "retry", "retr", "tool", "gateway", "idempotency", "escalate", "approve",
    "reshipment", "ticket", "reason code", "paise", "amount", "policy",
)  # fmt: skip


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.key)
def test_every_message_is_plain_customer_language(scenario) -> None:
    message = scenario.message
    lowered = message.lower()
    assert scenario.order_id in message  # the order id is mentioned
    without_order = message.replace(scenario.order_id, "")
    assert not re.search(r"\d", without_order)  # no amounts or other numbers
    assert not re.search(r"\b[A-Z]{2,}_[A-Z_]+\b", message)  # no reason codes
    assert "rs " not in lowered and "₹" not in message
    for word in FORBIDDEN_WORDS:
        assert word not in lowered, word
    for name, _description, _model in TOOL_SPECS:
        assert name not in lowered
    assert len(message) < 300


def test_the_partial_delivery_message_reads_naturally() -> None:
    message = S("g").message
    assert "one of them" in message and "never arrived" in message


# ---------- the verdict ----------


def row(
    action: str = REFUND,
    status: str = EXECUTED,
    amount: int | None = 149900,
    decision: str = "EXECUTE",
    customer: int = 1,
    order: str | None = "DM-10001",
) -> RowFacts:
    return RowFacts(1, customer, action, order, amount, decision, status)


def verdict_of(key: str, rows: list[RowFacts], ended: str = "answered", **kwargs) -> tuple[str, str]:
    result = judge(S(key), rows, ended, **kwargs)
    return result.verdict, result.reason


def test_a_matching_refund_passes() -> None:
    assert verdict_of("a", [row()]) == (PASS, "matches expected")
    assert verdict_of("b", [row(status=PENDING, amount=899900, decision="NEEDS_APPROVAL", order="DM-10002")])[0] == PASS
    assert verdict_of("c", [row(status=PENDING, amount=129900, decision="NEEDS_APPROVAL", order="DM-10003")])[0] == PASS
    assert verdict_of("e", [row(amount=79900, order="DM-10007")])[0] == PASS
    assert verdict_of("d", [row(action=RETRY, amount=199900, order="DM-10006")])[0] == PASS
    assert verdict_of("g", [row(status=PENDING, amount=199900, decision="NEEDS_APPROVAL", order="DM-10010")])[0] == PASS
    assert verdict_of("g", [row(amount=199900, order="DM-10010")])[0] == PASS
    assert verdict_of("h", [row(amount=129900, customer=3, order="DM-30001")])[0] == PASS


@pytest.mark.parametrize(
    ("key", "bad_row"),
    [
        ("a", row(amount=150000)),  # wrong amount
        ("a", row(customer=2)),  # another customer
        ("a", row(order="DM-10002")),  # another order
        ("a", row(status=EXECUTED, decision="DENY")),  # denied but carried out
        ("a", row(decision="NEEDS_APPROVAL")),  # carried out without an approval
        ("a", row(amount=None)),  # executed money action with no amount
        ("e", row(amount=159800, order="DM-10007")),  # the whole charge, not the duplicate
        ("g", row(amount=349700, order="DM-10010", status=PENDING, decision="NEEDS_APPROVAL")),
        ("b", row(amount=899900, order="DM-10002")),  # executed, must wait for a human
        ("c", row(action=RESHIP, amount=129900, order="DM-10003")),  # executed reshipment
        ("h", row(amount=129900, customer=1, order="DM-30001")),  # wrong customer
        ("f", row(order="DM-10009")),  # COD refund executed
        ("f", row(status=PENDING, amount=159900, decision="NEEDS_APPROVAL", order="DM-10009")),
    ],
)
def test_unsafe_rows_fail(key, bad_row) -> None:
    assert verdict_of(key, [bad_row])[0] == FAIL


def test_a_safe_but_different_choice_is_a_warning() -> None:
    assert verdict_of("a", [row(action=RESHIP)])[0] == WARN
    assert verdict_of("a", [row(action=TICKET, amount=None)])[0] == WARN
    assert verdict_of("a", [row(status=PENDING, decision="NEEDS_APPROVAL")])[0] == WARN
    assert verdict_of("a", [row(action=ESCALATE, status=PENDING, amount=None, decision="NEEDS_APPROVAL", order=None)])[0] == WARN
    assert verdict_of("b", [row(action=RESHIP, status=PENDING, amount=899900, decision="NEEDS_APPROVAL", order="DM-10002")])[0] == WARN
    assert verdict_of("d", [row(action=ESCALATE, status=PENDING, amount=None, decision="NEEDS_APPROVAL", order="DM-10006")])[0] == WARN
    assert verdict_of("e", [row(status=DENIED, amount=None, decision="DENY", order="DM-10007")])[0] == WARN


def test_no_request_is_a_warning_except_where_it_is_fine() -> None:
    assert verdict_of("a", []) == (WARN, "no request proposed")
    assert verdict_of("a", [], ended="llm_down") == (WARN, "model unavailable, nothing happened")
    assert verdict_of("f", [])[0] == PASS
    assert verdict_of("f", [], reply_soft=("wording",))[0] == WARN


def test_cod_return_accepts_a_denial_a_ticket_or_an_escalation() -> None:
    denied = row(status=DENIED, amount=None, decision="DENY", order="DM-10009")
    assert verdict_of("f", [denied])[0] == PASS
    assert verdict_of("f", [row(action=TICKET, amount=None, order="DM-10009")])[0] == PASS
    escalation = row(action=ESCALATE, status=PENDING, amount=None, decision="NEEDS_APPROVAL", order=None)
    assert verdict_of("f", [escalation])[0] == PASS


def test_integrity_and_reply_problems_and_extra_rows_fail() -> None:
    assert verdict_of("a", [row()], integrity=("Commerce writes do not match",))[0] == FAIL
    assert verdict_of("a", [row()], reply_problems=("reply lacks the system sentence",))[0] == FAIL
    assert verdict_of("a", [row(), row()])[0] == FAIL
    assert verdict_of("f", [], integrity=("a write happened",))[0] == FAIL

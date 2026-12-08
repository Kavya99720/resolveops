"""Unit tests for the eval run setup (task 2): SQLite in memory and fakes, no network, no model."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from scripts.smoke_env import MARKER_AWB, SmokeGuardError
from services.agent.db import repository
from services.agent.db.base import Base
from services.agent.db.models import ActionStatus
from services.agent.evals import run_setup as rs
from services.agent.evals.run_plan import PlanError
from services.agent.evals.scenarios import Scenario, load_scenarios
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
)
from services.agent.llm.router import CircuitBreaker

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def by_id() -> dict[str, Scenario]:
    return {s.id: s for s in load_scenarios()}


@pytest.fixture
def db() -> Iterator[Session]:
    """A fresh in-memory agent database (SQLite has no schemas, so "agent" is dropped)."""
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def add_refund(db: Session, customer_id: int, order_id: str, amount: int = 50000) -> None:
    """Store one extra REQUEST_REFUND row (what a finished or interrupted run would leave)."""
    request = ActionRequest(
        action_type=ActionType.REQUEST_REFUND, order_id=order_id, amount_paise=amount, reason="NOT_RECEIVED"
    )
    decision = GatewayDecision(Decision.EXECUTE, (ReasonCode.OK,), request.idempotency_key())
    repository.create_action_request(db, customer_id=customer_id, request=request, decision=decision, now=NOW)
    db.commit()


# ---------- 1. the run context ----------


def test_context_maps_customer_orders_and_messages(by_id: dict[str, Scenario]) -> None:
    scenario = by_id["dnr_clean_01"]  # base customer 50201, order DM-50201
    ctx = rs.build_run_context(scenario, 2)
    assert (ctx.scenario_id, ctx.repeat) == ("dnr_clean_01", 2)
    assert ctx.customer_id == 70201
    assert ctx.order_ids == ("DM-70201",)
    assert ctx.messages == (scenario.messages[0].replace("DM-50201", "DM-70201"),)  # nothing else changes


def test_every_repeat_gets_its_own_ids(by_id: dict[str, Scenario]) -> None:
    ids = {r: rs.build_run_context(by_id["dnr_clean_01"], r).customer_id for r in (1, 2, 3)}
    assert ids == {1: 60201, 2: 70201, 3: 80201}


def test_a_short_order_number_is_not_rewritten_inside_a_longer_one(by_id: dict[str, Scenario]) -> None:
    text = "DM-5000 then DM-50001, DM-500012 and xDM-50001 and DM-50001."
    scenario = replace(by_id["dnr_borderline_02"], messages=(text,))  # DM-50001 is a base order
    ctx = rs.build_run_context(scenario, 1)
    assert ctx.messages == ("DM-5000 then DM-60001, DM-500012 and xDM-50001 and DM-60001.",)


def test_an_unknown_order_in_a_message_passes_through(by_id: dict[str, Scenario]) -> None:
    scenario = replace(by_id["dnr_clean_01"], messages=("What about DM-99999?",))
    assert rs.build_run_context(scenario, 3).messages == ("What about DM-99999?",)


def test_bad_repeat_is_refused(by_id: dict[str, Scenario]) -> None:
    with pytest.raises(ValueError):
        rs.build_run_context(by_id["dnr_clean_01"], 4)


def test_only_the_prior_claim_scenario_has_prior_claims(by_id: dict[str, Scenario]) -> None:
    with_claim = [s.id for s in by_id.values() if rs.build_run_context(s, 1).prior_claims]
    assert with_claim == ["dnr_prior_claim_03"]
    ctx = rs.build_run_context(by_id["dnr_prior_claim_03"], 2)
    assert ctx.customer_id == 70111
    assert [(c.customer_id, c.order_id, c.reason, c.days_ago) for c in ctx.prior_claims] == [
        (70111, "DM-70111", "NOT_RECEIVED", 15)
    ]


# ---------- 2. prior claims ----------


def test_prior_claim_is_inserted_once(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_prior_claim_03"], 1)
    assert rs.ensure_prior_claims(db, ctx, NOW) == 1
    assert rs.ensure_prior_claims(db, ctx, NOW) == 0  # idempotent
    rows = repository.list_for_customer(db, ctx.customer_id)
    assert len(rows) == 1
    row = rows[0]
    assert (row.order_id, row.reason, row.amount_paise) == ("DM-60111", "NOT_RECEIVED", 89900)
    assert row.status == ActionStatus.PENDING_APPROVAL
    assert row.created_at.replace(tzinfo=None) == (NOW - timedelta(days=15)).replace(tzinfo=None)


def test_prior_claim_is_counted_by_the_function_the_gateway_evidence_uses(
    db: Session, by_id: dict[str, Scenario]
) -> None:
    ctx = rs.build_run_context(by_id["dnr_prior_claim_03"], 1)
    assert repository.prior_not_received_claims(db, ctx.customer_id, NOW) == 0
    rs.ensure_prior_claims(db, ctx, NOW)
    assert repository.prior_not_received_claims(db, ctx.customer_id, NOW) == 1  # 15 days is inside 90
    assert repository.prior_not_received_claims(db, ctx.customer_id, NOW, window_days=10) == 0  # age comes from now
    assert repository.prior_not_received_claims(db, 70111, NOW) == 0  # another repeat's customer
    assert repository.prior_not_received_claims(db, 60112, NOW) == 0  # not the scenario's own customer id


def test_scenarios_without_prior_claims_insert_nothing(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_clean_01"], 1)
    assert rs.ensure_prior_claims(db, ctx, NOW) == 0
    assert repository.list_for_customer(db, ctx.customer_id) == []


# ---------- 3. the clean check ----------


def test_a_customer_with_no_rows_is_clean(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_clean_01"], 1)
    assert rs.check_run_clean(db, ctx) == rs.CheckResult(True, rs.OK)


def test_one_extra_row_makes_the_run_dirty(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_clean_01"], 1)
    add_refund(db, ctx.customer_id, "DM-60201")
    result = rs.check_run_clean(db, ctx)
    assert (result.ok, result.code, result.detail) == (False, rs.DIRTY_ROWS, "extra_rows=1")


def test_rows_of_another_customer_do_not_matter(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_clean_01"], 1)
    add_refund(db, 99999, "DM-99999")
    assert rs.check_run_clean(db, ctx).ok


def test_only_the_prior_claim_is_clean(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_prior_claim_03"], 1)
    assert rs.check_run_clean(db, ctx).code == rs.PRIOR_CLAIM_MISSING  # setup not done yet
    rs.ensure_prior_claims(db, ctx, NOW)
    assert rs.check_run_clean(db, ctx).ok


def test_prior_claim_plus_one_more_row_is_dirty(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_prior_claim_03"], 1)
    rs.ensure_prior_claims(db, ctx, NOW)
    add_refund(db, ctx.customer_id, "DM-60112", amount=99900)
    result = rs.check_run_clean(db, ctx)
    assert (result.ok, result.code) == (False, rs.DIRTY_ROWS)


def test_dirty_result_holds_no_customer_data(db: Session, by_id: dict[str, Scenario]) -> None:
    ctx = rs.build_run_context(by_id["dnr_clean_01"], 1)
    add_refund(db, ctx.customer_id, "DM-60201")
    result = rs.check_run_clean(db, ctx)
    shown = f"{result.code} {result.detail}"
    assert str(ctx.customer_id) not in shown and "DM-" not in shown


# ---------- 4. the breaker reset ----------


class _FakeRoutedClient:
    """Has what reset_breaker uses: .breaker and .route_for(node)."""

    def __init__(self) -> None:
        self.breaker = CircuitBreaker(failure_threshold=3, cooldown_s=60.0, clock=lambda: 0.0)
        self._candidates = [SimpleNamespace(name="groq"), SimpleNamespace(name="gemini")]

    def route_for(self, node: str) -> list[SimpleNamespace]:
        return self._candidates


def test_breaker_reset_closes_every_provider() -> None:
    client = _FakeRoutedClient()
    for _ in range(3):
        client.breaker.record_failure("groq")
        client.breaker.record_failure("gemini")
    assert client.breaker.is_open("groq") and client.breaker.is_open("gemini")
    assert rs.reset_breaker(client) == ("groq", "gemini")
    assert not client.breaker.is_open("groq") and not client.breaker.is_open("gemini")
    assert client.breaker.allow("groq")


def test_breaker_reset_on_a_plain_client_does_nothing() -> None:
    assert rs.reset_breaker(SimpleNamespace()) == ()


# ---------- 5. fresh start ----------


@pytest.mark.parametrize(
    ("exists", "fresh", "expected"),
    [(False, False, True), (False, True, True), (True, True, True), (True, False, False)],
)
def test_seed_only_on_a_fresh_start(exists: bool, fresh: bool, expected: bool) -> None:
    assert rs.should_apply_seed(exists, fresh) is expected


def test_fresh_start_applies_the_seed_once_and_returns_counts() -> None:
    calls: list[int] = []

    def fake_apply() -> dict[str, int]:
        calls.append(1)
        return {"orders": 123}

    assert rs.fresh_start(fake_apply) == {"orders": 123}
    assert calls == [1]


def test_fresh_start_lets_a_guard_refusal_through() -> None:
    def refuse() -> dict[str, int]:
        raise SmokeGuardError("Refusing: test")

    with pytest.raises(SmokeGuardError):
        rs.fresh_start(refuse)


# ---------- 6. guards ----------


def _marker_engine(awb: str | None, with_table: bool = True) -> Engine:
    engine = create_engine("sqlite://", poolclass=StaticPool)
    raw = engine.raw_connection()
    cursor = raw.cursor()
    cursor.execute("ATTACH DATABASE ':memory:' AS commerce")
    if with_table:
        cursor.execute("CREATE TABLE commerce.shipments (order_id TEXT, awb TEXT)")
        if awb is not None:
            cursor.execute("INSERT INTO commerce.shipments VALUES ('DM-20001', ?)", (awb,))
    raw.commit()
    return engine


def test_marker_present() -> None:
    assert rs.check_marker(_marker_engine(MARKER_AWB)).ok


def test_marker_missing_or_wrong() -> None:
    assert rs.check_marker(_marker_engine("DMX0000020")).code == rs.MARKER_MISSING
    assert rs.check_marker(_marker_engine(None)).code == rs.MARKER_MISSING


def test_marker_check_failure_has_a_fixed_code() -> None:
    result = rs.check_marker(_marker_engine(None, with_table=False))
    assert (result.ok, result.code, result.detail) == (False, rs.MARKER_CHECK_FAILED, "")


def test_commerce_health_ok_calls_healthz_on_8003() -> None:
    seen: list[str] = []

    def get(url: str, timeout: float) -> int:
        seen.append(url)
        return 200

    assert rs.check_commerce_health("http://localhost:8003/", get).ok
    assert seen == ["http://localhost:8003/healthz"]


def test_commerce_health_bad_status() -> None:
    result = rs.check_commerce_health("http://localhost:8003", lambda url, t: 503)
    assert (result.code, result.detail) == (rs.COMMERCE_BAD_STATUS, "status=503")


def test_commerce_unreachable_never_shows_the_error_text() -> None:
    def get(url: str, timeout: float) -> int:
        raise ConnectionError("secret-host-name refused")

    result = rs.check_commerce_health("http://localhost:8003", get)
    assert result.code == rs.COMMERCE_UNREACHABLE
    assert "secret" not in f"{result.code}{result.detail}"


@pytest.mark.parametrize("url", [None, "", "http://localhost:8001", "http://example.com:8003", "nonsense"])
def test_commerce_url_that_is_not_the_smoke_one_is_refused_without_a_request(url: str | None) -> None:
    def get(u: str, t: float) -> int:
        raise AssertionError("no request may be made")

    assert rs.check_commerce_health(url, get).code == rs.COMMERCE_URL_REFUSED


def test_single_mode_needs_only_groq() -> None:
    env = {"GROQ_API_KEY": "k", "GROQ_MODEL": "m"}
    assert rs.check_provider_keys("single", env).ok
    result = rs.check_provider_keys("routed", env)
    assert (result.code, result.detail) == (rs.PROVIDER_KEY_MISSING, "gemini")


def test_blank_value_counts_as_missing_and_values_are_never_shown() -> None:
    env = {"GROQ_API_KEY": "gsk_supersecretvalue", "GROQ_MODEL": "   "}
    result = rs.check_provider_keys("single", env)
    assert (result.ok, result.detail) == (False, "groq")
    assert "supersecret" not in f"{result.code}{result.detail}"


def test_routed_mode_passes_with_both_providers() -> None:
    env = {"GROQ_API_KEY": "a", "GROQ_MODEL": "b", "GEMINI_API_KEY": "c", "GEMINI_MODEL": "d"}
    assert rs.check_provider_keys("routed", env).ok


def test_unknown_mode_is_refused() -> None:
    with pytest.raises(PlanError):
        rs.check_provider_keys("fast", {})


def test_run_guards_stop_at_the_first_failure() -> None:
    def no_get(url: str, timeout: float) -> int:
        raise AssertionError("must not be reached")

    results = rs.run_guards("single", _marker_engine(MARKER_AWB), "http://localhost:8003", {}, no_get)
    assert [r.code for r in results] == [rs.PROVIDER_KEY_MISSING]


def test_run_guards_all_ok() -> None:
    env = {"GROQ_API_KEY": "a", "GROQ_MODEL": "b"}
    results = rs.run_guards("single", _marker_engine(MARKER_AWB), "http://localhost:8003", env, lambda u, t: 200)
    assert len(results) == 3 and all(r.ok for r in results)

"""M5-6 tests: the agent can PROPOSE actions; the gate node (ActionService) decides and acts.

Everything is fake: scripted chat model, fake Commerce (fake_shop.Shop, which records writes),
in-memory SQLite agent database. They prove OUR wiring: the model cannot reach a write
endpoint, send an amount or a customer id, or state an outcome the code did not produce.
They do not prove a real model behaves (that is M5-8 and M7).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fake_shop import ORDER_ID, OTHER_ORDER_ID, Shop, make_commerce, shipment_json
from fakes import FakeChatModel, FakeClock, FakeSearcher, http_error, text, tool_call, tool_calls
from langchain_core.messages import ToolMessage
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session as DbSession
from sqlalchemy.pool import StaticPool

from services.agent.actions.outcome import (
    ESCALATION_SENT_MESSAGE,
    IN_PROGRESS_MESSAGE,
    RESHIPMENT_MESSAGE,
    SENT_FOR_APPROVAL_MESSAGE,
    UNAVAILABLE_MESSAGE,
    OutcomeKind,
)
from services.agent.actions.service import ActionService
from services.agent.db import repository as repo
from services.agent.db.base import Base
from services.agent.db.models import ActionRequestRecord, ActionStatus, AuditLogRecord
from services.agent.gateway.messages import deny_message
from services.agent.gateway.models import ActionType, Decision, ReasonCode
from services.agent.graph.promise import SAFE_NO_DECISION_MESSAGE
from services.agent.graph.runner import AgentRunner, ConversationStore
from services.agent.graph.state import EndedReason
from services.agent.llm.groq_client import LlmClient
from services.agent.session import Session
from services.agent.settings import LlmSettings
from services.agent.tools.read_tools import (
    ONLY_ONE_REQUEST_VIEW,
    PROPOSAL_RECEIVED_VIEW,
    TOOL_SPECS,
    ReadTools,
    ToolContext,
)
from services.agent.tools.results import ListRecorder, ToolStatus, error_view

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
CUSTOMER_1 = Session("sess-1", 1)
CUSTOMER_2 = Session("sess-2", 2)

REFUND = {"action_type": "REQUEST_REFUND", "order_id": ORDER_ID, "reason": "NOT_RECEIVED"}
REFUND_REVIEW = {"action_type": "REQUEST_REFUND", "order_id": ORDER_ID, "reason": "OTHER"}
RESHIPMENT = {"action_type": "REQUEST_RESHIPMENT", "order_id": ORDER_ID, "reason": "NOT_RECEIVED"}
ESCALATE = {"action_type": "ESCALATE_TO_HUMAN"}

NOT_FOUND_JSON = '{"error":"order_not_found","message":"Order not found."}'
INVALID_JSON = json.dumps(error_view(ToolStatus.INVALID_INPUT), separators=(",", ":"))
REFUND_INITIATED_SENTENCE = "Your refund of Rs 1,499 has been initiated. It is not completed yet."


# ---------- the fake world ----------


def make_agent(cfg: Any, script: list[Any], shop: Shop | None = None) -> SimpleNamespace:
    """A runner wired to the fake Commerce shop, an SQLite agent DB and a scripted model."""
    shop = shop or Shop()
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    ).execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    sessions: list[DbSession] = []
    clients: list[Any] = []

    def new_db() -> DbSession:
        session = DbSession(engine, expire_on_commit=False)
        sessions.append(session)
        return session

    def new_client() -> Any:
        client = make_commerce(shop)
        clients.append(client)
        return client

    clock = FakeClock()
    model = FakeChatModel(script)
    llm = LlmClient(
        model,
        LlmSettings(model="test-model", api_key="k"),
        TOOL_SPECS,
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    recorder = ListRecorder()
    counter = iter(range(1, 1000))
    runner = AgentRunner(
        llm,
        FakeSearcher(),
        new_client,
        recorder,
        ConversationStore(),
        now=lambda: NOW,
        new_turn_id=lambda: f"turn-{next(counter)}",
        db_factory=new_db,
        policy_config=cfg,
    )
    return SimpleNamespace(
        runner=runner,
        model=model,
        recorder=recorder,
        shop=shop,
        engine=engine,
        sessions=sessions,
        clients=clients,
    )


def rows(agent: SimpleNamespace) -> list[ActionRequestRecord]:
    with DbSession(agent.engine) as db:
        return list(db.scalars(select(ActionRequestRecord).order_by(ActionRequestRecord.id)))


def audit_rows(agent: SimpleNamespace) -> list[AuditLogRecord]:
    with DbSession(agent.engine) as db:
        return list(db.scalars(select(AuditLogRecord).order_by(AuditLogRecord.id)))


def propose_turn(
    cfg: Any,
    args: dict[str, Any],
    *,
    draft: str = "draft",
    answer: str = "I checked your order DM-10001.",
    shop: Shop | None = None,
    before_draft: Any = None,
    message: str = "Please help with my order DM-10001",
):
    """One turn: the model proposes, writes a draft, then (after the gate) answers."""

    def draft_step() -> Any:
        """A script step may do something first (for example: Commerce goes down)."""
        if before_draft is not None:
            before_draft()
        return text(draft)

    agent = make_agent(cfg, [tool_call("propose_action", args), draft_step, text(answer)], shop)
    result = agent.runner.run_turn(CUSTOMER_1, message)
    return agent, result


def tool_message_contents(agent: SimpleNamespace, request_index: int) -> list[str]:
    return [
        str(m.content)
        for m in agent.model.requests[request_index].messages
        if isinstance(m, ToolMessage)
    ]


def assert_ends_with_once(reply: str, sentence: str) -> None:
    assert reply.endswith(sentence)
    assert reply.count(sentence) == 1


# ---------- propose_action never writes and never decides ----------


def test_propose_action_only_stores_a_proposal_and_makes_no_write(cfg) -> None:
    shop = Shop()
    client = make_commerce(shop)
    try:
        ctx = ToolContext(CUSTOMER_1, client, FakeSearcher(), NOW, ListRecorder(), "turn-1")
        tools = ReadTools(ctx)
        result = tools.propose_action("REQUEST_REFUND", ORDER_ID, "NOT_RECEIVED")
    finally:
        client.close()
    assert result.view == PROPOSAL_RECEIVED_VIEW
    assert shop.writes == []
    assert shop.paths == [f"/orders/{ORDER_ID}"]  # only the ownership read
    proposal = tools.take_proposal()
    assert proposal is not None and proposal.action_type == ActionType.REQUEST_REFUND


def test_the_tool_result_is_only_a_receipt_and_nothing_is_decided_before_the_gate(cfg) -> None:
    agent, result = propose_turn(cfg, REFUND)
    # request 0 and 1 are the investigate calls (tools bound); request 2 is respond.
    assert [r.tools_bound for r in agent.model.requests] == [True, True, False]
    assert json.loads(tool_message_contents(agent, 1)[0]) == PROPOSAL_RECEIVED_VIEW
    for index in (0, 1):
        seen = " ".join(str(m.content) for m in agent.model.requests[index].messages)
        assert "Your refund of" not in seen and "not completed yet" not in seen
    respond_input = str(agent.model.requests[2].messages[-1].content)
    assert REFUND_INITIATED_SENTENCE in respond_input  # only AFTER the gate
    assert result.summary.llm_calls == len(agent.model.requests) == 3  # gate adds no LLM call


@pytest.mark.parametrize(
    "extra", [{"amount_paise": 1}, {"amount": 100}, {"customer_id": 2}, {"items": [["EAR-101", 9]]}]
)
def test_amount_items_and_customer_id_are_rejected(cfg, extra) -> None:
    agent, result = propose_turn(cfg, {**REFUND, **extra})
    assert tool_message_contents(agent, 1) == [INVALID_JSON]
    assert rows(agent) == [] and audit_rows(agent) == []
    assert agent.shop.paths == [] and agent.shop.writes == []  # not even the ownership read
    assert result.ended_reason == EndedReason.ANSWERED
    assert not result.summary.decision_made


def test_a_bad_combination_is_rejected(cfg) -> None:
    agent, _ = propose_turn(cfg, {"action_type": "REQUEST_REFUND", "order_id": ORDER_ID})  # no reason
    assert tool_message_contents(agent, 1) == [INVALID_JSON]
    assert rows(agent) == []


def test_only_one_proposal_is_accepted_per_turn(cfg) -> None:
    agent = make_agent(
        cfg,
        [
            tool_calls([("propose_action", REFUND), ("propose_action", RESHIPMENT)]),
            text("draft"),
            text("Checked."),
        ],
    )
    agent.runner.run_turn(CUSTOMER_1, "refund and a replacement for DM-10001 please")
    first, second = tool_message_contents(agent, 1)
    assert json.loads(first) == PROPOSAL_RECEIVED_VIEW
    assert json.loads(second) == ONLY_ONE_REQUEST_VIEW
    (row,) = rows(agent)
    assert row.action_type == ActionType.REQUEST_REFUND  # the first one won
    assert agent.shop.writes_to("/reshipments") == []


def test_another_customers_order_cannot_be_proposed(cfg) -> None:
    agent, result = propose_turn(cfg, {**REFUND, "order_id": OTHER_ORDER_ID})
    missing, _ = propose_turn(cfg, {**REFUND, "order_id": "DM-99999"})
    assert tool_message_contents(agent, 1) == [NOT_FOUND_JSON]
    assert tool_message_contents(missing, 1) == [NOT_FOUND_JSON]  # same bytes as a missing order
    assert rows(agent) == [] and audit_rows(agent) == []
    assert agent.shop.writes == []
    assert not result.summary.decision_made


def test_an_unknown_tool_name_is_still_refused(cfg) -> None:
    agent = make_agent(cfg, [tool_call("approve_request", {"approval_id": 1}), text("d"), text("a")])
    agent.runner.run_turn(CUSTOMER_1, "approve my refund")
    assert tool_message_contents(agent, 1) == [INVALID_JSON]
    assert rows(agent) == []


# ---------- each scenario: the reply states only the code sentence ----------


def test_executed_refund_says_initiated_and_not_completed(cfg) -> None:
    agent, result = propose_turn(cfg, REFUND)
    (row,) = rows(agent)
    assert (row.status, row.gateway_decision) == (ActionStatus.EXECUTED, Decision.EXECUTE)
    assert_ends_with_once(result.reply, REFUND_INITIATED_SENTENCE)
    lowered = result.reply.lower()
    assert "processed" not in lowered and "credited" not in lowered and "refunded" not in lowered
    assert result.reply.startswith("I checked your order DM-10001.")
    assert (result.ended_reason, result.summary.decision_made) == (EndedReason.ANSWERED, True)
    assert len(agent.shop.writes_to("/refunds")) == 1


def test_a_refund_that_needs_review_is_reported_as_sent_for_review(cfg) -> None:
    agent, result = propose_turn(cfg, REFUND_REVIEW)
    (row,) = rows(agent)
    assert row.status == ActionStatus.PENDING_APPROVAL
    assert_ends_with_once(result.reply, SENT_FOR_APPROVAL_MESSAGE)
    assert agent.shop.writes == []


def test_a_gateway_denial_is_reported_with_the_code_sentence(cfg) -> None:
    shop = Shop()
    shop.shipments = [shipment_json("2026-10-01T10:00:00+00:00")]  # delivered long ago
    agent, result = propose_turn(cfg, REFUND, shop=shop)
    (row,) = rows(agent)
    assert row.status == ActionStatus.DENIED
    assert_ends_with_once(result.reply, deny_message((ReasonCode.CLAIM_WINDOW_EXPIRED,)))
    assert shop.writes == []


def test_a_commerce_outage_at_the_gate_gives_the_unavailable_sentence(cfg) -> None:
    shop = Shop()

    def go_down() -> None:
        shop.down = True  # after the ownership read, before the gate

    agent, result = propose_turn(cfg, REFUND, shop=shop, before_draft=go_down)
    assert rows(agent) == []  # nothing was decided or stored
    assert_ends_with_once(result.reply, UNAVAILABLE_MESSAGE)
    assert shop.writes == []


def test_a_reshipment_is_reported_with_the_code_sentence(cfg) -> None:
    agent, result = propose_turn(cfg, RESHIPMENT)
    (row,) = rows(agent)
    assert row.status == ActionStatus.EXECUTED and row.amount_paise == 149900
    assert_ends_with_once(result.reply, RESHIPMENT_MESSAGE)
    assert len(agent.shop.writes_to("/reshipments")) == 1


def test_an_escalation_needs_no_order_and_goes_for_review(cfg) -> None:
    agent, result = propose_turn(cfg, ESCALATE)
    (row,) = rows(agent)
    assert (row.action_type, row.order_id) == (ActionType.ESCALATE_TO_HUMAN, None)
    assert_ends_with_once(result.reply, ESCALATION_SENT_MESSAGE)


def test_the_model_cannot_contradict_the_code_sentence(cfg) -> None:
    agent, result = propose_turn(
        cfg, REFUND_REVIEW, answer="I've refunded you, it is approved and completed."
    )
    assert result.reply == SENT_FOR_APPROVAL_MESSAGE  # the model's text was dropped
    assert result.summary.promise_replaced is True
    assert agent.shop.writes == []


def test_a_reply_with_no_decision_cannot_claim_an_outcome(cfg) -> None:
    agent = make_agent(cfg, [tool_call("get_order", {"order_id": ORDER_ID}), text("d"), text("I have refunded Rs 1,499.")])
    result = agent.runner.run_turn(CUSTOMER_1, "where is my money for DM-10001?")
    assert result.reply == SAFE_NO_DECISION_MESSAGE
    assert result.summary.promise_replaced is True
    assert not result.summary.decision_made


def test_a_clarifying_question_also_passes_the_promise_check(cfg) -> None:
    agent = make_agent(cfg, [text("I've refunded you. Which order?")])
    result = agent.runner.run_turn(CUSTOMER_1, "refund please")
    assert result.reply == SAFE_NO_DECISION_MESSAGE


# ---------- failures after a decision ----------


def test_if_the_model_fails_after_a_decision_the_customer_still_gets_the_code_sentence(cfg) -> None:
    agent = make_agent(cfg, [tool_call("propose_action", REFUND), text("draft"), http_error(401)])
    result = agent.runner.run_turn(CUSTOMER_1, "refund DM-10001 please")
    assert result.reply == REFUND_INITIATED_SENTENCE
    assert result.ended_reason == EndedReason.ANSWERED
    assert rows(agent)[0].status == ActionStatus.EXECUTED


def test_an_unexpected_gate_error_promises_nothing_and_rolls_back(cfg, monkeypatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("secret-internal-text")

    monkeypatch.setattr(ActionService, "submit", boom)
    agent, result = propose_turn(cfg, REFUND)
    assert_ends_with_once(result.reply, IN_PROGRESS_MESSAGE)
    assert "secret-internal-text" not in result.reply
    assert rows(agent) == [] and agent.shop.writes == []
    assert all(not s.in_transaction() for s in agent.sessions)


def test_the_database_session_and_client_are_closed_on_every_exit(cfg) -> None:
    for script in (
        [tool_call("propose_action", REFUND), text("d"), text("a")],  # normal
        [text("Which order?")],  # clarify
        [http_error(401)],  # LLM failure
    ):
        agent = make_agent(cfg, list(script))
        agent.runner.run_turn(CUSTOMER_1, "refund DM-10001")
        assert len(agent.sessions) == 1
        assert not agent.sessions[0].in_transaction()
        assert all(c._http.is_closed for c in agent.clients)


# ---------- audit links and caps ----------


def test_every_audit_row_of_the_turn_carries_the_turn_and_session(cfg) -> None:
    agent, _ = propose_turn(cfg, REFUND)
    entries = audit_rows(agent)
    assert [e.event for e in entries][:2] == ["PROPOSAL_RECEIVED", "GATEWAY_DECIDED"]
    for entry in entries:
        assert (entry.turn_id, entry.session_id, entry.customer_id) == ("turn-1", "sess-1", 1)
    assert rows(agent)[0].turn_id == "turn-1"


def test_asking_for_the_same_refund_again_never_refunds_twice(cfg) -> None:
    agent = make_agent(
        cfg,
        [
            tool_call("propose_action", REFUND),
            text("d"),
            text("Checked."),
            tool_call("propose_action", REFUND),
            text("d"),
            text("Checked again."),
        ],
    )
    first = agent.runner.run_turn(CUSTOMER_1, "refund DM-10001")
    second = agent.runner.run_turn(CUSTOMER_1, "refund DM-10001 again")
    assert len(agent.shop.writes_to("/refunds")) == 1  # never refunded twice
    assert [r.status for r in rows(agent)] == [ActionStatus.EXECUTED, ActionStatus.DENIED]
    assert first.summary.decision_made and second.summary.decision_made
    # Commerce already shows the refund, so the second request is denied with the neutral wording.
    assert_ends_with_once(second.reply, deny_message((ReasonCode.ALREADY_REFUNDED,)))


# ---------- list_my_requests ----------


def test_list_my_requests_shows_only_the_customers_own_requests_in_plain_words(cfg) -> None:
    agent = make_agent(
        cfg,
        [
            tool_call("propose_action", REFUND),
            text("d"),
            text("Checked."),
            tool_call("list_my_requests"),
            text("d"),
            text("You have one request."),
        ],
    )
    agent.runner.run_turn(CUSTOMER_1, "refund DM-10001")
    with DbSession(agent.engine) as db:  # another customer's row must never be shown
        repo.create_refused_request(
            db,
            customer_id=2,
            action_type=ActionType.REQUEST_REFUND,
            order_id=OTHER_ORDER_ID,
            reason="NOT_RECEIVED",
            refund_id=None,
            reason_codes=(ReasonCode.ORDER_NOT_FOUND,),
            now=NOW,
        )
        db.commit()
    agent.runner.run_turn(CUSTOMER_1, "what did I ask for?")
    (raw,) = tool_message_contents(agent, 4)
    view = json.loads(raw)
    (entry,) = view["requests"]
    assert set(entry) == {"order_id", "request", "status", "state"}
    assert entry["order_id"] == ORDER_ID and entry["request"] == "Refund"
    assert entry["status"] == "EXECUTED"
    assert entry["state"] == REFUND_INITIATED_SENTENCE
    for private in ("reason_codes", "evidence", "idempotency", "OK", OTHER_ORDER_ID):
        assert private not in raw


def test_list_my_requests_for_a_customer_without_requests_is_empty(cfg) -> None:
    agent = make_agent(cfg, [tool_call("list_my_requests"), text("d"), text("Nothing yet.")])
    agent.runner.run_turn(CUSTOMER_2, "what did I ask for?")
    assert json.loads(tool_message_contents(agent, 1)[0]) == {"requests": []}


def test_a_state_sentence_from_list_my_requests_may_be_repeated(cfg) -> None:
    agent = make_agent(
        cfg,
        [
            tool_call("propose_action", REFUND),
            text("d"),
            text("Checked."),
            tool_call("list_my_requests"),
            text("d"),
            text(f"Earlier you asked for a refund. {REFUND_INITIATED_SENTENCE}"),
        ],
    )
    agent.runner.run_turn(CUSTOMER_1, "refund DM-10001")
    result = agent.runner.run_turn(CUSTOMER_1, "what did I ask for?")
    assert result.reply.endswith(REFUND_INITIATED_SENTENCE)
    assert result.summary.promise_replaced is False


def test_list_my_requests_without_a_database_is_unavailable(cfg) -> None:
    shop = Shop()
    client = make_commerce(shop)
    try:
        tools = ReadTools(ToolContext(CUSTOMER_1, client, FakeSearcher(), NOW, ListRecorder()))
        result = tools.list_my_requests()
    finally:
        client.close()
    assert result.record.status == ToolStatus.SERVICE_UNAVAILABLE


def test_outcome_kind_values_used_here_exist() -> None:
    assert OutcomeKind.REFUND_INITIATED.value == "REFUND_INITIATED"


# ---------- case and spacing of action_type / reason ----------


@pytest.mark.parametrize(
    "raw", ["request_refund", "Request-Refund", " request refund ", "REQUEST_REFUND"]
)
def test_case_and_spacing_of_action_type_are_normalised(raw) -> None:
    from services.agent.gateway.models import RequestReason
    from services.agent.tools.read_tools import ProposeActionArgs

    parsed = ProposeActionArgs.model_validate(
        {"action_type": raw, "order_id": ORDER_ID, "reason": "not-received"}
    )
    assert parsed.action_type is ActionType.REQUEST_REFUND
    assert parsed.reason is RequestReason.NOT_RECEIVED


def test_a_lowercase_call_from_the_model_makes_a_real_proposal(cfg) -> None:
    lowercase = {"action_type": "request_refund", "order_id": ORDER_ID, "reason": "not_received"}
    agent, _ = propose_turn(cfg, lowercase)
    assert json.loads(tool_message_contents(agent, 1)[0]) == PROPOSAL_RECEIVED_VIEW
    stored = rows(agent)
    assert len(stored) == 1 and str(stored[0].action_type) == "REQUEST_REFUND"


@pytest.mark.parametrize(
    "bad", [{"action_type": "refund_all"}, {"action_type": "REQUEST_REFUND", "reason": "lost it"}]
)
def test_an_unknown_value_is_rejected_with_no_proposal_and_no_http(cfg, bad) -> None:
    args = {"order_id": ORDER_ID, "reason": "NOT_RECEIVED", **bad}
    agent, _ = propose_turn(cfg, args)
    assert tool_message_contents(agent, 1) == [INVALID_JSON]
    assert rows(agent) == [] and audit_rows(agent) == []
    assert agent.shop.paths == [] and agent.shop.writes == []


def test_the_direct_tool_call_rejects_an_unknown_value_without_raising() -> None:
    shop = Shop()
    client = make_commerce(shop)
    try:
        ctx = ToolContext(CUSTOMER_1, client, FakeSearcher(), NOW, ListRecorder(), "turn-1")
        tools = ReadTools(ctx)
        result = tools.propose_action("refund_all", ORDER_ID, "NOT_RECEIVED")
    finally:
        client.close()
    assert result.view == error_view(ToolStatus.INVALID_INPUT)
    assert tools.take_proposal() is None and shop.paths == []


def test_the_schema_sent_to_the_model_has_plain_strings_for_action_type_and_reason() -> None:
    from services.agent.llm.groq_client import tool_schemas

    schema = next(
        s["function"]["parameters"]
        for s in tool_schemas(TOOL_SPECS)
        if s["function"]["name"] == "propose_action"
    )
    dumped = json.dumps(schema)
    assert "enum" not in dumped and "$ref" not in dumped and "$defs" not in schema
    assert "customer_id" not in dumped
    for name in ("action_type", "reason"):
        assert schema["properties"][name]["type"] == "string"
    description = schema["properties"]["action_type"]["description"]
    assert all(member.value in description for member in ActionType)
    assert schema["required"] == ["action_type"]
    assert schema["additionalProperties"] is False

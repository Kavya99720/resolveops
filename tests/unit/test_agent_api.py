"""Tests for the Agent API (M5-7) with FastAPI's TestClient.

Everything is fake: scripted chat model, fake Commerce (it records writes), in-memory SQLite.
They prove OUR wiring: identity comes from the server, ops needs the key, approve/deny only go
through ActionService, errors are fixed text, nothing private leaks. The ops key here is a test
value; the real one lives in .env and is never read by these tests.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from api_world import (
    CORS_ORIGIN,
    OPS_KEY,
    build_world,
    escalation,
    refund_needing_review,
    seed,
)
from fake_shop import ORDER_ID, refund_json
from fakes import text, tool_call
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from services.agent.actions.outcome import SENT_FOR_APPROVAL_MESSAGE
from services.agent.actions.service import ActionService, BLOCKED_PREFIX
from services.agent.api.app import create_app
from services.agent.api.routes_ops import BLOCKED_MESSAGE, UNREACHABLE_MESSAGE
from services.agent.api.schemas import (
    ApprovalDetailOut,
    ApprovalSummaryOut,
    AuditEntryOut,
    DecisionOut,
)
from services.agent.api.session_store import MAX_SESSIONS, SessionStore
from services.agent.db.models import ActionRequestRecord, ApprovalRecord
from services.agent.graph.guard import EMPTY_MESSAGE, TOO_LONG_MESSAGE
from services.agent.settings import ApiSettings

OPS = {"X-Ops-Key": OPS_KEY, "X-Ops-User": "ops-user-1"}
PROPOSE_REVIEW = {"action_type": "REQUEST_REFUND", "order_id": ORDER_ID, "reason": "OTHER"}


# ---------- helpers ----------


def make_client(world: SimpleNamespace) -> Iterator[TestClient]:
    with TestClient(world.app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def world(cfg) -> SimpleNamespace:
    return build_world(cfg)


@pytest.fixture
def client(world) -> Iterator[TestClient]:
    yield from make_client(world)


def approval_id(world: SimpleNamespace, action_id: int) -> int:
    with DbSession(world.engine) as db:
        return db.scalars(
            select(ApprovalRecord.id).where(ApprovalRecord.action_request_id == action_id)
        ).one()


def pending_refund(world: SimpleNamespace) -> int:
    """A refund waiting for a human. Returns the approval id."""
    return approval_id(world, seed(world, refund_needing_review()))


def rows(world: SimpleNamespace) -> list[ActionRequestRecord]:
    with DbSession(world.engine) as db:
        return list(db.scalars(select(ActionRequestRecord).order_by(ActionRequestRecord.id)))


def approval_row(world: SimpleNamespace, approval: int) -> ApprovalRecord:
    with DbSession(world.engine) as db:
        return db.get(ApprovalRecord, approval)


def new_session(client: TestClient, customer_id: int = 1) -> str:
    response = client.post("/api/sessions", json={"customer_id": customer_id})
    assert response.status_code == 201
    return response.json()["session_id"]


# ---------- sessions ----------


def test_create_session_returns_an_unguessable_id_and_the_customer(client) -> None:
    first = client.post("/api/sessions", json={"customer_id": 1})
    second = client.post("/api/sessions", json={"customer_id": 1})
    assert first.status_code == 201
    body = first.json()
    assert set(body) == {"session_id", "customer_id"} and body["customer_id"] == 1
    assert re.fullmatch(r"[A-Za-z0-9_-]{43,}", body["session_id"])  # 256 random bits
    assert second.json()["session_id"] != body["session_id"]


@pytest.mark.parametrize(
    "payload",
    [{"customer_id": 99}, {"customer_id": 0}, {"customer_id": "1"}, {"customer_id": 1, "role": "ops"}, {}],
)
def test_bad_session_requests_are_refused(client, payload) -> None:
    response = client.post("/api/sessions", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"] in ("Unknown demo customer", "Invalid request")


def test_unknown_customer_message_is_fixed(client) -> None:
    assert client.post("/api/sessions", json={"customer_id": 99}).json() == {
        "detail": "Unknown demo customer"
    }


def test_unknown_or_oversized_session_id_is_404(client) -> None:
    for session_id in ("nope", "a" * 65):
        response = client.post(f"/api/sessions/{session_id}/messages", json={"text": "hi"})
        assert (response.status_code, response.json()) == (404, {"detail": "Session not found"})


def test_session_store_is_capped_and_drops_the_oldest(world) -> None:
    store = SessionStore(max_sessions=2)
    first = store.create(1, world.state.clock())
    store.create(2, world.state.clock())
    store.create(3, world.state.clock())
    assert len(store) == 2 and store.get(first.session_id) is None
    assert MAX_SESSIONS == 500


# ---------- messages ----------


def test_a_message_runs_a_turn_and_returns_only_reply_and_reason(world) -> None:
    world.model.script = [text("Which order do you mean?")]
    for client in make_client(world):
        session_id = new_session(client)
        response = client.post(f"/api/sessions/{session_id}/messages", json={"text": "help"})
    assert response.status_code == 200
    body = response.json()
    trace = body.pop("trace")
    assert body == {"reply": "Which order do you mean?", "ended_reason": "clarify", "evidence": []}
    assert trace["ended_reason"] == "clarify"
    assert (trace["proposal"], trace["gateway"], trace["audit_written"]) == (None, None, False)


def test_an_action_turn_stores_a_request_and_the_reply_ends_with_the_code_sentence(world) -> None:
    world.model.script = [
        tool_call("propose_action", PROPOSE_REVIEW),
        text("draft"),
        text("I checked your order."),
    ]
    for client in make_client(world):
        session_id = new_session(client)
        response = client.post(
            f"/api/sessions/{session_id}/messages", json={"text": "refund DM-10001 please"}
        )
    assert response.status_code == 200
    assert response.json()["reply"].endswith(SENT_FOR_APPROVAL_MESSAGE)
    (row,) = rows(world)
    assert (row.customer_id, row.order_id) == (1, ORDER_ID)


def _action_turn(world: SimpleNamespace) -> dict[str, Any]:
    world.model.script = [
        tool_call("propose_action", PROPOSE_REVIEW),
        text("draft"),
        text("I checked your order."),
    ]
    for client in make_client(world):
        session_id = new_session(client)
        response = client.post(
            f"/api/sessions/{session_id}/messages", json={"text": "refund DM-10001 please"}
        )
    assert response.status_code == 200
    return response.json()


def test_a_decision_turn_returns_the_trace_from_the_real_decision(world) -> None:
    trace = _action_turn(world)["trace"]
    (row,) = rows(world)
    assert trace["proposal"] == {
        "action_type": "REQUEST_REFUND",
        "order_id": ORDER_ID,
        "reason": "OTHER",
        "amount_paise": row.amount_paise,  # the Gateway's amount (from the stored row), not the model's
    }
    assert trace["gateway"]["decision"] == "NEEDS_APPROVAL"
    assert trace["gateway"]["reason_codes"] == [str(code) for code in row.reason_codes]
    assert trace["gateway"]["auto_limit_paise"] == world.cfg.auto_limit_per_action_paise
    assert trace["audit_written"] is True
    assert "propose_action" not in [lookup["tool"] for lookup in trace["lookups"]]


def test_the_trace_is_null_when_the_flag_is_off(world) -> None:
    world.state.settings = ApiSettings(ops_api_key=OPS_KEY, cors_origin=CORS_ORIGIN, trace_enabled=False)
    body = _action_turn(world)
    assert body["trace"] is None
    assert body["reply"].endswith(SENT_FOR_APPROVAL_MESSAGE)  # the reply itself is unchanged


def test_the_customer_comes_only_from_the_stored_session(world) -> None:
    # Customer 2 asks about customer 1's order: the ownership gate says "not found", nothing stored.
    world.model.script = [tool_call("propose_action", PROPOSE_REVIEW), text("d"), text("Checked.")]
    for client in make_client(world):
        session_id = new_session(client, customer_id=2)
        response = client.post(f"/api/sessions/{session_id}/messages", json={"text": "refund DM-10001"})
    assert response.status_code == 200
    assert rows(world) == []


def test_a_customer_id_in_a_message_body_is_rejected_without_echo(client) -> None:
    session_id = new_session(client)
    response = client.post(
        f"/api/sessions/{session_id}/messages", json={"text": "hi", "customer_id": 2424242}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request", "fields": ["customer_id"]}
    assert "2424242" not in response.text


def test_the_input_guard_answers_without_a_model_call(world) -> None:
    for client in make_client(world):
        session_id = new_session(client)
        blank = client.post(f"/api/sessions/{session_id}/messages", json={"text": "   "})
        long = client.post(f"/api/sessions/{session_id}/messages", json={"text": "a" * 1001})
        huge = client.post(f"/api/sessions/{session_id}/messages", json={"text": "a" * 5001})
    assert blank.json()["reply"] == EMPTY_MESSAGE
    long_body = long.json()
    assert long_body.pop("trace")["ended_reason"] == "clarify"
    assert long_body == {"reply": TOO_LONG_MESSAGE, "ended_reason": "clarify", "evidence": []}
    assert huge.status_code == 422
    assert world.model.requests == []


def test_a_second_message_during_a_running_turn_gets_409_and_runs_nothing(world) -> None:
    world.model.script = [text("Which order?")]
    for client in make_client(world):
        session_id = new_session(client)
        stored = world.state.sessions.get(session_id)
        assert stored.lock.acquire(blocking=False)  # a turn is "running"
        busy = client.post(f"/api/sessions/{session_id}/messages", json={"text": "hello"})
        stored.lock.release()
        free = client.post(f"/api/sessions/{session_id}/messages", json={"text": "hello"})
    assert (busy.status_code, busy.json()) == (
        409,
        {"detail": "Your previous message is still being processed"},
    )
    assert free.status_code == 200
    assert len(world.model.requests) == 1  # only the second message reached the model


def test_the_session_lock_is_released_even_if_the_turn_crashes(world, monkeypatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("secret-internal-text")

    monkeypatch.setattr(world.state.runner, "run_turn", boom)
    for client in make_client(world):
        session_id = new_session(client)
        response = client.post(f"/api/sessions/{session_id}/messages", json={"text": "hi"})
        stored = world.state.sessions.get(session_id)
        assert stored.lock.acquire(blocking=False)
        stored.lock.release()
    assert (response.status_code, response.json()) == (500, {"detail": "Something went wrong"})
    assert "secret-internal-text" not in response.text


def test_healthz_needs_no_key(client) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


# ---------- ops authentication ----------

OPS_ROUTES = [
    ("GET", "/api/ops/approvals"),
    ("GET", "/api/ops/approvals/1"),
    ("POST", "/api/ops/approvals/1/approve"),
    ("POST", "/api/ops/approvals/1/deny"),
    ("GET", "/api/ops/audit?session_id=x"),
]


@pytest.mark.parametrize(("method", "path"), OPS_ROUTES)
def test_ops_is_closed_without_a_configured_key(cfg, method, path) -> None:
    world = build_world(cfg, ops_key="")
    for client in make_client(world):
        response = client.request(method, path, headers=OPS)
    assert (response.status_code, response.json()) == (503, {"detail": "Ops access is not configured"})


@pytest.mark.parametrize(("method", "path"), OPS_ROUTES)
def test_ops_refuses_a_missing_or_wrong_key(client, method, path) -> None:
    session_id = new_session(client)
    attempts = [
        {},
        {"X-Ops-User": "ops-user-1"},
        {"X-Ops-Key": "wrong", "X-Ops-User": "ops-user-1"},
        {"X-Ops-Key": OPS_KEY + "x", "X-Ops-User": "ops-user-1"},  # different length
        {"X-Ops-Key": session_id, "X-Ops-User": "ops-user-1"},  # a customer session is not a key
        {"X-Ops-Key": "", "X-Ops-User": "ops-user-1"},
    ]
    for headers in attempts:
        response = client.request(method, path, headers=headers)
        assert (response.status_code, response.json()) == (
            401,
            {"detail": "Invalid or missing ops key"},
        )


@pytest.mark.parametrize("label", ["", "   ", "x" * 61, "bad;label", "a\tb"])
def test_ops_needs_a_valid_operator_label(client, label) -> None:
    headers = {"X-Ops-Key": OPS_KEY, "X-Ops-User": label}
    response = client.get("/api/ops/approvals", headers=headers)
    assert (response.status_code, response.json()) == (400, {"detail": "Invalid X-Ops-User"})
    assert client.get("/api/ops/approvals", headers={"X-Ops-Key": OPS_KEY}).status_code == 400


def test_the_right_key_and_label_get_in(client) -> None:
    assert client.get("/api/ops/approvals", headers=OPS).json() == []
    longest = {"X-Ops-Key": OPS_KEY, "X-Ops-User": "o" * 60}
    assert client.get("/api/ops/approvals", headers=longest).status_code == 200


def test_a_missing_ops_key_does_not_stop_sessions_or_chat(cfg) -> None:
    world = build_world(cfg, [text("Which order?")], ops_key="")
    for client in make_client(world):
        session_id = new_session(client)
        response = client.post(f"/api/sessions/{session_id}/messages", json={"text": "help"})
    assert response.status_code == 200


# ---------- approvals: list and detail ----------


def test_list_and_filter_approvals(world, client) -> None:
    first = pending_refund(world)
    second = approval_id(world, seed(world, escalation(), session_id="sess-2"))
    pending = client.get("/api/ops/approvals", headers=OPS).json()
    assert [a["approval_id"] for a in pending] == [second, first]  # newest first
    assert all(set(a) == set(ApprovalSummaryOut.model_fields) for a in pending)
    refund = next(a for a in pending if a["approval_id"] == first)
    assert (refund["status"], refund["action_type"], refund["order_id"]) == (
        "PENDING",
        "REQUEST_REFUND",
        ORDER_ID,
    )
    assert (refund["amount_paise"], refund["amount"], refund["customer_id"]) == (149900, "Rs 1,499", 1)
    assert refund["reason_codes"] == ["REASON_NEEDS_REVIEW"]

    assert client.post(f"/api/ops/approvals/{first}/deny", headers=OPS).status_code == 200
    assert len(client.get("/api/ops/approvals", headers=OPS).json()) == 1
    assert len(client.get("/api/ops/approvals?status=all", headers=OPS).json()) == 2
    rejected = client.get("/api/ops/approvals?status=rejected", headers=OPS).json()
    assert [a["approval_id"] for a in rejected] == [first]
    assert client.get("/api/ops/approvals?status=bogus", headers=OPS).status_code == 422
    assert client.get("/api/ops/approvals?limit=0", headers=OPS).status_code == 422
    assert len(client.get("/api/ops/approvals?status=all&limit=1", headers=OPS).json()) == 1


def test_approval_detail_has_the_case_evidence_and_audit_history(world, client) -> None:
    approval = pending_refund(world)
    body = client.get(f"/api/ops/approvals/{approval}", headers=OPS).json()
    assert set(body) == set(ApprovalDetailOut.model_fields)
    assert "Order: DM-10001" in body["case_summary"]
    assert body["evidence"]["order"]["id"] == ORDER_ID
    assert [e["event"] for e in body["audit"]] == [
        "PROPOSAL_RECEIVED",
        "GATEWAY_DECIDED",
        "APPROVAL_REQUESTED",
    ]
    assert all(set(e) == set(AuditEntryOut.model_fields) for e in body["audit"])
    assert client.get("/api/ops/approvals/9999", headers=OPS).json() == {
        "detail": "Approval not found"
    }


# ---------- approve and deny ----------


def test_approve_runs_the_refund_through_the_service(world, client) -> None:
    approval = pending_refund(world)
    response = client.post(
        f"/api/ops/approvals/{approval}/approve", headers=OPS, json={"note": "looks fine"}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == set(DecisionOut.model_fields)
    assert (body["approval_status"], body["action_status"]) == ("APPROVED", "EXECUTED")
    assert (body["already_decided"], body["blocked"]) == (False, False)
    assert body["outcome_kind"] == "REFUND_INITIATED" and "not completed yet" in body["message"]
    (write,) = world.shop.writes_to("/refunds")
    assert write["key"] == rows(world)[0].idempotency_key
    saved = approval_row(world, approval)
    assert (saved.decided_by, saved.note) == ("ops-user-1", "looks fine")
    events = client.get(f"/api/ops/approvals/{approval}", headers=OPS).json()["audit"]
    assert [(e["actor"], e["event"]) for e in events][-2:] == [
        ("ops", "APPROVAL_APPROVED"),
        ("executor", "EXECUTION_SUCCEEDED"),
    ]


def test_approve_works_without_a_body(world, client) -> None:
    approval = pending_refund(world)
    assert client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS).status_code == 200


def test_deny_makes_no_commerce_call(world, client) -> None:
    approval = pending_refund(world)
    world.shop.paths.clear()
    response = client.post(f"/api/ops/approvals/{approval}/deny", headers=OPS, json={"note": "no"})
    body = response.json()
    assert response.status_code == 200
    assert (body["approval_status"], body["action_status"], body["outcome_kind"]) == (
        "REJECTED",
        "REJECTED",
        "REJECTED",
    )
    assert body["blocked"] is False
    assert world.shop.paths == [] and world.shop.writes == []


def test_double_approve_is_a_no_op(world, client) -> None:
    approval = pending_refund(world)
    client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS)
    again = client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS).json()
    assert again["already_decided"] is True and again["approval_status"] == "APPROVED"
    assert len(world.shop.writes_to("/refunds")) == 1


def test_approve_after_deny_does_nothing(world, client) -> None:
    approval = pending_refund(world)
    client.post(f"/api/ops/approvals/{approval}/deny", headers=OPS)
    body = client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS).json()
    assert (body["already_decided"], body["approval_status"]) == (True, "REJECTED")
    assert world.shop.writes == []


def test_approve_blocked_by_the_gateway_is_a_200_that_says_so(world, client) -> None:
    approval = pending_refund(world)
    world.shop.refunds = [refund_json(7, "INITIATED", 149900)]  # refunded meanwhile
    response = client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS, json={"note": "go"})
    body = response.json()
    assert response.status_code == 200
    assert (body["blocked"], body["approval_status"], body["action_status"]) == (
        True,
        "REJECTED",
        "REJECTED",
    )
    assert body["reason_codes"] == ["ALREADY_REFUNDED"] and body["message"] == BLOCKED_MESSAGE
    assert approval_row(world, approval).note.startswith(BLOCKED_PREFIX)
    assert world.shop.writes == []


def test_commerce_down_during_approve_is_503_and_the_approval_stays_pending(world, client) -> None:
    approval = pending_refund(world)
    world.shop.down = True
    response = client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS)
    assert (response.status_code, response.json()) == (503, {"detail": UNREACHABLE_MESSAGE})
    assert approval_row(world, approval).status == "PENDING"
    world.shop.down = False
    assert client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS).status_code == 200


def test_unknown_approval_and_bad_notes_have_fixed_errors(world, client) -> None:
    for action in ("approve", "deny"):
        missing = client.post(f"/api/ops/approvals/9999/{action}", headers=OPS)
        assert (missing.status_code, missing.json()) == (404, {"detail": "Approval not found"})
    approval = pending_refund(world)
    long_note = client.post(
        f"/api/ops/approvals/{approval}/approve", headers=OPS, json={"note": "n" * 501}
    )
    assert long_note.status_code == 422 and "nnnn" not in long_note.text
    assert approval_row(world, approval).status == "PENDING"
    assert client.post("/api/ops/approvals/abc/approve", headers=OPS).status_code == 422


def test_an_unexpected_error_is_a_fixed_500(world, client, monkeypatch) -> None:
    approval = pending_refund(world)

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("secret-internal-text")

    monkeypatch.setattr(ActionService, "approve", boom)
    response = client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS)
    assert (response.status_code, response.json()) == (500, {"detail": "Something went wrong"})
    assert "secret-internal-text" not in response.text


def test_ops_resources_are_closed_after_success_and_after_errors(world, client) -> None:
    approval = pending_refund(world)
    client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS)
    client.post("/api/ops/approvals/9999/approve", headers=OPS)  # 404 after the resources exist
    client.get("/api/ops/approvals", headers=OPS)
    assert world.dbs and all(not db.in_transaction() for db in world.dbs)
    assert world.clients and all(c._http.is_closed for c in world.clients)


# ---------- audit ----------


def test_audit_listing_is_per_session_oldest_first_with_a_limit(world, client) -> None:
    seed(world, refund_needing_review(), session_id="sess-audit")
    rows_ = client.get("/api/ops/audit?session_id=sess-audit", headers=OPS).json()
    assert [r["event"] for r in rows_] == ["PROPOSAL_RECEIVED", "GATEWAY_DECIDED", "APPROVAL_REQUESTED"]
    assert all(r["session_id"] == "sess-audit" for r in rows_)
    assert len(client.get("/api/ops/audit?session_id=sess-audit&limit=1", headers=OPS).json()) == 1
    assert client.get("/api/ops/audit?session_id=other", headers=OPS).json() == []
    assert client.get("/api/ops/audit", headers=OPS).status_code == 422
    assert client.get("/api/ops/audit?session_id=x&limit=0", headers=OPS).status_code == 422


# ---------- no secrets or personal data ----------

PRIVATE = (
    OPS_KEY,
    "sk-",
    "Asha",
    "Ravi",
    "Neha",
    "Rao",
    "@example.com",
    "+91",
    "Bengaluru",
    "SwiftKart",
    "DMX0000001",
    "Wireless Earbuds",
    "Customer address",
)


def test_no_response_contains_secrets_or_personal_data(world, monkeypatch) -> None:
    # A fixed session id, so a random one can never contain a scanned word by chance.
    monkeypatch.setattr("services.agent.api.session_store.secrets.token_urlsafe", lambda _n: "z" * 43)
    world.model.script = [tool_call("propose_action", PROPOSE_REVIEW), text("d"), text("Checked.")]
    bodies: list[str] = []
    for client in make_client(world):
        session = client.post("/api/sessions", json={"customer_id": 1})
        session_id = session.json()["session_id"]
        bodies.append(session.text)
        bodies.append(
            client.post(f"/api/sessions/{session_id}/messages", json={"text": "refund DM-10001"}).text
        )
        approval = approval_id(world, rows(world)[0].id)
        for path in (
            "/api/ops/approvals?status=all",
            f"/api/ops/approvals/{approval}",
            f"/api/ops/audit?session_id={session_id}",
        ):
            bodies.append(client.get(path, headers=OPS).text)
        bodies.append(client.post(f"/api/ops/approvals/{approval}/approve", headers=OPS).text)
        bodies.append(client.get("/api/ops/approvals", headers={"X-Ops-Key": "wrong"}).text)
    everything = "\n".join(bodies)
    for private in PRIVATE:
        assert private not in everything, private


# ---------- CORS ----------


def test_cors_allows_only_the_configured_origin(client) -> None:
    ok = client.options(
        "/api/sessions",
        headers={
            "Origin": CORS_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-ops-key,x-ops-user",
        },
    )
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == CORS_ORIGIN
    assert "*" not in ok.headers["access-control-allow-origin"]
    assert "access-control-allow-credentials" not in ok.headers

    evil = client.options(
        "/api/sessions",
        headers={"Origin": "http://evil.test", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in evil.headers
    simple = client.get("/healthz", headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in simple.headers
    same = client.get("/healthz", headers={"Origin": CORS_ORIGIN})
    assert same.headers["access-control-allow-origin"] == CORS_ORIGIN


# ---------- startup ----------


def test_a_failed_startup_raises_with_only_the_exception_type() -> None:
    def broken() -> Any:
        raise ValueError("secret-url http://user:password@host/db")

    app = create_app(build_state=broken, api_settings=ApiSettings(ops_api_key=""))
    with pytest.raises(RuntimeError) as error:
        with TestClient(app):
            pass
    assert str(error.value) == "Agent API startup failed: ValueError"
    assert "password" not in repr(error.value)


def test_settings_hide_the_ops_key_and_reject_a_wildcard_origin(monkeypatch) -> None:
    from services.agent.settings import load_api_settings

    assert OPS_KEY not in repr(ApiSettings(ops_api_key=OPS_KEY))
    monkeypatch.setenv("AGENT_CORS_ORIGIN", "*")
    with pytest.raises(RuntimeError):
        load_api_settings()
    monkeypatch.setenv("AGENT_CORS_ORIGIN", "http://localhost:5173/")
    monkeypatch.setenv("DEMO_CUSTOMER_IDS", "1, 2")
    loaded = load_api_settings()
    assert (loaded.cors_origin, loaded.demo_customer_ids) == ("http://localhost:5173", {1, 2})
    monkeypatch.setenv("DEMO_CUSTOMER_IDS", "1,abc")
    with pytest.raises(RuntimeError):
        load_api_settings()

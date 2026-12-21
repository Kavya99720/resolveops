"""Tests for operator accounts: hashing, sign-in, lockout, expiry, roles, audit and the first-operator script.

Everything is in-memory SQLite and fake time. Passwords here are test values only.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from api_world import (
    NOW,
    build_world,
    refund_needing_review,
    seed,
)
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session as DbSession
from sqlalchemy.pool import StaticPool

from scripts import create_operator
from services.agent.auth import operators
from services.agent.auth.operators import AuthPolicy
from services.agent.settings import ApiSettings
from services.agent.auth.passwords import hash_password, password_problem, verify_password
from services.agent.db.base import Base
from services.agent.db.models import (
    ApprovalRecord,
    AuditLogRecord,
    OperatorRecord,
    OperatorRole,
    OperatorSessionRecord,
)

GOOD = "a-long-test-passphrase"
POLICY = AuthPolicy(session_ttl=timedelta(hours=1), max_failed=3, lockout=timedelta(minutes=10))
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


@pytest.fixture
def db() -> DbSession:
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    ).execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    with DbSession(engine, expire_on_commit=False) as session:
        yield session


@pytest.fixture
def alice(db: DbSession) -> OperatorRecord:
    return operators.create_operator(db, "Alice", GOOD, OperatorRole.APPROVER, T0)


def audit_events(db: DbSession) -> list[str]:
    return [r.event for r in db.scalars(select(AuditLogRecord).order_by(AuditLogRecord.id))]


# ---------- passwords ----------


def test_hash_is_salted_and_verifies() -> None:
    first, second = hash_password(GOOD, n=16), hash_password(GOOD, n=16)
    assert first != second and first.startswith("scrypt$16$")
    assert GOOD not in first
    assert verify_password(GOOD, first) and not verify_password(GOOD + "x", first)


@pytest.mark.parametrize(
    "stored", ["", "garbage", "scrypt$16$8$1$zz$zz", "bcrypt$16$8$1$00$00", f"scrypt${2**30}$8$1$00$00", "scrypt$15$8$1$00$00"]
)
def test_a_malformed_stored_hash_is_just_a_mismatch(stored: str) -> None:
    assert verify_password(GOOD, stored) is False


@pytest.mark.parametrize("password", ["short", "x" * 129, "aaaaaaaaaaaaaaaa"])
def test_weak_passwords_are_refused(password: str) -> None:
    assert password_problem(password)


def test_a_decent_password_is_accepted() -> None:
    assert password_problem(GOOD) is None


# ---------- creating operators ----------


def test_create_stores_a_hash_never_the_password(db: DbSession, alice: OperatorRecord) -> None:
    assert alice.username == "alice" and alice.role is OperatorRole.APPROVER
    assert GOOD not in alice.password_hash and verify_password(GOOD, alice.password_hash)


def test_duplicate_bad_name_and_bad_password_are_refused(db: DbSession, alice: OperatorRecord) -> None:
    with pytest.raises(ValueError, match="already exists"):
        operators.create_operator(db, "ALICE", GOOD, OperatorRole.VIEWER, T0)
    with pytest.raises(ValueError):
        operators.create_operator(db, "a b", GOOD, OperatorRole.VIEWER, T0)
    with pytest.raises(ValueError):
        operators.create_operator(db, "bob", "short", OperatorRole.VIEWER, T0)
    with pytest.raises(ValueError, match="username"):
        operators.create_operator(db, "bobby", "xx-bobby-xx-1234", OperatorRole.VIEWER, T0)


# ---------- sign-in ----------


def test_right_password_gives_a_session_and_audit_row(db: DbSession, alice: OperatorRecord) -> None:
    result = operators.login(db, " ALICE ", GOOD, T0, POLICY)
    assert result is not None
    assert (result.identity.username, result.identity.role) == ("alice", OperatorRole.APPROVER)
    assert result.expires_at == T0 + POLICY.session_ttl
    assert audit_events(db) == ["OPERATOR_LOGIN"]
    stored = db.scalar(select(OperatorSessionRecord))
    assert stored.token_hash != result.token and len(stored.token_hash) == 64  # only a hash is stored
    assert operators.authenticate(db, result.token, T0)[0].username == "alice"


def test_wrong_password_unknown_user_and_odd_names_all_get_the_same_refusal(
    db: DbSession, alice: OperatorRecord
) -> None:
    for name, password in [("alice", "wrong-password-1"), ("nobody", GOOD), ("a b!", GOOD), ("", GOOD)]:
        assert operators.login(db, name, password, T0, POLICY) is None


def test_wrong_passwords_lock_the_account_and_even_the_right_one_is_then_refused(
    db: DbSession, alice: OperatorRecord
) -> None:
    for _ in range(POLICY.max_failed):
        assert operators.login(db, "alice", "wrong-password-1", T0, POLICY) is None
    assert audit_events(db) == ["OPERATOR_LOGIN_FAILED", "OPERATOR_LOGIN_FAILED", "OPERATOR_LOCKED"]
    assert operators.login(db, "alice", GOOD, T0 + timedelta(minutes=9), POLICY) is None  # still locked
    assert operators.login(db, "alice", GOOD, T0 + timedelta(minutes=11), POLICY) is not None  # lock over


def test_a_good_login_resets_the_wrong_password_counter(db: DbSession, alice: OperatorRecord) -> None:
    operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    assert operators.login(db, "alice", GOOD, T0, POLICY) is not None
    operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    assert operators.login(db, "alice", GOOD, T0, POLICY) is not None  # never reached 3 in a row


def test_a_switched_off_operator_cannot_sign_in_and_loses_open_sessions(
    db: DbSession, alice: OperatorRecord
) -> None:
    token = operators.login(db, "alice", GOOD, T0, POLICY).token
    operators.set_active(db, "alice", False, T0)
    assert operators.authenticate(db, token, T0) is None
    assert operators.login(db, "alice", GOOD, T0, POLICY) is None
    operators.set_active(db, "alice", True, T0)
    assert operators.login(db, "alice", GOOD, T0, POLICY) is not None


# ---------- sessions ----------


def test_a_session_expires(db: DbSession, alice: OperatorRecord) -> None:
    token = operators.login(db, "alice", GOOD, T0, POLICY).token
    assert operators.authenticate(db, token, T0 + timedelta(minutes=59)) is not None
    assert operators.authenticate(db, token, T0 + POLICY.session_ttl) is None  # exactly at expiry: over
    assert operators.authenticate(db, token, T0 + timedelta(days=1)) is None


def test_logout_ends_the_session_and_is_audited(db: DbSession, alice: OperatorRecord) -> None:
    token = operators.login(db, "alice", GOOD, T0, POLICY).token
    operators.logout(db, token, T0)
    assert operators.authenticate(db, token, T0) is None
    assert audit_events(db)[-1] == "OPERATOR_LOGOUT"
    operators.logout(db, token, T0)  # a second logout changes nothing
    assert audit_events(db).count("OPERATOR_LOGOUT") == 1


def test_changing_the_password_ends_sessions_and_unlocks(db: DbSession, alice: OperatorRecord) -> None:
    token = operators.login(db, "alice", GOOD, T0, POLICY).token
    for _ in range(POLICY.max_failed):
        operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    operators.set_password(db, "alice", "another-long-passphrase", T0)
    assert operators.authenticate(db, token, T0) is None
    assert operators.login(db, "alice", GOOD, T0, POLICY) is None
    assert operators.login(db, "alice", "another-long-passphrase", T0, POLICY) is not None


@pytest.mark.parametrize("token", ["", "nope", "x" * 500])
def test_unknown_tokens_do_not_authenticate(db: DbSession, token: str) -> None:
    assert operators.authenticate(db, token, T0) is None


def test_audit_rows_hold_only_the_operator_id(db: DbSession, alice: OperatorRecord) -> None:
    operators.login(db, "alice", "wrong-password-1", T0, POLICY)
    operators.login(db, "alice", GOOD, T0, POLICY)
    rows = list(db.scalars(select(AuditLogRecord)))
    assert rows and all(r.payload == {"operator_id": alice.id} for r in rows)
    assert all("alice" not in r.entity and GOOD not in str(r.payload) for r in rows)


# ---------- the HTTP API ----------


@pytest.fixture
def world(cfg) -> SimpleNamespace:
    world = build_world(cfg)
    world.state.settings = ApiSettings(cors_origin=world.state.settings.cors_origin, ops_max_failed_logins=3)
    return world


@pytest.fixture
def client(world) -> TestClient:
    with TestClient(world.app, raise_server_exceptions=False) as client:
        yield client


def make_login_operator(world: SimpleNamespace, name: str = "dana", role=OperatorRole.APPROVER) -> None:
    with DbSession(world.engine) as db:
        operators.create_operator(db, name, GOOD, role, NOW)


def test_login_endpoint_returns_a_token_that_works(world, client) -> None:
    make_login_operator(world)
    response = client.post("/api/ops/auth/login", json={"username": "dana", "password": GOOD})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert (body["username"], body["role"]) == ("dana", "approver") and body["token"]
    headers = {"Authorization": f"Bearer {body['token']}"}
    assert client.get("/api/ops/approvals", headers=headers).status_code == 200
    me = client.get("/api/ops/auth/me", headers=headers).json()
    assert (me["username"], me["role"]) == ("dana", "approver") and "token" not in me
    assert client.post("/api/ops/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/ops/approvals", headers=headers).status_code == 401


def test_every_login_refusal_is_the_same_401(world, client) -> None:
    make_login_operator(world)
    bodies = set()
    for name, password in [("dana", "wrong-password-1"), ("ghost", GOOD)]:
        response = client.post("/api/ops/auth/login", json={"username": name, "password": password})
        assert response.status_code == 401
        bodies.add(response.text)
    assert len(bodies) == 1 and "password" not in next(iter(bodies)).replace("Invalid username or password", "")


def test_lockout_over_http_and_the_password_is_never_echoed(world, client) -> None:
    make_login_operator(world)
    for _ in range(3):
        response = client.post("/api/ops/auth/login", json={"username": "dana", "password": "wrong-password-1"})
        assert "wrong-password-1" not in response.text
    refused = client.post("/api/ops/auth/login", json={"username": "dana", "password": GOOD})
    assert refused.status_code == 401  # locked: the right password no longer works


def test_login_rejects_extra_fields_and_huge_input(client) -> None:
    assert client.post("/api/ops/auth/login", json={"username": "a", "password": "b", "role": "approver"}).status_code == 422
    assert client.post("/api/ops/auth/login", json={"username": "a", "password": "p" * 201}).status_code == 422


def test_an_expired_session_is_refused_over_http(world, client) -> None:
    make_login_operator(world)
    token = client.post("/api/ops/auth/login", json={"username": "dana", "password": GOOD}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/ops/approvals", headers=headers).status_code == 200
    world.state.auth_clock = lambda: NOW + timedelta(hours=9)  # default session length is 8 hours
    assert client.get("/api/ops/approvals", headers=headers).status_code == 401


def test_the_decision_records_the_signed_in_operator(world, client) -> None:
    make_login_operator(world, "dana")
    token = client.post("/api/ops/auth/login", json={"username": "dana", "password": GOOD}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    action_id = seed(world, refund_needing_review())
    with DbSession(world.engine) as db:
        approval = db.scalars(select(ApprovalRecord).where(ApprovalRecord.action_request_id == action_id)).one()
        approval_id = approval.id
    assert client.post(f"/api/ops/approvals/{approval_id}/deny", headers=headers).status_code == 200
    with DbSession(world.engine) as db:
        assert db.get(ApprovalRecord, approval_id).decided_by == "dana"
        events = list(db.scalars(select(AuditLogRecord).where(AuditLogRecord.event == "APPROVAL_REJECTED")))
        assert events and events[-1].payload["decided_by"] == "dana"


def test_a_viewer_who_signs_in_can_read_but_not_decide(world, client) -> None:
    make_login_operator(world, "vera", OperatorRole.VIEWER)
    token = client.post("/api/ops/auth/login", json={"username": "vera", "password": GOOD}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/ops/approvals", headers=headers).status_code == 200
    assert client.post("/api/ops/approvals/1/approve", headers=headers).status_code == 403


def test_the_audit_log_still_refuses_changes_in_the_migration() -> None:
    """The new migration must not touch the append-only trigger on audit_log."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "migrations" / "versions" / "g2d4e6f8a1b3_operator_accounts.py").read_text(encoding="utf-8")
    assert "audit_log" not in text.replace("The audit_log table", "")


# ---------- first operator script ----------


def args(**kwargs) -> argparse.Namespace:
    base = {"username": "erin", "role": "approver", "set_password": False, "deactivate": False, "activate": False}
    return argparse.Namespace(**{**base, **kwargs})


def test_script_creates_an_operator_and_never_prints_the_password(db: DbSession, capsys) -> None:
    message = create_operator.run(db, args(), T0, lambda: GOOD)
    print(message)
    out = capsys.readouterr().out
    assert "erin" in out and "approver" in out and GOOD not in out
    assert operators.login(db, "erin", GOOD, T0, POLICY) is not None


def test_script_error_messages_never_hold_the_password(db: DbSession) -> None:
    secret = "tiny-pw-9"
    with pytest.raises(ValueError) as error:
        create_operator.run(db, args(), T0, lambda: secret)
    assert secret not in str(error.value)


def test_script_can_change_a_password_and_switch_an_operator_off(db: DbSession) -> None:
    create_operator.run(db, args(), T0, lambda: GOOD)
    create_operator.run(db, args(set_password=True), T0, lambda: "brand-new-passphrase")
    assert operators.login(db, "erin", GOOD, T0, POLICY) is None
    assert operators.login(db, "erin", "brand-new-passphrase", T0, POLICY) is not None
    assert "switched off" in create_operator.run(db, args(deactivate=True), T0, lambda: "")
    assert operators.login(db, "erin", "brand-new-passphrase", T0, POLICY) is None


def test_script_reads_the_password_from_the_environment_or_a_hidden_prompt() -> None:
    assert create_operator.read_password({"OPERATOR_PASSWORD": "from-env-passphrase"}) == "from-env-passphrase"
    answers = iter(["typed-passphrase-1", "typed-passphrase-1"])
    assert create_operator.read_password({}, lambda _prompt: next(answers)) == "typed-passphrase-1"
    mismatch = iter(["one-passphrase-aaa", "two-passphrase-bbb"])
    with pytest.raises(ValueError):
        create_operator.read_password({}, lambda _prompt: next(mismatch))

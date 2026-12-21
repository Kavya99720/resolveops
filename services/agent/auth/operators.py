"""Operator accounts: create, sign in, sessions, lockout, roles.

How it works (plain code, no LLM, nothing here is reachable from chat text):
- A sign-in needs username + password. The password is checked against a scrypt hash.
- Wrong password: a counter goes up. After `max_failed` wrong tries the account is locked for
  `lockout`; while locked even the right password is refused. The refusal is the SAME for an
  unknown user, a wrong password, a locked account and a switched-off account, so the answer
  never tells an outsider which usernames exist. Unknown users also cost one hash check, so
  the response time does not give it away either.
- A good sign-in gives a random token (shown once). Only its SHA-256 is stored. The token is sent
  as an `Authorization: Bearer` header from the page's memory, NOT as a cookie, so the browser
  never attaches it by itself: that is why no CSRF token is needed. (If cookies are ever used,
  CSRF protection must be added first.)
- A session ends at its expiry, at sign-out, when the password is changed, or when the operator
  is switched off.
- Sign-ins, failures and lockouts of KNOWN operators go to the append-only audit log (operator id
  only, never a username typed by a stranger, never a password). Approve and deny keep writing
  `decided_by` = the signed-in username through ActionService.
"""

from __future__ import annotations

import functools
import hashlib
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.agent.auth.passwords import hash_password, password_problem, verify_password
from services.agent.db import repository
from services.agent.db.models import (
    AuditActor,
    OperatorRecord,
    OperatorRole,
    OperatorSessionRecord,
)

USERNAME_RE = re.compile(r"[a-z0-9._@-]{3,60}")
INVALID_LOGIN_MESSAGE = "Invalid username or password, or the account is temporarily locked."


@dataclass(frozen=True)
class AuthPolicy:
    """Session length and lockout rules."""

    session_ttl: timedelta = timedelta(hours=8)
    max_failed: int = 5
    lockout: timedelta = timedelta(minutes=15)


@dataclass(frozen=True)
class OperatorIdentity:
    """Who is behind a request. Built by the server from the database, never from request text."""

    operator_id: int
    username: str
    role: OperatorRole

    @property
    def can_decide(self) -> bool:
        """True if this operator may approve or deny."""
        return self.role is OperatorRole.APPROVER


@dataclass(frozen=True)
class LoginResult:
    """A good sign-in. `token` is shown to the caller once and never stored in clear."""

    token: str
    expires_at: datetime
    identity: OperatorIdentity


def _aware(moment: datetime) -> datetime:
    """SQLite hands back naive datetimes; treat them as UTC so comparisons work everywhere."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def hash_token(token: str) -> str:
    """The SHA-256 hex of a session token (what the database stores)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@functools.cache
def _dummy_hash() -> str:
    """A hash nobody can match, used so an unknown username costs the same time as a known one."""
    return hash_password(secrets.token_urlsafe(16))


def normalise_username(username: str) -> str:
    """Trim and lower-case. Raises ValueError if the result is not 3-60 of a-z 0-9 . _ @ -."""
    clean = username.strip().lower()
    if not USERNAME_RE.fullmatch(clean):
        raise ValueError("The username must be 3 to 60 characters: letters, digits and . _ @ -")
    return clean


def create_operator(
    db: Session, username: str, password: str, role: OperatorRole, now: datetime
) -> OperatorRecord:
    """Add an operator. Raises ValueError (message never contains the password) if not allowed."""
    name = normalise_username(username)
    problem = password_problem(password)
    if problem:
        raise ValueError(problem)
    if name in password.lower():
        raise ValueError("The password must not contain the username.")
    operator = OperatorRecord(
        username=name,
        password_hash=hash_password(password),
        role=OperatorRole(role),
        is_active=True,
        failed_attempts=0,
        created_at=now,
    )
    db.add(operator)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ValueError("An operator with that username already exists.") from None
    return operator


def set_password(db: Session, username: str, password: str, now: datetime) -> None:
    """Change a password, clear any lock and end every open session of that operator.

    Raises ValueError for an unknown operator or a password that is not acceptable.
    """
    problem = password_problem(password)
    operator = _find(db, username)
    if operator is None:
        raise ValueError("No operator with that username.")
    if problem:
        raise ValueError(problem)
    operator.password_hash = hash_password(password)
    operator.failed_attempts = 0
    operator.locked_until = None
    _revoke_all(db, operator.id, now)
    db.commit()


def set_active(db: Session, username: str, active: bool, now: datetime) -> None:
    """Switch an operator on or off. Switching off ends their sessions. Raises ValueError if unknown."""
    operator = _find(db, username)
    if operator is None:
        raise ValueError("No operator with that username.")
    operator.is_active = active
    if not active:
        _revoke_all(db, operator.id, now)
    db.commit()


def _find(db: Session, username: str) -> OperatorRecord | None:
    try:
        name = normalise_username(username)
    except ValueError:
        return None
    return db.scalar(select(OperatorRecord).where(OperatorRecord.username == name))


def _revoke_all(db: Session, operator_id: int, now: datetime) -> None:
    db.execute(
        update(OperatorSessionRecord)
        .where(OperatorSessionRecord.operator_id == operator_id, OperatorSessionRecord.revoked_at.is_(None))
        .values(revoked_at=now)
    )


def _audit(db: Session, event: str, operator_id: int, now: datetime) -> None:
    repository.append_audit(
        db,
        actor=AuditActor.OPS,
        event=event,
        entity=f"operator:{operator_id}",
        payload={"operator_id": operator_id},
        now=now,
    )


def login(
    db: Session, username: str, password: str, now: datetime, policy: AuthPolicy | None = None
) -> LoginResult | None:
    """Check the credentials. Returns a LoginResult, or None for ANY kind of refusal."""
    policy = policy or AuthPolicy()
    operator = _find(db, username)
    if operator is None:
        verify_password(password, _dummy_hash())  # same cost as a real check
        return None
    locked = operator.locked_until is not None and _aware(operator.locked_until) > now
    correct = verify_password(password, operator.password_hash)
    if locked or not operator.is_active:
        return None  # right or wrong password: the same refusal, and no counter change
    if not correct:
        operator.failed_attempts += 1
        if operator.failed_attempts >= policy.max_failed:
            operator.locked_until = now + policy.lockout
            operator.failed_attempts = 0
            _audit(db, "OPERATOR_LOCKED", operator.id, now)
        else:
            _audit(db, "OPERATOR_LOGIN_FAILED", operator.id, now)
        db.commit()
        return None
    operator.failed_attempts = 0
    operator.locked_until = None
    operator.last_login_at = now
    token = secrets.token_urlsafe(32)
    expires_at = now + policy.session_ttl
    db.add(
        OperatorSessionRecord(
            token_hash=hash_token(token), operator_id=operator.id, created_at=now, expires_at=expires_at
        )
    )
    _audit(db, "OPERATOR_LOGIN", operator.id, now)
    db.commit()
    identity = OperatorIdentity(operator.id, operator.username, operator.role)
    return LoginResult(token, expires_at, identity)


def start_session(db: Session, operator: OperatorRecord, now: datetime, ttl: timedelta, token: str) -> None:
    """Store a session for a token that already exists. Used by tests and by nothing else."""
    db.add(
        OperatorSessionRecord(
            token_hash=hash_token(token), operator_id=operator.id, created_at=now, expires_at=now + ttl
        )
    )
    db.commit()


def authenticate(db: Session, token: str, now: datetime) -> tuple[OperatorIdentity, datetime] | None:
    """The identity and expiry for a live token, or None (unknown, expired, signed out, switched off)."""
    if not token or len(token) > 200:
        return None
    row = db.execute(
        select(OperatorSessionRecord, OperatorRecord)
        .join(OperatorRecord, OperatorRecord.id == OperatorSessionRecord.operator_id)
        .where(OperatorSessionRecord.token_hash == hash_token(token))
    ).first()
    if row is None:
        return None
    session, operator = row
    if session.revoked_at is not None or _aware(session.expires_at) <= now or not operator.is_active:
        return None
    return OperatorIdentity(operator.id, operator.username, operator.role), _aware(session.expires_at)


def logout(db: Session, token: str, now: datetime) -> None:
    """End the session of this token. Unknown tokens are ignored."""
    session = db.scalar(
        select(OperatorSessionRecord).where(OperatorSessionRecord.token_hash == hash_token(token))
    )
    if session is not None and session.revoked_at is None:
        session.revoked_at = now
        _audit(db, "OPERATOR_LOGOUT", session.operator_id, now)
        db.commit()

"""In-memory demo sessions. Lost on restart (M5 has no conversation persistence).

A session id is 256 random bits (secrets.token_urlsafe). It is a bearer token for chat only and
gives no right on the ops endpoints. The customer id is stored here when the session is made and
is read from here ever after; nothing a client sends later can change it.
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime

from services.agent.session import Session

MAX_SESSIONS = 500  # the oldest session is dropped when this many exist (bounds memory)
MAX_SESSION_ID_CHARS = 64


@dataclass
class StoredSession:
    """A session plus the lock that allows only one running turn at a time."""

    session: Session
    created_at: datetime
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    """Thread-safe store of demo sessions."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max = max_sessions
        self._items: dict[str, StoredSession] = {}
        self._lock = threading.Lock()

    def create(self, customer_id: int, now: datetime) -> Session:
        """Make a session for a customer the caller has already checked."""
        session = Session(session_id=secrets.token_urlsafe(32), customer_id=customer_id)
        with self._lock:
            while len(self._items) >= self._max:
                self._items.pop(next(iter(self._items)))  # dicts keep insertion order: oldest first
            self._items[session.session_id] = StoredSession(session, now)
        return session

    def get(self, session_id: object) -> StoredSession | None:
        """The stored session, or None for an unknown, malformed or over-long id."""
        if not isinstance(session_id, str) or not 0 < len(session_id) <= MAX_SESSION_ID_CHARS:
            return None
        with self._lock:
            return self._items.get(session_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

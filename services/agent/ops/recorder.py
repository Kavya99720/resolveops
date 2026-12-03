"""DbRecorder: keeps the in-memory view and also stores each turn's measurements in the database.

How it works (M7-1):
- The wrapped in-memory recorder is always called first, so the smoke scripts and the API see
  exactly what they saw before.
- The mappers in ops/rows.py decide what is stored. A record is mapped the moment it arrives, so
  even the in-memory buffer only ever holds allow-listed rows.
- Rows wait in a bounded buffer. When record_turn arrives, the rows of THAT turn are written in
  one transaction, synchronously, on the recorder's own short-lived session.
- A write can never break or noticeably delay the reply: every step is inside try/except, the
  statement timeout is short, and a failure only bumps a counter and logs the exception CLASS name
  (never a message, URL or value). Failed rows are not retried, so a down database cannot grow
  memory. Limit: getting a connection from the pool can still wait for the pool's own timeout.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.agent.db.models import LlmCallRow, ToolCallRow, TurnRow
from services.agent.ops.rows import llm_call_row, tool_call_row, turn_row
from services.agent.tools.results import LlmCallRecord, Recorder, ToolCallRecord, TurnSummary

log = logging.getLogger("services.agent.ops")

MAX_BUFFERED_ROWS = 500
STATEMENT_TIMEOUT_MS = 3000  # a fixed number, put into the SQL text (never from input)


class DbRecorder:
    """A Recorder that wraps another one and also writes mapped rows to the agent database."""

    def __init__(
        self,
        inner: Recorder,
        session_factory: Callable[[], Session],
        max_buffered_rows: int = MAX_BUFFERED_ROWS,
    ) -> None:
        if max_buffered_rows < 1:
            raise ValueError("max_buffered_rows must be at least 1")
        self._inner = inner
        self._session_factory = session_factory
        self._max = max_buffered_rows
        # Each entry: (raw turn id used only to group rows, "llm" | "tool", mapped row dict).
        self._buffer: deque[tuple[str | None, str, dict[str, Any]]] = deque()
        self._lock = threading.Lock()
        self.write_failures = 0  # turns whose database write failed (or could not be mapped)
        self.dropped_rows = 0  # rows thrown away because the buffer was full

    def __getattr__(self, name: str) -> Any:
        """Anything else (records, llm_records, turn_records ...) comes from the wrapped recorder."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    # ---------- the Recorder methods ----------

    def record(self, record: ToolCallRecord) -> None:
        """Keep the record in memory, then buffer its row."""
        self._inner.record(record)
        self._buffer_row(record.turn_id, "tool", lambda: tool_call_row(record))

    def record_llm(self, record: LlmCallRecord) -> None:
        """Keep the record in memory, then buffer its row."""
        self._inner.record_llm(record)
        self._buffer_row(record.turn_id, "llm", lambda: llm_call_row(record))

    def record_turn(self, summary: TurnSummary) -> None:
        """Keep the summary in memory, then write this turn's rows in one transaction."""
        self._inner.record_turn(summary)
        try:
            mapped = turn_row(summary)
            with self._lock:
                mine = [e for e in self._buffer if e[0] == summary.turn_id]
                self._buffer = deque(e for e in self._buffer if e[0] != summary.turn_id)
            self._write(mine, mapped)
        except Exception as exc:  # noqa: BLE001 - nothing here may reach the customer
            self._failed(exc)

    # ---------- inside ----------

    def _buffer_row(self, turn_id: str | None, kind: str, make: Callable[[], dict[str, Any]]) -> None:
        """Map a record and add it to the buffer; drop the oldest row when the buffer is full."""
        try:
            row = make()
            with self._lock:
                if len(self._buffer) >= self._max:
                    self._buffer.popleft()
                    self.dropped_rows += 1
                self._buffer.append((turn_id, kind, row))
        except Exception as exc:  # noqa: BLE001
            self._failed(exc)

    def _write(self, entries: list[tuple[str | None, str, dict[str, Any]]], turn: dict[str, Any]) -> None:
        """One transaction on a fresh session: this turn's llm rows, tool rows and the turn row."""
        session = self._session_factory()
        try:
            if session.get_bind().dialect.name == "postgresql":
                session.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
            session.add_all(LlmCallRow(**row) for _t, kind, row in entries if kind == "llm")
            session.add_all(ToolCallRow(**row) for _t, kind, row in entries if kind == "tool")
            session.add(TurnRow(**turn))
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _failed(self, exc: Exception) -> None:
        """Count the failure and log the class name only (a message could hold a URL or values)."""
        self.write_failures += 1
        log.error("ops recording failed: %s", type(exc).__name__)

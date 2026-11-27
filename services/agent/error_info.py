"""Safe facts about an exception: class names and code locations, never its text.

An exception's message, arguments, SQL or parameters can hold names, URLs or keys, so nothing
here reads them. Only class names, module names, function names, file base names and line
numbers are returned. Used by the gate node's error log and by scripts/gate_check.py.
"""

from __future__ import annotations

import os
import re
from types import TracebackType

MAX_CHAIN = 10  # a loop guard for odd cause cycles


def class_name(exc: BaseException) -> str:
    """The exception's class as module.Name (builtins have no module prefix)."""
    cls = type(exc)
    module = cls.__module__
    return cls.__qualname__ if module == "builtins" else f"{module}.{cls.__qualname__}"


def _chain_objects(exc: BaseException) -> list[BaseException]:
    """The exception, then its causes (explicit cause first, else implicit context)."""
    found: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(found) < MAX_CHAIN:
        seen.add(id(current))
        found.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return found


def exception_chain(exc: BaseException) -> list[str]:
    """Class names of the exception, then its causes."""
    return [class_name(item) for item in _chain_objects(exc)]


# A database error's diag object (psycopg) has these identifier attributes. Only these are read,
# and only values that look like plain identifiers are shown (never message, detail, hint, SQL).
_DIAG_FIELDS = (
    ("sqlstate", "sqlstate"),
    ("table", "table_name"),
    ("column", "column_name"),
    ("constraint", "constraint_name"),
)
_IDENTIFIER = re.compile(r"[A-Za-z0-9_$]{1,63}")


def _identifier(value: object) -> str | None:
    """The value if it is a short plain identifier (or 5-character SQLSTATE), else None."""
    return value if isinstance(value, str) and _IDENTIFIER.fullmatch(value) else None


def database_info(exc: BaseException) -> list[str]:
    """For each database error in the chain: 'sqlstate=23514 table=t column=c constraint=k'.

    Found by shape (an object with a .diag), so no database driver is imported. Missing or
    odd-looking fields are left out; an error with none of them gives no entry.
    """
    lines: list[str] = []
    for item in _chain_objects(exc):
        diag = getattr(item, "diag", None)
        if diag is None:
            continue
        parts = []
        for label, attribute in _DIAG_FIELDS:
            value = _identifier(getattr(diag, attribute, None))
            if value is not None:
                parts.append(f"{label}={value}")
        if parts:
            lines.append(" ".join(parts))
    return lines


def root_cause(exc: BaseException) -> BaseException:
    """The last exception in the chain (the exception itself if it has no cause)."""
    seen: set[int] = set()
    current = exc
    while id(current) not in seen and len(seen) < MAX_CHAIN:
        seen.add(id(current))
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__ and current.__context__ is not None:
            current = current.__context__
        else:
            break
    return current


def _tracebacks(exc: BaseException) -> list[TracebackType]:
    """The traceback entries of one exception, outermost first."""
    entries: list[TracebackType] = []
    tb = exc.__traceback__
    while tb is not None:
        entries.append(tb)
        tb = tb.tb_next
    return entries


def traceback_frames(exc: BaseException, limit: int = 6) -> list[str]:
    """The last `limit` frames as 'file.py:line function', innermost last. No source lines."""
    return [
        f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno} {tb.tb_frame.f_code.co_name}"
        for tb in _tracebacks(exc)[-limit:]
    ]


def innermost_location(exc: BaseException) -> str:
    """'module.function:line' of the innermost traceback frame, or 'unknown'."""
    entries = _tracebacks(exc)
    if not entries:
        return "unknown"
    tb = entries[-1]
    module = tb.tb_frame.f_globals.get("__name__", "?")
    return f"{module}.{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}"


def log_summary(exc: BaseException) -> str:
    """One safe line for a log: where it was raised, the class chain, and the root cause's location."""
    root = root_cause(exc)
    text = f"at={innermost_location(exc)} chain={' <- '.join(exception_chain(exc))}"
    if root is not exc:
        text += f" root_at={innermost_location(root)}"
    for info in database_info(exc):
        text += f" db: {info}"
    return text

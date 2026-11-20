"""Small pure helpers that turn internal values into text for the model.

Money is integer paise inside our code; the model only ever sees rupee text.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

MAX_ORDER_ID_LENGTH = 20
_ORDER_ID_PATTERN = re.compile(r"DM-[0-9]+")  # [0-9], not \d: no other scripts' digits
_WHITESPACE_AND_CONTROL = re.compile(r"[\s\x00-\x1f\x7f]+")


def _group_indian(number: int) -> str:
    """Group digits the Indian way: 1,50,000 (last three digits, then pairs)."""
    digits = str(number)
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join([*groups, tail])


def format_rupees(paise: int) -> str:
    """Format integer paise as rupee text, for example 149900 -> 'Rs 1,499'.

    Uses Indian grouping (15000000 -> 'Rs 1,50,000') and shows paise only when
    they are not zero (150 -> 'Rs 1.50'). Raises TypeError for a non-int or bool.
    """
    if isinstance(paise, bool) or not isinstance(paise, int):
        raise TypeError("paise must be an int")
    sign = "-" if paise < 0 else ""
    rupees, remainder = divmod(abs(paise), 100)
    text = f"{sign}Rs {_group_indian(rupees)}"
    return f"{text}.{remainder:02d}" if remainder else text


def format_date(value: datetime) -> str:
    """Format a timezone-aware datetime as a UTC date, 'YYYY-MM-DD'."""
    return _to_utc(value).strftime("%Y-%m-%d")


def format_datetime_utc(value: datetime) -> str:
    """Format a timezone-aware datetime as 'YYYY-MM-DD HH:MM UTC'."""
    return _to_utc(value).strftime("%Y-%m-%d %H:%M UTC")


def _to_utc(value: datetime) -> datetime:
    """Convert to UTC. Raises ValueError for a datetime without a timezone."""
    if value.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return value.astimezone(UTC)


def clean_text(text: str | None, max_chars: int) -> str:
    """Tidy free text for the model: no control characters, one line, shortened.

    Whitespace and newlines become single spaces. A result longer than max_chars
    is cut and ends with '...' (the total length never exceeds max_chars).
    """
    if not text:
        return ""
    cleaned = _WHITESPACE_AND_CONTROL.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(max_chars - 3, 0)] + "..."


def normalize_order_id(raw: object) -> str | None:
    """Return a clean order id like 'DM-10001', or None if it is not valid.

    Trims spaces and upper-cases ('dm-10001' -> 'DM-10001'). Anything that is not
    'DM-' plus digits, or longer than 20 characters, gives None.
    """
    if not isinstance(raw, str):
        return None
    candidate = raw.strip().upper()
    if len(candidate) > MAX_ORDER_ID_LENGTH or not _ORDER_ID_PATTERN.fullmatch(candidate):
        return None
    return candidate

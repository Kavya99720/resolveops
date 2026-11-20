"""Agent clock: the same fixed "now" as the Commerce API's clock.

The seed data is built around 2026-11-20 12:00 UTC. If the agent (and the Action
Gateway) used the real time, rules like "claim within 7 days" would change
behaviour as the data ages. Set USE_REAL_CLOCK=1 to use the real time instead.

This is a copy of services/commerce/app/clock.py on purpose (the agent does not
import Commerce internals). A test checks that both NOW values stay equal.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

from dotenv import load_dotenv

load_dotenv()

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def now() -> datetime:
    """Return the fixed NOW, or the real time if USE_REAL_CLOCK=1."""
    if os.getenv("USE_REAL_CLOCK") == "1":
        return datetime.now(UTC)
    return NOW

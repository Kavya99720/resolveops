"""Project clock: a fixed "now" so the data stays consistent with the seed.

The Action Gateway (e.g. the "claim within 7 days" rule) must later use this
SAME clock, not the real one, or scenarios change behaviour as the data ages.
Set USE_REAL_CLOCK=1 to use the real time instead.
"""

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

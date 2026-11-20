"""Agent settings: where the Commerce API is and how to log in to it.

Values come from the environment (and .env through python-dotenv, like db.py).
The API key is never printed: it is hidden from repr() and never put in errors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

DEFAULT_COMMERCE_BASE_URL = "http://localhost:8001"  # Commerce runs on 8001, Agent API on 8000


@dataclass(frozen=True)
class AgentSettings:
    """Settings the tools layer needs to talk to the Commerce API."""

    commerce_base_url: str
    commerce_api_key: str = field(repr=False)  # secret: hidden from repr() and str()
    connect_timeout_s: float = 2.0
    read_timeout_s: float = 5.0
    read_retries: int = 1  # extra tries for reads (timeouts, connection errors, 5xx)
    retry_backoff_s: float = 0.3  # wait before the first retry; doubles each retry


def load_settings() -> AgentSettings:
    """Read the settings from the environment.

    Raises RuntimeError (without printing any value) if COMMERCE_API_KEY is missing.
    """
    load_dotenv()
    api_key = os.getenv("COMMERCE_API_KEY", "")
    if not api_key:
        raise RuntimeError("COMMERCE_API_KEY is not set (see .env.example).")
    return AgentSettings(
        commerce_base_url=os.getenv("COMMERCE_BASE_URL") or DEFAULT_COMMERCE_BASE_URL,
        commerce_api_key=api_key,
    )

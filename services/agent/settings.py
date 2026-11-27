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
    write_retries: int = 1  # extra tries for writes that carry an idempotency key (same key)
    retry_backoff_s: float = 0.3  # wait before the first retry; doubles each retry


DEFAULT_REQUESTS_PER_MINUTE = 20  # placeholder until the real Groq free-tier number is set
REASONING_EFFORTS = ("low", "medium", "high")  # what gpt-oss models accept
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_OUTPUT_TOKENS = 1024


@dataclass(frozen=True)
class LlmSettings:
    """Settings for the LLM (Groq) wrapper: model, rate limit, retries and per-turn caps."""

    model: str
    api_key: str = field(repr=False)  # secret: hidden from repr() and str()
    requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE
    max_llm_calls: int = 8  # LLM calls allowed in one customer turn
    max_tool_steps: int = 6  # tool-call steps allowed in one customer turn
    turn_deadline_s: float = 60.0  # wall-clock budget for one customer turn
    request_timeout_s: float = 20.0  # timeout of one Groq request
    max_retries: int = 2  # extra tries after a 429, 5xx, timeout or connection error
    retry_backoff_s: float = 1.0  # wait before the first retry; doubles each retry
    retry_max_wait_s: float = 20.0  # never wait longer than this for one retry
    reasoning_effort: str = DEFAULT_REASONING_EFFORT  # low | medium | high (not a secret)
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS  # reasoning tokens count against this

    def __post_init__(self) -> None:
        """Reject values that would break the limiter or the caps."""
        if not self.model:
            raise ValueError("model must not be empty")
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        if self.requests_per_minute < 1 or self.max_llm_calls < 1 or self.max_tool_steps < 1:
            raise ValueError("limits must be at least 1")
        if self.turn_deadline_s <= 0 or self.request_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        if self.max_retries < 0 or self.retry_backoff_s < 0 or self.retry_max_wait_s < 0:
            raise ValueError("retry settings must not be negative")


def load_llm_settings() -> LlmSettings:
    """Read the LLM settings from the environment.

    Needs GROQ_API_KEY and GROQ_MODEL. Optional: GROQ_REQUESTS_PER_MINUTE,
    GROQ_REASONING_EFFORT (low, medium or high; default low) and
    GROQ_MAX_OUTPUT_TOKENS (default 1024).
    Raises RuntimeError (never printing a value) when something is missing or invalid.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set (see .env.example).")
    model = os.getenv("GROQ_MODEL", "").strip()
    if not model:
        raise RuntimeError("GROQ_MODEL is not set (see .env.example).")
    raw_rpm = os.getenv("GROQ_REQUESTS_PER_MINUTE", "").strip()
    rpm = DEFAULT_REQUESTS_PER_MINUTE
    if raw_rpm:
        if not raw_rpm.isdigit() or int(raw_rpm) < 1:
            raise RuntimeError("GROQ_REQUESTS_PER_MINUTE must be a positive whole number.")
        rpm = int(raw_rpm)
    effort = os.getenv("GROQ_REASONING_EFFORT", "").strip().lower() or DEFAULT_REASONING_EFFORT
    if effort not in REASONING_EFFORTS:
        raise RuntimeError(f"GROQ_REASONING_EFFORT must be one of: {', '.join(REASONING_EFFORTS)}.")
    raw_tokens = os.getenv("GROQ_MAX_OUTPUT_TOKENS", "").strip()
    max_tokens = DEFAULT_MAX_OUTPUT_TOKENS
    if raw_tokens:
        if not raw_tokens.isdigit() or int(raw_tokens) < 1:
            raise RuntimeError("GROQ_MAX_OUTPUT_TOKENS must be a positive whole number.")
        max_tokens = int(raw_tokens)
    return LlmSettings(
        model=model,
        api_key=api_key,
        requests_per_minute=rpm,
        reasoning_effort=effort,
        max_output_tokens=max_tokens,
    )


DEFAULT_CORS_ORIGIN = "http://localhost:5173"  # the local React dev server (Vite)
DEFAULT_DEMO_CUSTOMER_IDS = frozenset({1, 2, 3})  # the seeded demo customers


@dataclass(frozen=True)
class ApiSettings:
    """Settings of the Agent API (M5-7).

    ops_api_key is the demo-grade shared secret for the ops endpoints. Empty means ops is
    switched off (the endpoints answer 503). It is hidden from repr() and never logged.
    """

    ops_api_key: str = field(repr=False)
    cors_origin: str = DEFAULT_CORS_ORIGIN
    demo_customer_ids: frozenset[int] = DEFAULT_DEMO_CUSTOMER_IDS


def load_api_settings() -> ApiSettings:
    """Read OPS_API_KEY, AGENT_CORS_ORIGIN and DEMO_CUSTOMER_IDS from the environment.

    OPS_API_KEY is optional here (no key: ops answers 503). Raises RuntimeError, without
    printing any value, for a bad AGENT_CORS_ORIGIN or DEMO_CUSTOMER_IDS.
    """
    load_dotenv()
    origin = os.getenv("AGENT_CORS_ORIGIN", "").strip().rstrip("/") or DEFAULT_CORS_ORIGIN
    if not origin.startswith(("http://", "https://")) or "*" in origin:
        raise RuntimeError("AGENT_CORS_ORIGIN must be one http(s) origin, not a wildcard.")
    raw_ids = os.getenv("DEMO_CUSTOMER_IDS", "").strip()
    ids = DEFAULT_DEMO_CUSTOMER_IDS
    if raw_ids:
        parts = [part.strip() for part in raw_ids.split(",")]
        if not all(part.isdigit() and int(part) > 0 for part in parts):
            raise RuntimeError("DEMO_CUSTOMER_IDS must be positive whole numbers, comma separated.")
        ids = frozenset(int(part) for part in parts)
    return ApiSettings(
        ops_api_key=os.getenv("OPS_API_KEY", ""), cors_origin=origin, demo_customer_ids=ids
    )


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

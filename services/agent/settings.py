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


# ---------- model routing (M7-0) ----------
#
# PRIVACY: free-tier providers may log prompts, and unpaid Gemini usage may be used by Google to
# improve its products and be reviewed by humans. Only fictional demo data may ever be sent to
# them, never real customer data.

PROVIDER_NAMES = ("groq", "gemini")  # ollama: later (comments only in .env.example)
ROUTE_NODES = ("investigate", "respond")  # "clarify" is the investigate reply when no tool ran
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_REQUESTS_PER_MINUTE = 10  # placeholder until the real free-tier number is checked
GEMINI_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")  # sent only if configured
DEFAULT_BREAKER_FAILURES = 3
DEFAULT_BREAKER_COOLDOWN_S = 60.0
DEFAULT_MAX_PROVIDER_ATTEMPTS = 12


@dataclass(frozen=True)
class ProviderSpec:
    """One configured provider. The key is hidden from repr(); the URL is never recorded."""

    name: str  # one of PROVIDER_NAMES
    model: str
    api_key: str = field(repr=False)  # secret
    base_url: str = field(default="", repr=False)  # "" for groq (ChatGroq uses its own)
    requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE
    reasoning_effort: str | None = None  # None: the parameter is not sent at all
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS


@dataclass(frozen=True)
class RouteSettings:
    """Which providers exist, the ordered provider names per graph step, breaker and attempt limits."""

    providers: tuple[ProviderSpec, ...]  # only providers that have a key AND a model
    routes: dict[str, tuple[str, ...]]  # node -> provider names (configured ones only)
    breaker_failures: int = DEFAULT_BREAKER_FAILURES
    breaker_cooldown_s: float = DEFAULT_BREAKER_COOLDOWN_S
    max_provider_attempts: int = DEFAULT_MAX_PROVIDER_ATTEMPTS

    def __post_init__(self) -> None:
        """Reject values that would break the breaker or the attempt budget."""
        if self.breaker_failures < 1 or self.max_provider_attempts < 1:
            raise ValueError("breaker_failures and max_provider_attempts must be at least 1")
        if self.breaker_cooldown_s <= 0:
            raise ValueError("breaker_cooldown_s must be positive")


def _int_env(name: str, default: int) -> int:
    """A positive whole number from the environment (the bad value is never echoed)."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or int(raw) < 1:
        raise RuntimeError(f"{name} must be a positive whole number.")
    return int(raw)


def _groq_spec() -> ProviderSpec | None:
    """Groq from the existing GROQ_* variables, or None if the key or model is missing."""
    api_key = os.getenv("GROQ_API_KEY", "")
    model = os.getenv("GROQ_MODEL", "").strip()
    if not api_key or not model:
        return None
    effort = os.getenv("GROQ_REASONING_EFFORT", "").strip().lower() or DEFAULT_REASONING_EFFORT
    if effort not in REASONING_EFFORTS:
        raise RuntimeError(f"GROQ_REASONING_EFFORT must be one of: {', '.join(REASONING_EFFORTS)}.")
    return ProviderSpec(
        name="groq",
        model=model,
        api_key=api_key,
        requests_per_minute=_int_env("GROQ_REQUESTS_PER_MINUTE", DEFAULT_REQUESTS_PER_MINUTE),
        reasoning_effort=effort,
        max_output_tokens=_int_env("GROQ_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
    )


def _gemini_spec() -> ProviderSpec | None:
    """Gemini (OpenAI-compatible endpoint), or None if the key or model is missing.

    There is no default model: GEMINI_MODEL must come from the environment. reasoning_effort
    is sent only when GEMINI_REASONING_EFFORT is set; nothing assumes reasoning can be turned off.
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not api_key or not model:
        return None
    effort = os.getenv("GEMINI_REASONING_EFFORT", "").strip().lower() or None
    if effort is not None and effort not in GEMINI_REASONING_EFFORTS:
        raise RuntimeError(
            f"GEMINI_REASONING_EFFORT must be one of: {', '.join(GEMINI_REASONING_EFFORTS)}."
        )
    base_url = os.getenv("GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL
    if not base_url.startswith(("http://", "https://")):
        raise RuntimeError("GEMINI_BASE_URL must start with http:// or https://.")
    return ProviderSpec(
        name="gemini",
        model=model,
        api_key=api_key,
        base_url=base_url,
        requests_per_minute=_int_env(
            "GEMINI_REQUESTS_PER_MINUTE", DEFAULT_GEMINI_REQUESTS_PER_MINUTE
        ),
        reasoning_effort=effort,
        max_output_tokens=_int_env("GEMINI_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
    )


def _route(node: str, configured: tuple[str, ...]) -> tuple[str, ...]:
    """The provider names for one step: LLM_ROUTE_<NODE> (comma list) or all, minus unconfigured."""
    raw = os.getenv(f"LLM_ROUTE_{node.upper()}", "").strip().lower()
    if not raw:
        return configured
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names or any(name not in PROVIDER_NAMES for name in names):
        raise RuntimeError(
            f"LLM_ROUTE_{node.upper()} must be provider names ({', '.join(PROVIDER_NAMES)}), "
            "comma separated."
        )
    ordered = dict.fromkeys(names)  # drop duplicates, keep order
    return tuple(name for name in ordered if name in configured)


def load_route_settings() -> RouteSettings:
    """Read the routing settings from the environment. Never makes a request.

    A provider with no key or no model is skipped silently (no error). With no provider
    configured at all this still returns (empty providers); the caller decides what to do.
    Optional: LLM_ROUTE_INVESTIGATE and LLM_ROUTE_RESPOND (provider names, comma separated;
    default is every configured provider, Groq first), LLM_BREAKER_FAILURES (3),
    LLM_BREAKER_COOLDOWN_S (60) and LLM_MAX_PROVIDER_ATTEMPTS (12).
    Raises RuntimeError, without printing any value, for a bad setting.
    """
    load_dotenv()
    providers = tuple(spec for spec in (_groq_spec(), _gemini_spec()) if spec is not None)
    configured = tuple(spec.name for spec in providers)
    raw_cooldown = os.getenv("LLM_BREAKER_COOLDOWN_S", "").strip()
    cooldown = DEFAULT_BREAKER_COOLDOWN_S
    if raw_cooldown:
        try:
            cooldown = float(raw_cooldown)
        except ValueError:
            raise RuntimeError("LLM_BREAKER_COOLDOWN_S must be a positive number.") from None
        if not cooldown > 0 or cooldown == float("inf"):
            raise RuntimeError("LLM_BREAKER_COOLDOWN_S must be a positive number.")
    return RouteSettings(
        providers=providers,
        routes={node: _route(node, configured) for node in ROUTE_NODES},
        breaker_failures=_int_env("LLM_BREAKER_FAILURES", DEFAULT_BREAKER_FAILURES),
        breaker_cooldown_s=cooldown,
        max_provider_attempts=_int_env("LLM_MAX_PROVIDER_ATTEMPTS", DEFAULT_MAX_PROVIDER_ATTEMPTS),
    )


DEFAULT_CORS_ORIGIN = "http://localhost:5173"  # the local React dev server (Vite)
DEFAULT_DEMO_CUSTOMER_IDS = frozenset({1, 2, 3})  # the seeded demo customers


@dataclass(frozen=True)
class ApiSettings:
    """Settings of the Agent API (M5-7).

    The ops console uses per-person operator accounts (see services/agent/auth). The three
    ops_* numbers below are the sign-in rules; the defaults are what the app uses.
    """

    cors_origin: str = DEFAULT_CORS_ORIGIN
    demo_customer_ids: frozenset[int] = DEFAULT_DEMO_CUSTOMER_IDS
    trace_enabled: bool = True  # AGENT_TRACE_ENABLED: False makes every reply carry trace=null
    ops_session_ttl_s: int = 8 * 3600  # an operator sign-in lasts this long, then must be repeated
    ops_max_failed_logins: int = 5  # wrong passwords in a row before the account is locked
    ops_lockout_s: int = 15 * 60  # how long a locked account stays locked


_FALSE_FLAGS = frozenset({"0", "false", "off", "no"})
_TRUE_FLAGS = frozenset({"1", "true", "on", "yes"})


def parse_trace_flag(raw: str) -> bool:
    """AGENT_TRACE_ENABLED: empty means on (the default). Raises RuntimeError, without the value, if unclear."""
    value = raw.strip().lower()
    if not value or value in _TRUE_FLAGS:
        return True
    if value in _FALSE_FLAGS:
        return False
    raise RuntimeError("AGENT_TRACE_ENABLED must be one of: 1, true, on, yes, 0, false, off, no.")


def load_api_settings() -> ApiSettings:
    """Read AGENT_CORS_ORIGIN, DEMO_CUSTOMER_IDS and AGENT_TRACE_ENABLED from the environment.

    Raises RuntimeError, without printing any value, for a bad AGENT_CORS_ORIGIN or DEMO_CUSTOMER_IDS.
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
        cors_origin=origin,
        demo_customer_ids=ids,
        trace_enabled=parse_trace_flag(os.getenv("AGENT_TRACE_ENABLED", "")),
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

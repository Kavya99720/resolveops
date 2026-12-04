"""A generic OpenAI-compatible chat adapter (M7-0 task 2), built on httpx.

Groq, Gemini (its OpenAI-compatible endpoint) and Ollama all speak the OpenAI chat-completions
protocol, so a second provider is configuration (ProviderSpec), not a new SDK.

OpenAICompatChat fits the existing ChatModel protocol (invoke, bind_tools, bind), so the code in
groq_client.py (rate limiter, retries, truncated-reply retry, classify_error, provider_code,
capture_400) works on it unchanged. It is NOT used for Groq in M7-0: Groq keeps ChatGroq.

PRIVACY: free-tier providers may log prompts, and unpaid Gemini usage may be used by Google to
improve its products and be reviewed by humans. Only fictional demo data may ever be sent to
them, never real customer data. This adapter sends only the messages and tool schemas it is given.

The API key lives in one private attribute. It is never in repr(), str() or any error text.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from services.agent.settings import ProviderSpec

# Providers whose tool schemas are sent exactly as tool_schemas() builds them (as today).
SANITIZE_EXEMPT = frozenset({"groq"})

# Thought signatures (Gemini 3). These providers reject a history whose function calls carry no
# signature (HTTP 400, "missing a thought_signature"). A signature they gave us is kept in
# AIMessage.additional_kwargs[SIGNATURES_KEY] = {tool call id: signature} and sent back unchanged.
# A call that has none (for example one made by Groq earlier in the same turn) gets the documented
# dummy value on the FIRST call of its assistant message only. Groq never uses this adapter.
SIGNATURE_PROVIDERS = frozenset({"gemini"})
DUMMY_SIGNATURE = "skip_thought_signature_validator"
SIGNATURES_KEY = "thought_signatures"
MAX_SIGNATURE_CHARS = 65536  # a longer value is not kept (never cut: a cut signature is invalid)
INVALID_CALL_NAME = "invalid_call"  # name for a replayed call that had none

# ---------- schema sanitiser ----------
#
# Pydantic's JSON Schema carries extras that some providers reject. For non-Groq providers only,
# we rewrite the SYNTAX, never the meaning. Removed keywords and why:
#   title                 pure documentation noise (the model never needs it)
#   default               noise; optional fields are simply left out of "required"
#   examples, $schema     noise
#   additionalProperties  some providers reject it. Our own code still rejects unknown arguments
#                         (extra="forbid" in _dispatch), so nothing becomes more permissive
#   $defs / definitions   inlined where they are referenced ($ref), then dropped
#   anyOf [X, null]       becomes X. The field stays optional (not in "required") and our own
#                         validation still accepts null
# Kept: type, description, properties, required, items, enum, min/max keywords. The descriptions
# of action_type and reason stay, and both stay plain strings (see ProposeActionArgs).
#
# CAVEAT: we cannot verify Gemini's accepted keyword subset from here. scripts/provider_probe.py
# (M7-0 task 5) is the real check. Keywords such as exclusiveMinimum (on refund_id) are kept
# because dropping them would change meaning; the probe will show whether a provider rejects them.

_DROP_KEYWORDS = frozenset({"title", "default", "examples", "$schema", "additionalProperties"})
_DEFS_KEYWORDS = ("$defs", "definitions")
_NULL_TYPE: dict[str, Any] = {"type": "null"}


def _inline_ref(node: dict[str, Any], defs: Mapping[str, Any], seen: tuple[str, ...]) -> dict[str, Any]:
    """Replace a local $ref by (a sanitised copy of) its definition. Siblings of $ref win."""
    ref = node["$ref"]
    name = ref.rsplit("/", 1)[-1] if isinstance(ref, str) else ""
    local = isinstance(ref, str) and ref.startswith(("#/$defs/", "#/definitions/"))
    if not local or name not in defs or name in seen:
        raise ValueError("unsupported or recursive $ref in a tool schema")
    target = _walk(defs[name], defs, (*seen, name))
    extras = {k: v for k, v in node.items() if k != "$ref"}
    return {**target, **_walk(extras, defs, seen)}


def _walk(node: Any, defs: Mapping[str, Any], seen: tuple[str, ...]) -> Any:
    """Sanitise one schema node (structure-aware: property NAMES are never filtered)."""
    if not isinstance(node, dict):
        return copy.deepcopy(node)
    if "$ref" in node:
        return _inline_ref(node, defs, seen)
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _DROP_KEYWORDS or key in _DEFS_KEYWORDS:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _walk(sub, defs, seen) for name, sub in value.items()}
        elif key == "items":
            out[key] = _walk(value, defs, seen)
        elif key == "anyOf" and isinstance(value, list):
            out[key] = [_walk(option, defs, seen) for option in value]
        else:
            out[key] = copy.deepcopy(value)
    options = out.get("anyOf")
    if isinstance(options, list):
        kept = [option for option in options if option != _NULL_TYPE]
        if len(kept) == 1:  # anyOf [X, null] -> X; the parent's own keys (description) win
            rest = {k: v for k, v in out.items() if k != "anyOf"}
            return {**kept[0], **rest}
        if kept:
            out["anyOf"] = kept
    return out


def sanitize_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A provider-friendly copy of one JSON Schema (tool parameters). The input is not changed."""
    defs: dict[str, Any] = {}
    for keyword in _DEFS_KEYWORDS:
        defs.update(schema.get(keyword) or {})
    result = _walk(dict(schema), defs, ())
    assert isinstance(result, dict)
    return result


def sanitize_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sanitise the "parameters" of every OpenAI-style tool schema. Inputs are not changed."""
    cleaned: list[dict[str, Any]] = []
    for tool in tools:
        copy_of = copy.deepcopy(dict(tool))
        function = copy_of.get("function")
        if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
            function["parameters"] = sanitize_schema(function["parameters"])
        cleaned.append(copy_of)
    return cleaned


# ---------- errors ----------


@dataclass(frozen=True)
class ErrorResponse:
    """The only parts of an HTTP error response we keep: the status and Retry-After."""

    status_code: int
    headers: dict[str, str]


class ProviderHttpError(Exception):
    """An HTTP status >= 400 from the provider.

    Shaped like the SDK errors the existing code reads: `.status_code`, `.response.headers`
    (lower-case "retry-after") and `.body` (the parsed JSON error object, in memory only).
    The message is fixed: no URL, no header, no key, no provider text.
    """

    def __init__(self, status_code: int, headers: dict[str, str], body: dict[str, Any]) -> None:
        super().__init__(f"the provider answered with HTTP {status_code}")
        self.status_code = status_code
        self.response = ErrorResponse(status_code, headers)
        self.body = body


def _error_body(response: httpx.Response) -> dict[str, Any]:
    """The parsed JSON error object, or {} if the body is not a JSON object."""
    try:
        data = response.json()
    except ValueError:
        return {}
    if isinstance(data, list) and data:  # Gemini sometimes wraps the error in a list
        data = data[0]
    return data if isinstance(data, dict) else {}


def _http_error(response: httpx.Response) -> ProviderHttpError:
    headers: dict[str, str] = {}
    retry_after = response.headers.get("retry-after")
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return ProviderHttpError(response.status_code, headers, _error_body(response))


# ---------- message conversion ----------


class _IdSource:
    """Makes unique call_N ids for tool calls the provider sent without one (shared by copies)."""

    def __init__(self) -> None:
        self._n = 0
        self._lock = threading.Lock()

    def next(self) -> str:
        with self._lock:
            self._n += 1
            return f"call_{self._n}"


def _content_text(content: Any) -> str:
    """Text of a message content (a string, or a list of strings and text blocks)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _args_text(args: Any) -> str:
    """Tool-call arguments as the JSON text OpenAI expects (a malformed string is passed on as is)."""
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def _signature_of(raw: Any) -> str | None:
    """The thought signature in a reply's tool call (extra_content.google.thought_signature), if any."""
    extra = raw.get("extra_content") if isinstance(raw, dict) else None
    google = extra.get("google") if isinstance(extra, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    ok = isinstance(signature, str) and 0 < len(signature) <= MAX_SIGNATURE_CHARS
    return signature if ok else None


def _signature_extra(signature: str) -> dict[str, Any]:
    """The extra_content object that carries a thought signature inside a tool call."""
    return {"google": {"thought_signature": signature}}


def _assistant_dict(message: AIMessage, signatures: bool = False) -> dict[str, Any]:
    """An assistant message, with valid and invalid tool calls (so every ToolMessage has a partner).

    signatures=True is for providers that check thought signatures (see SIGNATURE_PROVIDERS):
    - a saved real signature is sent back unchanged and never replaced;
    - the first call, if it has none, gets the dummy signature (later calls get none);
    - a call whose arguments were malformed is replayed with "{}" arguments, so the provider never
      receives broken JSON (our tool result for it is already the "invalid input" error).
    Without it the output is exactly what it always was.
    """
    saved = message.additional_kwargs.get(SIGNATURES_KEY) if signatures else None
    saved = saved if isinstance(saved, dict) else {}
    pairs = [(c, False) for c in message.tool_calls] + [(c, True) for c in message.invalid_tool_calls]
    calls: list[dict[str, Any]] = []
    for index, (call, invalid) in enumerate(pairs):
        call_id = call.get("id") or f"call_{index}"  # the same fallback id nodes.py uses
        if signatures:
            name = call.get("name") or INVALID_CALL_NAME
            arguments = "{}" if invalid else _args_text(call.get("args") or {})
        else:
            name = call.get("name") or ""
            arguments = _args_text(call.get("args") if call.get("args") is not None else {})
        entry: dict[str, Any] = {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        if signatures:
            real = saved.get(call_id)
            if isinstance(real, str) and real:
                entry["extra_content"] = _signature_extra(real)
            elif index == 0:
                entry["extra_content"] = _signature_extra(DUMMY_SIGNATURE)
        calls.append(entry)
    out: dict[str, Any] = {"role": "assistant", "content": _content_text(message.content)}
    if calls:
        out["tool_calls"] = calls
    return out


def to_openai_messages(
    messages: Sequence[BaseMessage], *, signatures: bool = False
) -> list[dict[str, Any]]:
    """LangChain messages (system, human, AI with tool calls, tool results) -> OpenAI dicts.

    Every message has only the keys role, content, tool_calls and tool_call_id (a signature, when
    one is sent, lives inside a tool call as extra_content). signatures: see _assistant_dict.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            out.append({"role": "system", "content": _content_text(message.content)})
        elif isinstance(message, HumanMessage):
            out.append({"role": "user", "content": _content_text(message.content)})
        elif isinstance(message, AIMessage):
            out.append(_assistant_dict(message, signatures))
        elif isinstance(message, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": _content_text(message.content),
                }
            )
        else:
            raise TypeError(f"unsupported message type: {type(message).__name__}")
    return out


# ---------- response parsing ----------


def _usage_metadata(usage: Any) -> dict[str, int] | None:
    """input/output/total token counts when the provider reported them."""
    if not isinstance(usage, dict):
        return None
    tokens_in, tokens_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in (tokens_in, tokens_out)):
        return None
    total = usage.get("total_tokens")
    if not isinstance(total, int) or isinstance(total, bool):
        total = tokens_in + tokens_out
    return {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": total}


def _split_tool_calls(
    raw_calls: Any, ids: _IdSource, signatures: dict[str, str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Valid and invalid tool calls. Bad argument JSON becomes an invalid call, never an exception.

    When `signatures` is given, any thought signature of a call is stored in it under the call's id.
    """
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for raw in raw_calls if isinstance(raw_calls, list) else []:
        function = raw.get("function") if isinstance(raw, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name") if isinstance(function.get("name"), str) else None
        call_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else ids.next()
        signature = _signature_of(raw)
        if signature is not None and signatures is not None:
            signatures[call_id] = signature
        args = function.get("arguments")
        if isinstance(args, str):
            text = args.strip()
            try:
                parsed: Any = json.loads(text) if text else {}  # "" = a tool with no arguments
            except ValueError:
                parsed = None
        else:
            parsed = args if args is not None else {}
        if isinstance(parsed, dict):
            valid.append({"name": name or "", "args": parsed, "id": call_id, "type": "tool_call"})
        else:
            invalid.append(
                {
                    "name": name,
                    "args": args if isinstance(args, str) else _args_text(args),
                    "id": call_id,
                    "error": "The tool call arguments were not a JSON object.",
                    "type": "invalid_tool_call",
                }
            )
    return valid, invalid


def parse_completion(data: Mapping[str, Any], ids: _IdSource) -> AIMessage:
    """A chat-completions JSON body -> the AIMessage shape the graph already uses.

    No choices (for example a provider-side block) gives an empty message; the graph already
    treats an empty reply as a failure.
    """
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    text = content if isinstance(content, str) else _content_text(content)
    signatures: dict[str, str] = {}
    valid, invalid = _split_tool_calls(message.get("tool_calls"), ids, signatures)
    finish = choice.get("finish_reason")
    usage = _usage_metadata(data.get("usage"))
    return AIMessage(
        content=text,
        tool_calls=valid,
        invalid_tool_calls=invalid,
        additional_kwargs={SIGNATURES_KEY: signatures} if signatures else {},
        response_metadata={"finish_reason": finish} if isinstance(finish, str) else {},
        usage_metadata=usage,  # type: ignore[arg-type]
    )


# ---------- the chat model ----------


class OpenAICompatChat:
    """A ChatModel for any OpenAI-compatible endpoint. `bind` and `bind_tools` return copies."""

    def __init__(
        self,
        spec: ProviderSpec,
        *,
        timeout_s: float,
        max_output_tokens: int,
        client: httpx.Client | None = None,
    ) -> None:
        """Make the adapter. Nothing is requested here. Tests pass an httpx.Client with a MockTransport."""
        if timeout_s <= 0 or max_output_tokens < 1:
            raise ValueError("timeout_s and max_output_tokens must be positive")
        self._provider = spec.name
        self._model = spec.model
        self._url = spec.base_url.rstrip("/") + "/chat/completions"
        self._api_key = spec.api_key  # private: never in repr, str or errors
        self._spec_effort = spec.reasoning_effort
        self._timeout_s = timeout_s
        self._max_tokens = max_output_tokens
        self._http = client or httpx.Client()
        self._ids = _IdSource()
        self._tools: list[dict[str, Any]] | None = None
        self._effort_override: str | None = None

    def __repr__(self) -> str:
        """Provider and model name only."""
        return f"OpenAICompatChat(provider={self._provider!r}, model={self._model!r})"

    __str__ = __repr__

    def _derive(self, **changes: Any) -> OpenAICompatChat:
        """A copy sharing the HTTP client, key and id source, with some fields replaced."""
        other = copy.copy(self)
        for name, value in changes.items():
            setattr(other, name, value)
        return other

    def bind_tools(self, tools: Sequence[dict[str, Any]], **kwargs: Any) -> OpenAICompatChat:
        """A copy that sends these tools (sanitised, except for exempt providers like Groq)."""
        prepared = (
            [copy.deepcopy(dict(t)) for t in tools]
            if self._provider in SANITIZE_EXEMPT
            else sanitize_tools(tools)
        )
        return self.bind(**kwargs)._derive(_tools=prepared)

    def bind(self, **kwargs: Any) -> OpenAICompatChat:
        """A copy with request overrides. Only reasoning_effort is supported."""
        unknown = set(kwargs) - {"reasoning_effort"}
        if unknown:
            raise TypeError("bind() only supports reasoning_effort")
        effort = kwargs.get("reasoning_effort")
        return self._derive(_effort_override=effort if isinstance(effort, str) else None)

    def _effort(self) -> str | None:
        """reasoning_effort to send. Only when the provider is configured with one: we never assume
        a provider can switch reasoning off or accepts the parameter, so a per-call override is
        ignored when the spec has none."""
        if self._spec_effort is None:
            return None
        return self._effort_override or self._spec_effort

    def _body(self, messages: Sequence[BaseMessage]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": to_openai_messages(
                messages, signatures=self._provider in SIGNATURE_PROVIDERS
            ),
            "max_tokens": self._max_tokens,
            "temperature": 0,  # the same as the ChatGroq client uses
        }
        effort = self._effort()
        if effort is not None:
            body["reasoning_effort"] = effort
        if self._tools:
            body["tools"] = self._tools
            body["tool_choice"] = "auto"
        return body

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        """Send the messages, return the reply. HTTP errors raise ProviderHttpError; httpx timeouts
        and connection errors propagate as they are (the existing code classifies them by name)."""
        response = self._http.post(
            self._url,
            json=self._body(messages),
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout_s,
        )
        if response.status_code >= 400:
            raise _http_error(response)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            # A 200 with a body that is not a JSON object is a broken provider, not our request.
            raise ProviderHttpError(502, {}, {})
        return parse_completion(data, self._ids)

    def close(self) -> None:
        """Close the HTTP client."""
        self._http.close()

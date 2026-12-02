"""Unit tests for the OpenAI-compatible adapter and the schema sanitiser.

httpx.MockTransport only: no network, no real key, no .env.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from services.agent.llm.groq_client import (
    LlmClient,
    LlmError,
    _retry_after_s,
    _usage,
    classify_error,
    is_truncated,
    provider_code,
    provider_detail,
    tool_schemas,
)
from services.agent.llm.openai_compat import (
    OpenAICompatChat,
    ProviderHttpError,
    sanitize_schema,
    sanitize_tools,
    to_openai_messages,
)
from services.agent.settings import LlmSettings, ProviderSpec
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import ListRecorder, LlmStatus

KEY = "AIza-test-key-0123456789abcdef-SECRET"
BASE = "https://example.invalid/v1beta/openai/"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

Handler = Callable[[httpx.Request], httpx.Response]


# ---------- helpers ----------


def spec(name: str = "gemini", effort: str | None = None) -> ProviderSpec:
    return ProviderSpec(name=name, model="test-model", api_key=KEY, base_url=BASE, reasoning_effort=effort)


def make_chat(
    handler: Handler, *, name: str = "gemini", effort: str | None = None, max_tokens: int = 512
) -> OpenAICompatChat:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatChat(spec(name, effort), timeout_s=5.0, max_output_tokens=max_tokens, client=client)


def completion(
    content: str | None = "hi",
    tool_calls: list[dict[str, Any]] | None = None,
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return body


def fn_call(name: str, arguments: Any, call_id: str | None = None) -> dict[str, Any]:
    raw: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        raw["id"] = call_id
    return raw


class Recorder:
    """A handler that plays a script of responses/exceptions and remembers the requests."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def body(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def ok(**kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=completion(**kwargs))


def fail(status: int, body: Any = None, headers: dict[str, str] | None = None) -> httpx.Response:
    if body is None:
        return httpx.Response(status, headers=headers)
    if isinstance(body, str):
        return httpx.Response(status, text=body, headers=headers)
    return httpx.Response(status, json=body, headers=headers)


def raised(chat: OpenAICompatChat) -> Exception:
    with pytest.raises(Exception) as info:
        chat.invoke([HumanMessage(content="hello")])
    return info.value  # type: ignore[return-value]


# ---------- message conversion ----------


def test_messages_convert_to_openai_dicts() -> None:
    messages = [
        SystemMessage(content="be nice"),
        HumanMessage(content="where is DM-1?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "get_order", "args": {"order_id": "DM-1"}, "id": "c1", "type": "tool_call"}],
        ),
        ToolMessage(content='{"status":"SHIPPED"}', tool_call_id="c1"),
        AIMessage(content="It is on the way."),
    ]
    assert to_openai_messages(messages) == [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "where is DM-1?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": '{"order_id": "DM-1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"status":"SHIPPED"}'},
        {"role": "assistant", "content": "It is on the way."},
    ]


def test_invalid_tool_calls_are_sent_back_so_every_tool_message_has_a_partner() -> None:
    message = AIMessage(
        content="",
        invalid_tool_calls=[{"name": "get_order", "args": "{bad", "id": None, "error": "x", "type": "invalid_tool_call"}],
    )
    (assistant,) = to_openai_messages([message])
    (call,) = assistant["tool_calls"]
    assert call["id"] == "call_0"  # the same fallback id nodes.py gives its ToolMessage
    assert call["function"] == {"name": "get_order", "arguments": "{bad"}


def test_list_content_blocks_become_text() -> None:
    message = AIMessage(content=[{"type": "text", "text": "a"}, "b", {"type": "image", "x": 1}])
    assert to_openai_messages([message])[0]["content"] == "ab"


def test_unknown_message_type_is_refused() -> None:
    with pytest.raises(TypeError):
        to_openai_messages([object()])  # type: ignore[list-item]


def test_round_trip_request_and_reply() -> None:
    handler = Recorder(ok(content="", tool_calls=[fn_call("get_order", '{"order_id":"DM-1"}', "abc")], finish="tool_calls"))
    chat = make_chat(handler)
    reply = chat.invoke([SystemMessage(content="s"), HumanMessage(content="u")])
    body = handler.body()
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert "tools" not in body and "tool_choice" not in body  # no tools bound
    assert reply.tool_calls == [
        {"name": "get_order", "args": {"order_id": "DM-1"}, "id": "abc", "type": "tool_call"}
    ]
    assert reply.response_metadata["finish_reason"] == "tool_calls"


# ---------- request shape ----------


def test_request_url_headers_and_max_tokens() -> None:
    handler = Recorder(ok())
    make_chat(handler, max_tokens=321).invoke([HumanMessage(content="u")])
    request = handler.requests[0]
    assert str(request.url) == BASE + "chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert handler.body()["max_tokens"] == 321


def test_tools_bound_send_tools_and_tool_choice_auto() -> None:
    handler = Recorder(ok())
    chat = make_chat(handler).bind_tools(tool_schemas(TOOL_SPECS))
    chat.invoke([HumanMessage(content="u")])
    body = handler.body()
    assert body["tool_choice"] == "auto"
    assert {t["function"]["name"] for t in body["tools"]} == {name for name, _d, _m in TOOL_SPECS}


def test_reasoning_effort_is_sent_only_when_the_spec_has_one() -> None:
    none_handler = Recorder(ok(), ok())
    chat = make_chat(none_handler, effort=None)
    chat.invoke([HumanMessage(content="u")])
    chat.bind(reasoning_effort="low").invoke([HumanMessage(content="u")])  # the retry override
    assert "reasoning_effort" not in none_handler.body(0)
    assert "reasoning_effort" not in none_handler.body(1)  # never assumed, even on an override

    set_handler = Recorder(ok(), ok())
    chat = make_chat(set_handler, effort="medium")
    chat.invoke([HumanMessage(content="u")])
    chat.bind(reasoning_effort="low").invoke([HumanMessage(content="u")])
    assert set_handler.body(0)["reasoning_effort"] == "medium"
    assert set_handler.body(1)["reasoning_effort"] == "low"


def test_bind_rejects_unknown_parameters() -> None:
    with pytest.raises(TypeError):
        make_chat(Recorder()).bind(temperature=1)


def test_bind_returns_a_copy_and_leaves_the_original_unchanged() -> None:
    handler = Recorder(ok())
    chat = make_chat(handler)
    chat.bind_tools(tool_schemas(TOOL_SPECS))
    chat.invoke([HumanMessage(content="u")])
    assert "tools" not in handler.body()


# ---------- response parsing ----------


def test_tool_calls_with_and_without_ids() -> None:
    handler = Recorder(
        ok(
            content=None,
            tool_calls=[
                fn_call("a", '{"x":1}', "abc"),
                fn_call("b", "{}"),  # no id
                fn_call("c", "", ""),  # empty id and empty arguments (a tool with no arguments)
            ],
        ),
        ok(tool_calls=[fn_call("d", {"y": 2})]),  # arguments already an object; no id
    )
    chat = make_chat(handler)
    first = chat.invoke([HumanMessage(content="u")])
    assert [c["id"] for c in first.tool_calls] == ["abc", "call_1", "call_2"]
    assert [c["args"] for c in first.tool_calls] == [{"x": 1}, {}, {}]
    assert first.content == ""
    second = chat.bind_tools(tool_schemas(TOOL_SPECS)).invoke([HumanMessage(content="u")])
    assert second.tool_calls[0]["id"] == "call_3"  # unique across calls, shared by copies
    assert second.tool_calls[0]["args"] == {"y": 2}


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", '"text"', "42"])
def test_bad_argument_json_becomes_an_invalid_tool_call_not_an_exception(arguments: str) -> None:
    handler = Recorder(ok(tool_calls=[fn_call("get_order", arguments, "c9")]))
    reply = make_chat(handler).invoke([HumanMessage(content="u")])
    assert reply.tool_calls == []
    (invalid,) = reply.invalid_tool_calls
    assert (invalid["name"], invalid["args"], invalid["id"]) == ("get_order", arguments, "c9")


def test_usage_is_mapped() -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    reply = make_chat(Recorder(ok(usage=usage))).invoke([HumanMessage(content="u")])
    assert reply.usage_metadata == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert _usage(reply) == (10, 5)


def test_usage_total_is_computed_and_missing_usage_is_none() -> None:
    usage = {"prompt_tokens": 7, "completion_tokens": 3}
    reply = make_chat(Recorder(ok(usage=usage))).invoke([HumanMessage(content="u")])
    assert reply.usage_metadata is not None and reply.usage_metadata["total_tokens"] == 10
    bare = make_chat(Recorder(ok())).invoke([HumanMessage(content="u")])
    assert bare.usage_metadata is None
    assert _usage(bare) == (None, None)


def test_finish_reason_length_is_the_truncated_case_the_existing_code_detects() -> None:
    reply = make_chat(Recorder(ok(content="", finish="length", usage={"prompt_tokens": 5, "completion_tokens": 40}))).invoke(
        [HumanMessage(content="u")]
    )
    assert reply.response_metadata["finish_reason"] == "length"
    assert is_truncated(reply, 512) is True
    done = make_chat(Recorder(ok(content="", finish="stop", usage={"prompt_tokens": 5, "completion_tokens": 3}))).invoke(
        [HumanMessage(content="u")]
    )
    assert is_truncated(done, 512) is False


def test_no_choices_gives_an_empty_message() -> None:
    chat = make_chat(Recorder(httpx.Response(200, json={"choices": []})))
    reply = chat.invoke([HumanMessage(content="u")])
    assert reply.content == "" and reply.tool_calls == []


def test_a_200_that_is_not_a_json_object_is_a_server_error() -> None:
    error = raised(make_chat(Recorder(httpx.Response(200, text="<html>"))))
    assert isinstance(error, ProviderHttpError)
    assert classify_error(error) == (LlmStatus.UNAVAILABLE, "http_502", True)


# ---------- errors: shaped for the existing classification ----------


def test_429_with_retry_after() -> None:
    error = raised(make_chat(Recorder(fail(429, {"error": {"message": "slow down"}}, {"Retry-After": "3"}))))
    assert isinstance(error, ProviderHttpError)
    assert classify_error(error) == (LlmStatus.RATE_LIMITED, "http_429", True)
    assert _retry_after_s(error) == 3.0


def test_500_is_a_retryable_server_error() -> None:
    error = raised(make_chat(Recorder(fail(500, "oops, not json"))))
    assert classify_error(error) == (LlmStatus.UNAVAILABLE, "http_500", True)
    assert error.body == {}  # type: ignore[attr-defined]
    assert _retry_after_s(error) is None


def test_400_with_a_provider_error_code() -> None:
    body = {
        "error": {
            "message": "Failed to call a function",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
            "failed_generation": "<function=x>",
        }
    }
    error = raised(make_chat(Recorder(fail(400, body))))
    assert classify_error(error) == (LlmStatus.BAD_REQUEST, "http_400", False)
    assert provider_code(error) == "tool_use_failed"
    detail = provider_detail(error)
    assert detail is not None and "Failed to call a function" in detail


def test_400_with_a_list_wrapped_error_body() -> None:
    body = [{"error": {"code": 400, "message": "bad schema", "status": "INVALID_ARGUMENT"}}]
    error = raised(make_chat(Recorder(fail(400, body))))
    assert classify_error(error) == (LlmStatus.BAD_REQUEST, "http_400", False)
    assert provider_code(error) is None  # numeric code: not in the fixed vocabulary
    assert provider_detail(error) == "message: bad schema"


@pytest.mark.parametrize("status", [401, 403, 404])
def test_key_and_model_problems_are_misconfigured(status: int) -> None:
    error = raised(make_chat(Recorder(fail(status, {"error": {"message": "nope"}}))))
    assert classify_error(error) == (LlmStatus.MISCONFIGURED, f"http_{status}", False)


def test_timeout_and_connection_errors_map_to_network_error() -> None:
    for exc in (httpx.ReadTimeout("timed out"), httpx.ConnectError("refused")):
        error = raised(make_chat(Recorder(exc)))
        assert error is exc
        assert classify_error(error) == (LlmStatus.UNAVAILABLE, "network_error", True)


def test_error_only_keeps_retry_after_from_the_headers() -> None:
    headers = {"Retry-After": "2", "Set-Cookie": "session=secret", "X-Other": "x"}
    error = raised(make_chat(Recorder(fail(429, {"error": {}}, headers))))
    assert error.response.headers == {"retry-after": "2"}  # type: ignore[attr-defined]


# ---------- the key never leaks ----------


def test_key_is_not_in_repr_or_str() -> None:
    chat = make_chat(Recorder())
    bound = chat.bind_tools(tool_schemas(TOOL_SPECS)).bind(reasoning_effort="low")
    for item in (chat, bound):
        assert KEY not in repr(item) and KEY not in str(item)
        assert BASE not in repr(item)  # the URL is not shown either
    assert "gemini" in repr(chat) and "test-model" in repr(chat)


@pytest.mark.parametrize(
    "script",
    [
        fail(401, {"error": {"message": "bad key"}}),
        fail(429, {"error": {}}, {"Retry-After": "1"}),
        fail(500, "oops"),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("refused"),
    ],
)
def test_key_is_not_in_any_raised_error(script: Any) -> None:
    error = raised(make_chat(Recorder(script)))
    assert KEY not in str(error) and KEY not in repr(error)
    assert KEY not in repr(vars(error)) and BASE not in str(error)


# ---------- inside the existing LlmClient, unchanged ----------


def make_client(handler: Handler, **chat_kwargs: Any) -> tuple[LlmClient, ListRecorder, list[float]]:
    sleeps: list[float] = []
    chat = make_chat(handler, **chat_kwargs)
    client = LlmClient(
        chat,
        LlmSettings(model="test-model", api_key=KEY, max_retries=2),
        TOOL_SPECS,
        clock=lambda: 1000.0,
        sleep=sleeps.append,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    return client, ListRecorder(), sleeps


def test_llm_client_retries_a_429_using_retry_after() -> None:
    handler = Recorder(fail(429, {"error": {}}, {"Retry-After": "2"}), ok(content="all good"))
    client, recorder, sleeps = make_client(handler)
    reply = client.for_turn("s1", recorder).call([HumanMessage(content="hi")], node="investigate")
    assert reply.content == "all good"
    assert sleeps == [2.0]
    assert len(handler.requests) == 2
    assert recorder.llm_records[0].status == LlmStatus.OK and recorder.llm_records[0].attempts == 2
    assert "tool_choice" in handler.body(0)  # the tools were bound


@pytest.mark.parametrize("effort", [None, "low"])
def test_llm_client_truncated_retry_then_error(effort: str | None) -> None:
    empty = {"prompt_tokens": 5, "completion_tokens": 512}
    handler = Recorder(
        ok(content="", finish="length", usage=empty), ok(content="", finish="length", usage=empty)
    )
    client, recorder, _sleeps = make_client(handler, effort=effort)
    with pytest.raises(LlmError) as info:
        client.for_turn("s1", recorder).call([HumanMessage(content="hi")], node="respond", with_tools=False)
    assert info.value.reason == "output_truncated"
    assert len(handler.requests) == 2
    for index in (0, 1):
        sent = handler.body(index).get("reasoning_effort")
        assert sent == effort  # absent when the spec has none; never assumed


def test_llm_client_surfaces_tool_use_failed_code() -> None:
    body = {"error": {"type": "invalid_request_error", "code": "tool_use_failed", "message": "m"}}
    client, recorder, _sleeps = make_client(Recorder(fail(400, body)))
    with pytest.raises(LlmError) as info:
        client.for_turn("s1", recorder).call([HumanMessage(content="hi")], node="investigate")
    assert info.value.provider_code == "tool_use_failed"
    assert recorder.llm_records[0].provider_code == "tool_use_failed"


# ---------- schema sanitiser ----------


ALLOWED_KEYWORDS = {
    "type",
    "description",
    "properties",
    "required",
    "items",
    "enum",
    "anyOf",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
}


def keywords(node: Any) -> set[str]:
    """Every schema keyword used in a schema (property NAMES are not keywords)."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key == "properties":
                for sub in value.values():
                    found |= keywords(sub)
            elif key in ("items",):
                found |= keywords(value)
            elif key == "anyOf":
                for option in value:
                    found |= keywords(option)
    return found


def test_sanitiser_keeps_enums_and_descriptions_and_drops_noise() -> None:
    schema = {
        "title": "Args",
        "type": "object",
        "additionalProperties": False,
        "required": ["colour"],
        "properties": {
            "colour": {"type": "string", "enum": ["red", "blue"], "title": "Colour", "description": "pick"},
            "title": {"type": "string", "default": "x"},  # a property NAMED title is kept
        },
    }
    assert sanitize_schema(schema) == {
        "type": "object",
        "required": ["colour"],
        "properties": {
            "colour": {"type": "string", "enum": ["red", "blue"], "description": "pick"},
            "title": {"type": "string"},
        },
    }


def test_sanitiser_inlines_defs_and_refs() -> None:
    schema = {
        "$defs": {"Colour": {"type": "string", "enum": ["red", "blue"], "title": "Colour"}},
        "type": "object",
        "properties": {
            "c": {"$ref": "#/$defs/Colour", "description": "pick one"},
            "d": {"$ref": "#/$defs/Colour"},
        },
    }
    result = sanitize_schema(schema)
    assert "$defs" not in result
    assert result["properties"]["c"] == {"type": "string", "enum": ["red", "blue"], "description": "pick one"}
    assert result["properties"]["d"] == {"type": "string", "enum": ["red", "blue"]}


def test_sanitiser_refuses_a_recursive_or_unknown_ref() -> None:
    loop = {"$defs": {"A": {"properties": {"a": {"$ref": "#/$defs/A"}}}}, "$ref": "#/$defs/A"}
    with pytest.raises(ValueError):
        sanitize_schema(loop)
    with pytest.raises(ValueError):
        sanitize_schema({"properties": {"x": {"$ref": "#/$defs/Missing"}}})


def test_sanitiser_turns_anyof_with_null_into_the_plain_type() -> None:
    schema = {
        "type": "object",
        "properties": {
            "refund_id": {
                "anyOf": [{"type": "integer", "exclusiveMinimum": 0}, {"type": "null"}],
                "default": None,
                "title": "Refund Id",
                "description": "the refund",
            },
            "either": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}]},
        },
    }
    props = sanitize_schema(schema)["properties"]
    assert props["refund_id"] == {"type": "integer", "exclusiveMinimum": 0, "description": "the refund"}
    assert props["either"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_sanitiser_does_not_change_its_input() -> None:
    tools = tool_schemas(TOOL_SPECS)
    before = copy.deepcopy(tools)
    sanitize_tools(tools)
    assert tools == before


def test_propose_action_keeps_plain_string_enums_with_descriptions() -> None:
    (tool,) = [t for t in tool_schemas(TOOL_SPECS) if t["function"]["name"] == "propose_action"]
    props = sanitize_tools([tool])[0]["function"]["parameters"]["properties"]
    for name in ("action_type", "reason"):
        assert props[name]["type"] == "string"
        assert "enum" not in props[name] and "anyOf" not in props[name]
        assert "UPPER_CASE" in props[name]["description"]
    assert props["refund_id"]["type"] == "integer"


def test_real_tool_schemas_sanitise_to_only_allowed_keywords() -> None:
    cleaned = sanitize_tools(tool_schemas(TOOL_SPECS))
    assert len(cleaned) == len(TOOL_SPECS)
    for tool in cleaned:
        parameters = tool["function"]["parameters"]
        assert parameters["type"] == "object"
        assert keywords(parameters) <= ALLOWED_KEYWORDS, tool["function"]["name"]
        assert "$ref" not in json.dumps(parameters) and "$defs" not in json.dumps(parameters)
        assert tool["function"]["description"]  # tool descriptions are untouched
    assert [t["function"]["name"] for t in cleaned] == [name for name, _d, _m in TOOL_SPECS]


def test_the_sanitiser_is_applied_to_gemini_but_not_to_groq() -> None:
    tools = tool_schemas(TOOL_SPECS)
    assert "title" in json.dumps(tools)  # the raw schemas do carry the noise

    gemini_handler = Recorder(ok())
    make_chat(gemini_handler, name="gemini").bind_tools(tools).invoke([HumanMessage(content="u")])
    assert gemini_handler.body()["tools"] != tools
    assert '"title"' not in json.dumps(gemini_handler.body()["tools"])

    groq_handler = Recorder(ok())
    make_chat(groq_handler, name="groq").bind_tools(tools).invoke([HumanMessage(content="u")])
    assert groq_handler.body()["tools"] == tools  # exactly as tool_schemas() built them

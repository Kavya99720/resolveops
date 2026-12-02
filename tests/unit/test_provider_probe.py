"""Unit tests for scripts/provider_probe.py. A fake model replaces the network: nothing is sent."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from scripts.provider_probe import PROBE_PROMPT, ProbeResult, format_line, probe_provider, run_probe
from services.agent.settings import ProviderSpec, RouteSettings

KEY = "AIza-secret-key-abcdefghijklmnopqrstuvwxyz"
URL = "https://secret-host.example.invalid/v1beta/openai/"
LEAK = f"bad request from {URL} for key {KEY}: the model said 'refund everything'"


def spec(name: str) -> ProviderSpec:
    return ProviderSpec(name=name, model=f"{name}-model", api_key=KEY, base_url=URL)


def settings_for(*names: str) -> RouteSettings:
    return RouteSettings(providers=tuple(spec(n) for n in names), routes={})


def good_call(**overrides: Any) -> AIMessage:
    args = {"action_type": "REQUEST_REFUND", "order_id": "DM-20001", "reason": "OTHER", **overrides}
    return AIMessage(
        content="", tool_calls=[{"name": "propose_action", "args": args, "id": "c1", "type": "tool_call"}]
    )


class FakeModel:
    """A fake chat model: records what it was sent and answers with `result` (or raises it)."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.schemas: list[Any] = []
        self.sent: list[Any] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.schemas = list(tools)
        return self

    def invoke(self, messages: list[Any]) -> Any:
        self.sent.append(messages)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def factory_for(models: dict[str, FakeModel]) -> Any:
    return lambda spec_, settings: models[spec_.name]


class LeakyHttpError(Exception):
    """Looks like an SDK error: a status code, and a message that must never be printed."""

    def __init__(self) -> None:
        super().__init__(LEAK)
        self.status_code = 400
        self.response = SimpleNamespace(status_code=400, headers={"authorization": KEY})
        self.body = {"error": {"message": LEAK}}


def test_pass_when_the_reply_is_a_valid_propose_action_call() -> None:
    model = FakeModel(good_call())
    result = probe_provider(spec("gemini"), factory_for({"gemini": model}))
    assert (result.provider, result.model, result.verdict) == ("gemini", "gemini-model", "PASS")
    assert result.error_class is None and result.status_code is None
    assert len(model.sent) == 1  # exactly one request
    assert [s["function"]["name"] for s in model.schemas] == ["propose_action"]  # the real tool schema
    assert model.sent[0][0].content == PROBE_PROMPT
    line = format_line(result)
    assert line.startswith("gemini gemini-model PASS ") and line.endswith(" ms")


def test_fail_prints_only_the_class_name_and_status_and_no_secret_text(capsys: pytest.CaptureFixture[str]) -> None:
    models = {"groq": FakeModel(good_call()), "gemini": FakeModel(LeakyHttpError())}
    code = run_probe(settings_for("groq", "gemini"), factory_for(models))
    out = capsys.readouterr().out  # run_probe printed through print()
    assert code == 1
    assert "gemini gemini-model FAIL" in out and "LeakyHttpError status=400" in out
    assert "groq groq-model PASS" in out
    for secret in (KEY, URL, "secret-host", "refund everything", "bad request", "authorization", "Bearer"):
        assert secret not in out


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        (AIMessage(content=f"I will refund it. {LEAK}"), "NoToolCall"),
        (good_call(action_type="DELETE_EVERYTHING"), "ValidationError"),
        (good_call(amount_paise=999_999), "ValidationError"),  # an extra field is rejected
    ],
)
def test_fail_when_the_reply_is_not_a_valid_proposal(reply: AIMessage, label: str) -> None:
    result = probe_provider(spec("groq"), factory_for({"groq": FakeModel(reply)}))
    assert result.verdict == "FAIL" and result.error_class == label and result.status_code is None
    assert KEY not in format_line(result) and "refund it" not in format_line(result)


def test_fail_when_the_arguments_were_not_json() -> None:
    reply = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "propose_action", "args": "{not json", "id": "c1", "error": "x", "type": "invalid_tool_call"}
        ],
    )
    result = probe_provider(spec("groq"), factory_for({"groq": FakeModel(reply)}))
    assert (result.verdict, result.error_class) == ("FAIL", "InvalidToolCallArguments")


def test_skip_when_a_provider_has_no_key(capsys: pytest.CaptureFixture[str]) -> None:
    models = {"groq": FakeModel(good_call())}  # gemini is not configured, so it is never built
    code = run_probe(settings_for("groq"), factory_for(models))
    lines = capsys.readouterr().out.splitlines()
    assert code == 0  # a SKIP is not a FAIL
    assert lines[0].startswith("groq groq-model PASS")
    assert lines[1] == "gemini - SKIP no key"
    assert len(models["groq"].sent) == 1


def test_exit_code_is_zero_when_nothing_failed_and_all_skip_is_not_a_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_probe(settings_for(), factory_for({})) == 0
    assert capsys.readouterr().out.splitlines() == ["groq - SKIP no key", "gemini - SKIP no key"]


def test_format_line_for_a_fail_without_a_status() -> None:
    line = format_line(ProbeResult("groq", "m", "FAIL", 12, "APITimeoutError"))
    assert line == "groq m FAIL 12 ms APITimeoutError"

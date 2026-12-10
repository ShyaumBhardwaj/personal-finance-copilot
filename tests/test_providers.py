"""Provider adapters, tested against stub SDK clients (no network)."""

import json
from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest

from finance_copilot.gateway import LLMRequest, Message, ProviderError, ToolCall, ToolSpec
from finance_copilot.gateway.providers.anthropic_provider import AnthropicProvider, to_anthropic
from finance_copilot.gateway.providers.openai_provider import OpenAIProvider, to_openai

CONVO = [
    Message(role="system", content="sys"),
    Message(role="user", content="how much on coffee?"),
    Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall("t1", "get_spending_summary", {"start_date": "2026-03-01"}),
            ToolCall("t2", "list_goals", {}),
        ],
    ),
    Message(role="tool", content='{"total": 1}', tool_call_id="t1"),
    Message(role="tool", content='{"error": "x"}', tool_call_id="t2", is_error=True),
]


def test_to_anthropic_merges_tool_results_and_extracts_system():
    system, msgs = to_anthropic(CONVO)
    assert system == "sys"
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["type"] for b in msgs[1]["content"]] == ["tool_use", "tool_use"]
    results = msgs[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert results[1]["is_error"] is True and "is_error" not in results[0]


def test_to_anthropic_replays_native_blocks_and_keeps_alternation():
    native = {
        "provider": "anthropic",
        "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "hi"}],
    }
    msgs = [
        Message(role="user", content="a"),
        Message(role="assistant", content="hi", native=native),
        Message(role="user", content="b"),
        Message(role="user", content="c"),
    ]
    _, out = to_anthropic(msgs)
    assert out[1]["content"] == native["content"]
    assert len(out) == 3 and out[2]["content"][-1] == {"type": "text", "text": "c"}


def test_to_openai_shapes():
    out = to_openai(CONVO)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "tool"]
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"start_date": "2026-03-01"}
    assert out[4]["content"].startswith("ERROR:")


class _Block(SimpleNamespace):
    def model_dump(self, exclude_none=True):
        return {k: v for k, v in vars(self).items() if v is not None}


def _anthropic_client(response=None, error=None):
    def create(**kwargs):
        create.kwargs = kwargs
        if error:
            raise error
        return response

    return SimpleNamespace(messages=SimpleNamespace(create=create)), create


def test_anthropic_provider_parses_tool_use_and_usage():
    resp = SimpleNamespace(
        content=[
            _Block(type="text", text="Let me check."),
            _Block(type="tool_use", id="tu1", name="list_goals", input={}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(
            input_tokens=100, output_tokens=20, cache_read_input_tokens=50, cache_creation_input_tokens=0
        ),
    )
    client, create = _anthropic_client(resp)
    p = AnthropicProvider("claude-opus-5-5", client=client)
    out = p.complete(
        LLMRequest(
            messages=CONVO[:2], tools=[ToolSpec("list_goals", "d", {"type": "object", "properties": {}})]
        )
    )
    assert out.tool_calls[0].name == "list_goals" and out.text == "Let me check."
    assert out.usage.input_tokens == 150 and out.usage.cached_input_tokens == 50
    assert out.native["provider"] == "anthropic"
    assert create.kwargs["system"] == "sys" and create.kwargs["tools"][0]["input_schema"]["type"] == "object"


def _status_error(cls, status, headers=None):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=req, headers=headers or {}), body=None)


def test_anthropic_provider_error_classification():
    client, _ = _anthropic_client(error=_status_error(anthropic.RateLimitError, 429, {"retry-after": "3"}))
    with pytest.raises(ProviderError) as e:
        AnthropicProvider("m", client=client).complete(
            LLMRequest(messages=[Message(role="user", content="x")])
        )
    assert e.value.retryable and e.value.retry_after == 3.0

    client, _ = _anthropic_client(error=_status_error(anthropic.AuthenticationError, 401))
    with pytest.raises(ProviderError) as e:
        AnthropicProvider("m", client=client).complete(
            LLMRequest(messages=[Message(role="user", content="x")])
        )
    assert not e.value.retryable


def test_anthropic_refusal_triggers_failover():
    resp = SimpleNamespace(
        content=[], stop_reason="refusal", usage=SimpleNamespace(input_tokens=1, output_tokens=0)
    )
    client, _ = _anthropic_client(resp)
    with pytest.raises(ProviderError) as e:
        AnthropicProvider("m", client=client).complete(
            LLMRequest(messages=[Message(role="user", content="x")])
        )
    assert not e.value.retryable


def test_openai_provider_parses_tool_calls():
    message = SimpleNamespace(
        content=None,
        tool_calls=[SimpleNamespace(id="c1", function=SimpleNamespace(name="list_goals", arguments="{}"))],
    )
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        usage=SimpleNamespace(
            prompt_tokens=80, completion_tokens=10, prompt_tokens_details=SimpleNamespace(cached_tokens=40)
        ),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: resp)))
    out = OpenAIProvider("gpt-4o-mini", client=client).complete(LLMRequest(messages=CONVO[:2]))
    assert out.stop_reason == "tool_use" and out.tool_calls[0].arguments == {}
    assert out.usage.cached_input_tokens == 40


def test_openai_provider_transient_error_is_retryable():
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def boom(**kw):
        raise openai.InternalServerError("x", response=httpx.Response(500, request=req), body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    with pytest.raises(ProviderError) as e:
        OpenAIProvider("m", client=client).complete(LLMRequest(messages=[Message(role="user", content="x")]))
    assert e.value.retryable

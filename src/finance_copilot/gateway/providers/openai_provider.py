"""OpenAI Chat Completions provider."""

from __future__ import annotations

import json
import time
from typing import Any

from ..types import LLMRequest, LLMResponse, Message, ProviderError, ToolCall, Usage


def to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role in ("system", "user"):
            out.append({"role": msg.role, "content": msg.content})
        elif msg.role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
            out.append(item)
        elif msg.role == "tool":
            content = msg.content if not msg.is_error else f"ERROR: {msg.content}"
            out.append({"role": "tool", "tool_call_id": msg.tool_call_id, "content": content})
    return out


class OpenAIProvider:
    name = "openai"

    def __init__(
        self, model: str, api_key: str | None = None, client: Any | None = None, timeout: float = 120.0
    ):
        self.model = model
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=timeout)
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        import openai

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai(request.messages),
            "max_completion_tokens": request.max_tokens,
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        started = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except (
            openai.RateLimitError,
            openai.InternalServerError,
            openai.APITimeoutError,
            openai.APIConnectionError,
        ) as exc:
            raise ProviderError(f"openai {type(exc).__name__}: {exc}", retryable=True) from exc
        except openai.APIStatusError as exc:
            raise ProviderError(f"openai {exc.status_code}: {exc}", retryable=exc.status_code >= 500) from exc
        latency = (time.perf_counter() - started) * 1000

        choice = resp.choices[0]
        calls: list[ToolCall] = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        u = resp.usage
        cached = 0
        if u is not None and getattr(u, "prompt_tokens_details", None) is not None:
            cached = getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0
        usage = Usage(
            input_tokens=getattr(u, "prompt_tokens", 0) or 0,
            output_tokens=getattr(u, "completion_tokens", 0) or 0,
            cached_input_tokens=cached,
        )
        stop = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"}.get(
            choice.finish_reason or "stop", choice.finish_reason or "end_turn"
        )
        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=calls,
            usage=usage,
            provider=self.name,
            model=self.model,
            stop_reason=stop,
            latency_ms=latency,
        )

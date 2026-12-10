"""Anthropic Messages API provider."""

from __future__ import annotations

import json
import time
from typing import Any

from ..types import LLMRequest, LLMResponse, Message, ProviderError, ToolCall, Usage


def to_anthropic(
    messages: list[Message], provider_name: str = "anthropic"
) -> tuple[str, list[dict[str, Any]]]:
    """Convert neutral messages to (system, messages) in Anthropic's format.

    Consecutive tool results are merged into one user turn, as the API expects. Assistant turns that
    were produced by Anthropic are replayed from their native content blocks so thinking blocks are
    passed back unchanged.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        elif msg.role == "user":
            if out and out[-1]["role"] == "user":
                # e.g. a turn that failed after tool results: keep roles alternating.
                prev = out[-1]["content"]
                blocks = prev if isinstance(prev, list) else [{"type": "text", "text": prev}]
                out[-1]["content"] = [*blocks, {"type": "text", "text": msg.content}]
            else:
                out.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            if msg.native and msg.native.get("provider") == provider_name:
                out.append({"role": "assistant", "content": msg.native["content"]})
                continue
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
            out.append({"role": "assistant", "content": blocks or msg.content})
        elif msg.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
                **({"is_error": True} if msg.is_error else {}),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(system_parts), out


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self, model: str, api_key: str | None = None, client: Any | None = None, timeout: float = 120.0
    ):
        self.model = model
        if client is None:
            import anthropic

            # The gateway owns retries and failover, so the SDK's own retries are turned off.
            client = anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=timeout)
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        import anthropic

        system, messages = to_anthropic(request.messages, self.name)
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": request.max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        if request.tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in request.tools
            ]
        started = time.perf_counter()
        try:
            resp = self._client.messages.create(**kwargs)
        except (anthropic.RateLimitError, anthropic.InternalServerError) as exc:
            retry_after = _retry_after(exc)
            raise ProviderError(
                f"anthropic {type(exc).__name__}: {exc}", retryable=True, retry_after=retry_after
            ) from exc
        except (anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            raise ProviderError(f"anthropic {type(exc).__name__}: {exc}", retryable=True) from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(
                f"anthropic {exc.status_code}: {exc}", retryable=exc.status_code >= 500
            ) from exc
        latency = (time.perf_counter() - started) * 1000

        if resp.stop_reason == "refusal":
            # Not retryable on this provider, but another provider may answer.
            raise ProviderError("anthropic refused the request", retryable=False)

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else json.loads(block.input or "{}")
                calls.append(ToolCall(id=block.id, name=block.name, arguments=args))
        u = resp.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        usage = Usage(
            input_tokens=(u.input_tokens or 0) + cache_read + cache_write,
            output_tokens=u.output_tokens or 0,
            cached_input_tokens=cache_read,
        )
        native = {"provider": self.name, "content": [b.model_dump(exclude_none=True) for b in resp.content]}
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            usage=usage,
            provider=self.name,
            model=self.model,
            stop_reason=resp.stop_reason or "end_turn",
            latency_ms=latency,
            native=native,
        )


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None

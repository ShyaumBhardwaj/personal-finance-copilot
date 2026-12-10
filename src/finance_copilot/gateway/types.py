"""Provider-neutral request/response types used by the LLM gateway."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # for role == "tool"
    is_error: bool = False  # for role == "tool"
    # Provider-native content for lossless replay to the same provider (e.g. Anthropic thinking blocks).
    native: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        calls = [ToolCall(**c) for c in data.get("tool_calls") or []]
        return cls(
            role=data["role"],
            content=data.get("content") or "",
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            is_error=bool(data.get("is_error", False)),
            native=data.get("native"),
        )


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object)


@dataclass
class LLMRequest:
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    purpose: str = "chat"  # routes to a model tier: "chat" | "categorize"
    max_tokens: int = 4096
    cacheable: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    provider: str
    model: str
    stop_reason: str = "end_turn"
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    native: dict[str, Any] | None = None

    def to_message(self) -> Message:
        return Message(
            role="assistant", content=self.text, tool_calls=list(self.tool_calls), native=self.native
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMResponse:
        return cls(
            text=data["text"],
            tool_calls=[ToolCall(**c) for c in data.get("tool_calls") or []],
            usage=Usage(**data.get("usage") or {}),
            provider=data["provider"],
            model=data["model"],
            stop_reason=data.get("stop_reason", "end_turn"),
            cost_usd=data.get("cost_usd", 0.0),
            latency_ms=data.get("latency_ms", 0.0),
            cache_hit=data.get("cache_hit", False),
            native=data.get("native"),
        )


class ProviderError(Exception):
    """Raised by providers. ``retryable`` decides between retrying and failing over."""

    def __init__(self, message: str, *, retryable: bool, retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class AllProvidersFailed(RuntimeError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("All LLM providers failed: " + "; ".join(errors))


class BudgetExceeded(RuntimeError):
    pass

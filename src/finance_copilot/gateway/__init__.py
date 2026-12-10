"""Multi-provider LLM gateway."""

from __future__ import annotations

import logging

from sqlalchemy.engine import Engine

from ..config import Settings
from .gateway import CircuitBreaker, LLMGateway
from .providers.base import Provider
from .types import (
    AllProvidersFailed,
    BudgetExceeded,
    LLMRequest,
    LLMResponse,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
)

log = logging.getLogger(__name__)

__all__ = [
    "AllProvidersFailed",
    "BudgetExceeded",
    "CircuitBreaker",
    "LLMGateway",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "Provider",
    "ProviderError",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "build_gateway",
]


def _make_provider(name: str, model: str, settings: Settings) -> Provider | None:
    if name == "anthropic":
        if not settings.anthropic_api_key:
            return None
        try:
            from .providers.anthropic_provider import AnthropicProvider
        except ImportError:  # pragma: no cover
            log.warning("anthropic SDK not installed; skipping provider")
            return None
        return AnthropicProvider(model, api_key=settings.anthropic_api_key)
    if name == "openai":
        if not settings.openai_api_key:
            return None
        try:
            from .providers.openai_provider import OpenAIProvider
        except ImportError:  # pragma: no cover
            log.warning("openai SDK not installed; skipping provider")
            return None
        return OpenAIProvider(model, api_key=settings.openai_api_key)
    if name == "mock":
        from .providers.mock_provider import MockProvider

        return MockProvider(model)
    raise ValueError(f"Unknown provider {name!r}")


def build_gateway(engine: Engine, settings: Settings) -> LLMGateway:
    """Build routes from settings: providers without credentials are skipped automatically."""
    routes: dict[str, list[Provider]] = {}
    for purpose, models in (("chat", settings.chat_models), ("categorize", settings.categorize_models)):
        chain = [p for name in settings.llm_providers if (p := _make_provider(name, models[name], settings))]
        if not chain:
            raise RuntimeError(
                "No LLM providers are available. Set ANTHROPIC_API_KEY / OPENAI_API_KEY or include 'mock' in LLM_PROVIDERS."
            )
        routes[purpose] = chain
    return LLMGateway(
        engine,
        routes,
        cache_ttl_seconds=settings.cache_ttl_seconds,
        max_attempts=settings.max_attempts,
        backoff_base_seconds=settings.backoff_base_seconds,
        daily_budget_usd=settings.daily_budget_usd,
    )

from __future__ import annotations

from typing import Protocol

from ..types import LLMRequest, LLMResponse


class Provider(Protocol):
    """A single model on a single provider. Implementations raise ``ProviderError`` on failure."""

    name: str
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...

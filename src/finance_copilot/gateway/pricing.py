"""Per-model token pricing (USD per 1M tokens) used for cost tracking.

Prices change; override or extend at runtime with ``register_price``. Unknown models are costed at
zero and logged, rather than failing a user request.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .types import Usage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cached_input: float | None = None  # defaults to input price when unknown


PRICES: dict[str, Price] = {
    # Anthropic
    "claude-opus-5-5": Price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
    "claude-haiku-5-5": Price(0.10, 0.50),
    # OpenAI
    "gpt-4o": Price(2.50, 10.00, 1.25),
    "gpt-4o-mini": Price(0.15, 0.60, 0.075),
    # Offline mock models are free
    "mock-copilot-1": Price(0.0, 0.0),
    "mock-categorizer-1": Price(0.0, 0.0),
}


def register_price(
    model: str, input_per_mtok: float, output_per_mtok: float, cached_per_mtok: float | None = None
) -> None:
    PRICES[model] = Price(input_per_mtok, output_per_mtok, cached_per_mtok)


def cost_usd(model: str, usage: Usage) -> float:
    price = PRICES.get(model)
    if price is None:
        log.warning("No price registered for model %s; recording cost as 0", model)
        return 0.0
    cached_rate = price.cached_input if price.cached_input is not None else price.input
    uncached_input = max(usage.input_tokens - usage.cached_input_tokens, 0)
    total = (
        uncached_input * price.input
        + usage.cached_input_tokens * cached_rate
        + usage.output_tokens * price.output
    ) / 1_000_000
    return round(total, 8)

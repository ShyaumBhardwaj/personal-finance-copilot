"""LLM categorization for the long tail the rules can't handle confidently.

Transactions are de-duplicated by merchant, batched, and sent through the gateway with a single
``submit_categories`` tool so the output is structured. Results are validated against the taxonomy;
anything invalid or missing falls back to ``Other`` with zero confidence rather than failing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from ..gateway import LLMGateway, LLMRequest, Message, ToolSpec
from .rules import CATEGORIES

log = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You categorize personal bank and card transactions.

Pick exactly one category per transaction from this list: {", ".join(CATEGORIES)}.

Guidance:
- Positive amounts are money spent; negative amounts are money received.
- "Subscriptions" is for recurring digital services and memberships billed on a schedule; gyms belong in "Health".
- "Dining" covers restaurants, bars and food delivery; "Coffee" is coffee shops only; "Groceries" is supermarkets.
- "Transfers" covers moves between the user's own accounts and credit card payments; it is not spending.
- Use "Other" only when nothing else fits, and lower your confidence when the descriptor is ambiguous.

Return every transaction by calling submit_categories once. Confidence is your probability (0-1) that the category is correct."""

SUBMIT_TOOL = ToolSpec(
    name="submit_categories",
    description="Submit one category for every transaction in the batch.",
    parameters={
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "The transaction id from the input."},
                        "category": {"type": "string", "enum": CATEGORIES},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["id", "category", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    },
)


@dataclass
class LLMLabel:
    category: str
    confidence: float
    provider: str
    model: str


class LLMCategorizer:
    def __init__(self, gateway: LLMGateway, batch_size: int = 25):
        self.gateway = gateway
        self.batch_size = batch_size

    def categorize(self, items: list[dict[str, Any]]) -> dict[str, LLMLabel]:
        """``items``: dicts with id, merchant, description, amount. Returns id -> label."""
        labels: dict[str, LLMLabel] = {}
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            labels.update(self._categorize_batch(batch))
        return labels

    def _categorize_batch(self, batch: list[dict[str, Any]]) -> dict[str, LLMLabel]:
        payload = json.dumps(batch, sort_keys=True)
        request = LLMRequest(
            messages=[
                Message(role="system", content=SYSTEM_PROMPT),
                Message(
                    role="user",
                    content=f"Categorize these transactions.\n<transactions>\n{payload}\n</transactions>",
                ),
            ],
            tools=[SUBMIT_TOOL],
            purpose="categorize",
            max_tokens=4096,
            cacheable=True,  # same batch -> same answer; re-runs are free
        )
        response = self.gateway.complete(request)
        results: list[dict[str, Any]] = []
        for call in response.tool_calls:
            if call.name == "submit_categories":
                results.extend(call.arguments.get("results") or [])
        if not results and response.text:
            results = _parse_json_fallback(response.text)

        wanted = {item["id"] for item in batch}
        labels: dict[str, LLMLabel] = {}
        for r in results:
            tid = str(r.get("id", ""))
            if tid not in wanted:
                continue
            category = r.get("category")
            try:
                confidence = max(0.0, min(1.0, float(r.get("confidence", 0.5))))
            except (TypeError, ValueError):
                confidence = 0.5
            if category not in CATEGORIES:
                log.warning("LLM returned unknown category %r for %s", category, tid)
                category, confidence = "Other", 0.0
            labels[tid] = LLMLabel(category, confidence, response.provider, response.model)
        missing = wanted - labels.keys()
        if missing:
            log.warning("LLM omitted %d transactions from a batch", len(missing))
        return labels


def _parse_json_fallback(text: str) -> list[dict[str, Any]]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]

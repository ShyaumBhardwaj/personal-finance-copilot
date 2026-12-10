"""Hybrid categorization pipeline.

Resolution order for each transaction (first confident answer wins):

1. ``manual``  - a user correction for this merchant (always wins)
2. ``memory``  - a merchant the LLM already labelled with high confidence (no repeat LLM calls)
3. ``rule``    - high-precision regex rules
4. ``plaid``   - the provider's own category hint, mapped onto our taxonomy
5. ``llm``     - batched LLM call for whatever is still below the confidence threshold
6. ``fallback``- the best low-confidence guess, or "Other"

LLM work is de-duplicated by merchant: 400 uncategorized rows from 60 merchants cost 60 classifications,
and the answers are written to merchant memory so the next sync costs nothing.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import bindparam, or_, select, update
from sqlalchemy.engine import Engine

from ..db import merchant_categories, transactions, upsert, utcnow
from ..gateway import AllProvidersFailed, BudgetExceeded
from .llm import LLMCategorizer
from .rules import apply_rules

log = logging.getLogger(__name__)

MEMORY_MIN_CONFIDENCE = 0.8


@dataclass
class CategorizationReport:
    total: int = 0
    by_source: Counter = field(default_factory=Counter)
    llm_merchants: int = 0
    llm_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "by_source": dict(self.by_source),
            "llm_merchants": self.llm_merchants,
            "llm_error": self.llm_error,
        }


@dataclass
class Decision:
    category: str
    confidence: float
    source: str


class CategorizationPipeline:
    def __init__(self, engine: Engine, llm: LLMCategorizer | None, confidence_threshold: float = 0.75):
        self.engine = engine
        self.llm = llm
        self.threshold = confidence_threshold

    def run(self, recategorize_all: bool = False) -> CategorizationReport:
        with self.engine.connect() as conn:
            q = select(
                transactions.c.id,
                transactions.c.normalized_merchant,
                transactions.c.raw_name,
                transactions.c.amount,
                transactions.c.plaid_category,
            )
            if not recategorize_all:
                q = q.where(
                    or_(transactions.c.category.is_(None), transactions.c.category_source == "fallback")
                )
            rows = [dict(r._mapping) for r in conn.execute(q)]
            memory = {r.normalized_merchant: r for r in conn.execute(select(merchant_categories))}

        report = CategorizationReport(total=len(rows))
        decisions: dict[str, Decision] = {}
        pending: dict[str, list[dict[str, Any]]] = defaultdict(list)  # merchant -> rows needing the LLM

        for row in rows:
            merchant = row["normalized_merchant"]
            mem = memory.get(merchant)
            if mem is not None and (mem.source == "manual" or mem.confidence >= MEMORY_MIN_CONFIDENCE):
                decisions[row["id"]] = Decision(
                    mem.category, mem.confidence, "manual" if mem.source == "manual" else "memory"
                )
                continue
            match = apply_rules(merchant, row["raw_name"], row["amount"], row["plaid_category"])
            if match and match.confidence >= self.threshold:
                decisions[row["id"]] = Decision(match.category, match.confidence, match.source)
                continue
            if match:  # keep as a fallback if the LLM is unavailable
                decisions[row["id"]] = Decision(match.category, match.confidence, "fallback")
            pending[merchant].append(row)

        if pending and self.llm is not None:
            # One representative per merchant; the label is applied to every row of that merchant.
            reps = [
                {
                    "id": rows_[0]["id"],
                    "merchant": merchant,
                    "description": rows_[0]["raw_name"],
                    "amount": round(rows_[0]["amount"], 2),
                }
                for merchant, rows_ in sorted(pending.items())
            ]
            report.llm_merchants = len(reps)
            try:
                labels = self.llm.categorize(reps)
            except (AllProvidersFailed, BudgetExceeded) as exc:
                log.error("LLM categorization unavailable: %s", exc)
                report.llm_error = str(exc)
                labels = {}
            learned = []
            for rep in reps:
                label = labels.get(rep["id"])
                if label is None:
                    continue
                for row in pending[rep["merchant"]]:
                    decisions[row["id"]] = Decision(label.category, label.confidence, "llm")
                if label.confidence >= MEMORY_MIN_CONFIDENCE:
                    learned.append(
                        {
                            "normalized_merchant": rep["merchant"],
                            "category": label.category,
                            "source": "llm",
                            "confidence": label.confidence,
                            "updated_at": utcnow(),
                        }
                    )
            if learned:
                with self.engine.begin() as conn:
                    upsert(conn, merchant_categories, learned, ["normalized_merchant"])

        for merchant_rows in pending.values():
            for row in merchant_rows:
                decisions.setdefault(row["id"], Decision("Other", 0.0, "fallback"))

        self._write(decisions)
        report.by_source = Counter(d.source for d in decisions.values())
        return report

    def _write(self, decisions: dict[str, Decision]) -> None:
        if not decisions:
            return
        stmt = (
            update(transactions)
            .where(transactions.c.id == bindparam("tid"))
            .values(
                category=bindparam("category"),
                category_source=bindparam("source"),
                category_confidence=bindparam("confidence"),
            )
        )
        params = [
            {"tid": tid, "category": d.category, "source": d.source, "confidence": round(d.confidence, 3)}
            for tid, d in decisions.items()
        ]
        with self.engine.begin() as conn:
            conn.execute(stmt, params)


def set_merchant_category(engine: Engine, merchant: str, category: str) -> int:
    """Record a user correction and apply it to every existing transaction from that merchant."""
    with engine.begin() as conn:
        upsert(
            conn,
            merchant_categories,
            [
                {
                    "normalized_merchant": merchant,
                    "category": category,
                    "source": "manual",
                    "confidence": 1.0,
                    "updated_at": utcnow(),
                }
            ],
            ["normalized_merchant"],
        )
        result = conn.execute(
            update(transactions)
            .where(transactions.c.normalized_merchant == merchant)
            .values(category=category, category_source="manual", category_confidence=1.0)
        )
        return result.rowcount or 0

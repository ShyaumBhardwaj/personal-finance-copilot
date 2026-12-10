"""Categorization eval against the labelled fixture set.

Compares three configurations on the same data:
* rules only (no LLM),
* hybrid (rules + LLM for the long tail),
* hybrid re-run (shows the effect of merchant memory + response caching on cost).
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select

from .categorization.llm import LLMCategorizer
from .categorization.pipeline import CategorizationPipeline
from .config import Settings
from .db import init_db, make_engine, transactions
from .gateway import build_gateway
from .ingestion.fixtures import generate_fixture_data
from .ingestion.sources import FixtureSource
from .ingestion.sync import sync_transactions


def _score(engine, labels: dict[str, str]) -> dict[str, Any]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                transactions.c.id,
                transactions.c.category,
                transactions.c.category_source,
                transactions.c.normalized_merchant,
            )
        ).fetchall()
    correct = sum(1 for r in rows if labels.get(r.id) == r.category)
    errors = Counter(
        (r.normalized_merchant, r.category, labels.get(r.id)) for r in rows if labels.get(r.id) != r.category
    )
    return {
        "n": len(rows),
        "accuracy": round(correct / len(rows), 4) if rows else 0.0,
        "by_source": dict(Counter(r.category_source for r in rows)),
        "top_errors": [
            {"merchant": m, "predicted": p, "expected": e, "count": c}
            for (m, p, e), c in errors.most_common(5)
        ],
    }


def run_categorization_eval(settings: Settings, today: date | None = None) -> dict[str, Any]:
    today = today or date.today()
    labels = {t["transaction_id"]: t["_label"] for t in generate_fixture_data(end=today)["transactions"]}
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        db_url = f"sqlite:///{Path(tmp) / 'eval.db'}"
        engine = make_engine(db_url)
        init_db(engine)
        sync_transactions(engine, FixtureSource(end=today))

        CategorizationPipeline(engine, None, settings.llm_confidence_threshold).run(recategorize_all=True)
        results["rules_only"] = _score(engine, labels)

        eval_settings = dataclasses.replace(settings, database_url=db_url)
        gateway = build_gateway(engine, eval_settings)
        pipeline = CategorizationPipeline(
            engine, LLMCategorizer(gateway, settings.llm_batch_size), settings.llm_confidence_threshold
        )
        report = pipeline.run(recategorize_all=True)
        hybrid = _score(engine, labels)
        costs = gateway.cost_report()
        hybrid["llm_merchants"] = report.llm_merchants
        hybrid["llm_cost_usd"] = costs["total_cost_usd"]
        hybrid["models"] = sorted({f"{r['provider']}:{r['model']}" for r in costs["rows"] if r["successes"]})
        results["hybrid"] = hybrid

        report2 = pipeline.run(recategorize_all=True)
        costs2 = gateway.cost_report()
        results["hybrid_rerun"] = {
            "llm_merchants": report2.llm_merchants,
            "incremental_cost_usd": round(costs2["total_cost_usd"] - costs["total_cost_usd"], 6),
            "by_source": dict(report2.by_source),
        }
        engine.dispose()
    return results

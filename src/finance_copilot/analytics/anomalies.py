"""Spending anomaly detection.

Four complementary detectors, each producing an explanation a user can act on:

* ``amount_outlier``   robust z-score (median / MAD) of a charge against the user's history in the
                       same category; MAD is not dragged around by the outliers it is hunting.
* ``duplicate_charge`` same merchant and amount within 48 hours.
* ``new_merchant``     a first-ever merchant with a charge above the user's 95th percentile.
* ``category_spike``   a category's spend in the window is far above its trailing average.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine

from ..categorization.rules import NON_SPEND_CATEGORIES
from ..db import transactions as t

MAD_SCALE = 0.6745  # makes MAD comparable to a standard deviation for normal data


@dataclass
class Anomaly:
    kind: str
    transaction_id: str | None
    date: str
    merchant: str
    category: str | None
    amount: float
    score: float
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def robust_z(value: float, history: list[float]) -> float:
    if len(history) < 5:
        return 0.0
    med = statistics.median(history)
    mad = statistics.median(abs(x - med) for x in history)
    if mad == 0:
        mad = max(statistics.fmean(abs(x - med) for x in history), 1e-9)
    return MAD_SCALE * (value - med) / mad


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def find_anomalies(
    engine: Engine,
    days: int = 30,
    today: date | None = None,
    z_threshold: float = 3.5,
    min_amount: float = 25.0,
) -> list[Anomaly]:
    today = today or date.today()
    window_start = today - timedelta(days=days - 1)
    history_start = window_start - timedelta(days=365)
    q = (
        select(t.c.id, t.c.date, t.c.normalized_merchant, t.c.category, t.c.amount)
        .where(t.c.amount > 0, t.c.date >= history_start, t.c.date <= today)
        .order_by(t.c.date)
    )
    with engine.connect() as conn:
        rows = [r for r in conn.execute(q) if r.category not in NON_SPEND_CATEGORIES]

    history = [r for r in rows if r.date < window_start]
    window = [r for r in rows if r.date >= window_start]
    by_category: dict[str | None, list[float]] = defaultdict(list)
    by_merchant: dict[str, list[float]] = defaultdict(list)
    for r in history:
        by_category[r.category].append(r.amount)
        by_merchant[r.normalized_merchant].append(r.amount)
    seen_merchants = {r.normalized_merchant for r in history}
    p95 = _percentile([r.amount for r in history], 0.95)

    found: list[Anomaly] = []
    flagged: set[str] = set()
    outlier_keys: set[tuple[str, float, date]] = set()  # one outlier entry per identical charge

    # 1. Amount outliers within category
    for r in window:
        if r.amount < min_amount:
            continue
        own = by_merchant.get(r.normalized_merchant, [])
        if len(own) >= 2 and abs(r.amount - statistics.median(own)) <= 0.2 * statistics.median(own):
            continue  # normal for this merchant (e.g. a pricey but regular gym membership)
        z = robust_z(r.amount, by_category.get(r.category, []))
        if z >= z_threshold and (r.normalized_merchant, r.amount, r.date) not in outlier_keys:
            outlier_keys.add((r.normalized_merchant, r.amount, r.date))
            typical = statistics.median(by_category[r.category])
            found.append(
                Anomaly(
                    "amount_outlier",
                    r.id,
                    r.date.isoformat(),
                    r.normalized_merchant,
                    r.category,
                    round(r.amount, 2),
                    round(z, 2),
                    f"{r.amount / typical:.1f}x your typical {r.category or 'uncategorized'} charge of ${typical:.2f}",
                )
            )
            flagged.add(r.id)

    # 2. Duplicate charges
    by_key: dict[tuple[str, float], list[Any]] = defaultdict(list)
    for r in window:
        by_key[(r.normalized_merchant, round(r.amount, 2))].append(r)
    for (merchant, amount), group in by_key.items():
        group.sort(key=lambda r: r.date)
        for a, b in zip(group, group[1:], strict=False):
            if (b.date - a.date).days <= 2 and amount >= min_amount:
                found.append(
                    Anomaly(
                        "duplicate_charge",
                        b.id,
                        b.date.isoformat(),
                        merchant,
                        b.category,
                        amount,
                        1.0,
                        (
                            "charged twice on the same day"
                            if a.date == b.date
                            else f"charged twice within {(b.date - a.date).days} days"
                        )
                        + f" for ${amount:.2f}; possible duplicate",
                    )
                )

    # 3. New merchant with a large charge
    for r in window:
        if (
            r.normalized_merchant not in seen_merchants
            and r.amount >= max(p95, min_amount)
            and r.id not in flagged
        ):
            found.append(
                Anomaly(
                    "new_merchant",
                    r.id,
                    r.date.isoformat(),
                    r.normalized_merchant,
                    r.category,
                    round(r.amount, 2),
                    round(r.amount / p95, 2) if p95 else 1.0,
                    f"first charge from this merchant and above 95% of your purchases (${p95:.2f})",
                )
            )

    # 4. Category spikes: window total vs average of previous windows of equal length
    n_prev = max(1, min(3, (window_start - history_start).days // days))
    for category in {r.category for r in window}:
        current = sum(r.amount for r in window if r.category == category)
        prior_totals = []
        for i in range(1, n_prev + 1):
            s, e = window_start - timedelta(days=days * i), window_start - timedelta(days=days * (i - 1) + 1)
            prior_totals.append(sum(r.amount for r in history if r.category == category and s <= r.date <= e))
        baseline = statistics.fmean(prior_totals) if prior_totals else 0.0
        if baseline > 0 and current >= 1.5 * baseline and current - baseline >= 100:
            found.append(
                Anomaly(
                    "category_spike",
                    None,
                    today.isoformat(),
                    f"{category} (category)",
                    category,
                    round(current, 2),
                    round(current / baseline, 2),
                    f"{category} spend is ${current:,.2f} in the last {days} days vs ${baseline:,.2f} usual",
                )
            )

    found.sort(key=lambda a: (a.date, a.amount), reverse=True)
    return found

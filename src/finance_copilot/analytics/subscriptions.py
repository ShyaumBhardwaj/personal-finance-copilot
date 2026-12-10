"""Recurring-charge detection.

For each merchant with 3+ outflows, look at the gaps between charges. If the median gap matches a
known cadence and most gaps fall inside that cadence's tolerance, it is recurring. Amount stability
separates fixed subscriptions from variable bills (utilities), and comparing the latest charge with
the earlier ones flags price increases. A charge that is well past its expected date is marked as
possibly cancelled.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine

from ..categorization.rules import NON_SPEND_CATEGORIES
from ..db import transactions as t

# name -> (nominal days, tolerance days, periods per year)
CADENCES: dict[str, tuple[int, int, float]] = {
    "weekly": (7, 1, 52.0),
    "biweekly": (14, 2, 26.0),
    "monthly": (30, 4, 12.0),
    "quarterly": (91, 7, 4.0),
    "annual": (365, 12, 1.0),
}

SUBSCRIPTION_CATEGORIES = {"Subscriptions", "Entertainment", "Health"}


@dataclass
class RecurringCharge:
    merchant: str
    category: str | None
    cadence: str
    kind: str  # "subscription" | "bill"
    occurrences: int
    average_amount: float
    last_amount: float
    last_date: str
    next_expected_date: str
    monthly_cost: float
    annual_cost: float
    amount_variability: float  # coefficient of variation
    confidence: float
    status: str  # "active" | "possibly_cancelled"
    alert: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_cadence(gaps: list[int]) -> tuple[str, float] | None:
    if not gaps:
        return None
    median_gap = statistics.median(gaps)
    for name, (nominal, tol, _) in CADENCES.items():
        if abs(median_gap - nominal) <= tol:
            within = sum(1 for g in gaps if abs(g - nominal) <= tol)
            regularity = within / len(gaps)
            if regularity >= 0.75:
                return name, regularity
    return None


def detect_recurring(
    charges: list[tuple[date, float]],
    merchant: str,
    category: str | None,
    today: date,
    min_occurrences: int = 3,
) -> RecurringCharge | None:
    """``charges`` is a list of (date, amount) outflows for one merchant."""
    if len(charges) < min_occurrences:
        return None
    charges = sorted(charges)
    # Collapse same-day duplicates so a double charge doesn't break the cadence.
    deduped: list[tuple[date, float]] = []
    for d, amt in charges:
        if deduped and deduped[-1][0] == d:
            continue
        deduped.append((d, amt))
    if len(deduped) < min_occurrences:
        return None
    gaps = [(b[0] - a[0]).days for a, b in zip(deduped, deduped[1:], strict=False)]
    cadence = _classify_cadence(gaps)
    if cadence is None:
        return None
    name, regularity = cadence
    nominal, tol, per_year = CADENCES[name]

    amounts = [a for _, a in deduped]
    mean = statistics.fmean(amounts)
    cv = statistics.pstdev(amounts) / mean if mean else 0.0
    fixed_amount = cv <= 0.05
    kind = (
        "subscription"
        if (category in SUBSCRIPTION_CATEGORIES or fixed_amount)
        and category not in {"Housing", "Utilities", "Insurance"}
        else "bill"
    )

    last_date, last_amount = deduped[-1]
    next_expected = last_date + timedelta(days=nominal)
    overdue_days = (today - next_expected).days
    status = "possibly_cancelled" if overdue_days > max(tol * 2, nominal * 0.5) else "active"

    alert = None
    previous = amounts[:-1]
    if len(previous) >= 2:
        prev_typical = statistics.median(previous)
        prev_mean = statistics.fmean(previous)
        prev_stable = prev_mean > 0 and statistics.pstdev(previous) / prev_mean <= 0.05
        # Only meaningful for normally fixed-price charges; variable bills move every month.
        if prev_stable and last_amount > prev_typical * 1.03:
            alert = f"price increased from ${prev_typical:.2f} to ${last_amount:.2f}"
    if status == "possibly_cancelled":
        alert = f"no charge since {last_date.isoformat()} (expected around {next_expected.isoformat()})"

    confidence = round(
        min(1.0, 0.5 * regularity + 0.3 * min(1.0, len(deduped) / 6) + 0.2 * (1 - min(cv, 1.0))), 3
    )
    monthly = mean * per_year / 12
    return RecurringCharge(
        merchant=merchant,
        category=category,
        cadence=name,
        kind=kind,
        occurrences=len(deduped),
        average_amount=round(mean, 2),
        last_amount=round(last_amount, 2),
        last_date=last_date.isoformat(),
        next_expected_date=next_expected.isoformat(),
        monthly_cost=round(monthly, 2),
        annual_cost=round(mean * per_year, 2),
        amount_variability=round(cv, 3),
        confidence=confidence,
        status=status,
        alert=alert,
    )


def find_recurring(
    engine: Engine, today: date | None = None, lookback_days: int = 400
) -> list[RecurringCharge]:
    today = today or date.today()
    q = (
        select(t.c.normalized_merchant, t.c.category, t.c.date, t.c.amount)
        .where(t.c.amount > 0, t.c.date >= today - timedelta(days=lookback_days), t.c.pending.is_(False))
        .order_by(t.c.normalized_merchant, t.c.date)
    )
    groups: dict[str, list[tuple[date, float]]] = {}
    categories: dict[str, str | None] = {}
    with engine.connect() as conn:
        for row in conn.execute(q):
            if row.category in NON_SPEND_CATEGORIES:
                continue
            groups.setdefault(row.normalized_merchant, []).append((row.date, row.amount))
            categories[row.normalized_merchant] = row.category
    found = [
        r
        for merchant, charges in groups.items()
        if (r := detect_recurring(charges, merchant, categories.get(merchant), today)) is not None
    ]
    return sorted(found, key=lambda r: (r.status != "active", -r.monthly_cost))


def subscription_summary(engine: Engine, today: date | None = None) -> dict[str, Any]:
    items = find_recurring(engine, today)
    active = [i for i in items if i.status == "active"]
    return {
        "subscriptions": [i.as_dict() for i in items],
        "active_count": len(active),
        "total_monthly": round(sum(i.monthly_cost for i in active), 2),
        "total_annual": round(sum(i.annual_cost for i in active), 2),
        "subscription_monthly": round(sum(i.monthly_cost for i in active if i.kind == "subscription"), 2),
    }

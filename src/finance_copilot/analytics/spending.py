"""SQL aggregations over transactions. Spend = positive amounts, excluding transfers and income."""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import String, and_, case, cast, func, or_, select
from sqlalchemy.engine import Engine

from ..categorization.rules import NON_SPEND_CATEGORIES
from ..db import transactions as t

_SPEND_FILTER = and_(t.c.amount > 0, or_(t.c.category.is_(None), t.c.category.notin_(NON_SPEND_CATEGORIES)))


def spending_summary(engine: Engine, start: date, end: date, category: str | None = None) -> dict[str, Any]:
    conds = [_SPEND_FILTER, t.c.date.between(start, end)]
    if category:
        conds.append(t.c.category == category)
    q = (
        select(
            func.coalesce(t.c.category, "Uncategorized").label("category"),
            func.sum(t.c.amount).label("total"),
            func.count().label("count"),
        )
        .where(*conds)
        .group_by(t.c.category)
        .order_by(func.sum(t.c.amount).desc())
    )
    with engine.connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(q)]
    for r in rows:
        r["total"] = round(float(r["total"]), 2)
    total = round(sum(r["total"] for r in rows), 2)
    days = (end - start).days + 1
    for r in rows:
        r["share"] = round(r["total"] / total, 3) if total else 0.0
    return {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "category": category,
        "total_spend": total,
        "daily_average": round(total / days, 2) if days > 0 else 0.0,
        "by_category": rows,
    }


def top_merchants(
    engine: Engine, start: date, end: date, category: str | None = None, limit: int = 10
) -> dict[str, Any]:
    conds = [_SPEND_FILTER, t.c.date.between(start, end)]
    if category:
        conds.append(t.c.category == category)
    q = (
        select(
            t.c.normalized_merchant.label("merchant"),
            func.max(t.c.category).label("category"),
            func.sum(t.c.amount).label("total"),
            func.count().label("count"),
        )
        .where(*conds)
        .group_by(t.c.normalized_merchant)
        .order_by(func.sum(t.c.amount).desc())
        .limit(max(1, min(limit, 50)))
    )
    with engine.connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(q)]
    for r in rows:
        r["total"] = round(float(r["total"]), 2)
    return {"start_date": start.isoformat(), "end_date": end.isoformat(), "merchants": rows}


def compare_periods(
    engine: Engine, a_start: date, a_end: date, b_start: date, b_end: date, category: str | None = None
) -> dict[str, Any]:
    a = spending_summary(engine, a_start, a_end, category)
    b = spending_summary(engine, b_start, b_end, category)
    a_by = {r["category"]: r["total"] for r in a["by_category"]}
    b_by = {r["category"]: r["total"] for r in b["by_category"]}
    deltas = sorted(
        (
            {
                "category": c,
                "period_a": a_by.get(c, 0.0),
                "period_b": b_by.get(c, 0.0),
                "change": round(a_by.get(c, 0.0) - b_by.get(c, 0.0), 2),
            }
            for c in set(a_by) | set(b_by)
        ),
        key=lambda d: abs(d["change"]),
        reverse=True,
    )
    change = round(a["total_spend"] - b["total_spend"], 2)
    return {
        "period_a": {"start_date": a["start_date"], "end_date": a["end_date"], "total": a["total_spend"]},
        "period_b": {"start_date": b["start_date"], "end_date": b["end_date"], "total": b["total_spend"]},
        "change": change,
        "pct_change": round(change / b["total_spend"], 3) if b["total_spend"] else None,
        "biggest_movers": deltas[:6],
    }


def monthly_cashflow(engine: Engine, months: int = 6, today: date | None = None) -> dict[str, Any]:
    today = today or date.today()
    year, month = today.year, today.month - (months - 1)
    while month <= 0:
        month += 12
        year -= 1
    start = date(year, month, 1)
    month_expr = func.substr(cast(t.c.date, String), 1, 7)
    income = func.sum(case((and_(t.c.amount < 0, t.c.category == "Income"), -t.c.amount), else_=0))
    spending = func.sum(case((_SPEND_FILTER, t.c.amount), else_=0))
    q = (
        select(month_expr.label("month"), income.label("income"), spending.label("spending"))
        .where(t.c.date >= start, t.c.date <= today)
        .group_by(month_expr)
        .order_by(month_expr)
    )
    with engine.connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(q)]
    out = []
    for r in rows:
        inc, spend = round(float(r["income"] or 0), 2), round(float(r["spending"] or 0), 2)
        out.append(
            {
                "month": r["month"],
                "income": inc,
                "spending": spend,
                "net": round(inc - spend, 2),
                "savings_rate": round((inc - spend) / inc, 3) if inc else None,
            }
        )
    return {
        "months": out,
        "note": "Current month is partial." if out and out[-1]["month"] == today.isoformat()[:7] else None,
    }


def search_transactions(
    engine: Engine,
    *,
    query: str | None = None,
    category: str | None = None,
    start: date | None = None,
    end: date | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    conds = []
    if query:
        like = f"%{query.lower()}%"
        conds.append(or_(func.lower(t.c.normalized_merchant).like(like), func.lower(t.c.raw_name).like(like)))
    if category:
        conds.append(t.c.category == category)
    if start:
        conds.append(t.c.date >= start)
    if end:
        conds.append(t.c.date <= end)
    if min_amount is not None:
        conds.append(t.c.amount >= min_amount)
    if max_amount is not None:
        conds.append(t.c.amount <= max_amount)
    base = select(t).where(*conds)
    q = base.order_by(t.c.date.desc(), t.c.amount.desc()).limit(max(1, min(limit, 100)))
    sub = base.subquery()
    count_q = select(func.count(), func.coalesce(func.sum(sub.c.amount), 0))
    with engine.connect() as conn:
        rows = conn.execute(q).fetchall()
        count, total = conn.execute(count_q).one()
    return {
        "count": int(count),
        "total_amount": round(float(total), 2),
        "transactions": [
            {
                "id": r.id,
                "date": r.date.isoformat(),
                "merchant": r.normalized_merchant,
                "amount": round(r.amount, 2),
                "category": r.category,
                "category_source": r.category_source,
                "pending": r.pending,
            }
            for r in rows
        ],
    }

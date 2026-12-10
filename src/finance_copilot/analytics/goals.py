"""Persistent financial goals, stored in the database so they survive across chat sessions.

Two kinds:
* ``savings``        save ``target_amount`` by ``target_date``; progress = logged contributions.
* ``spending_limit`` keep monthly spend in ``category`` under ``target_amount``; progress is computed
                     live from transactions, with a linear end-of-month projection.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from sqlalchemy import func, insert, select, update
from sqlalchemy.engine import Engine

from ..categorization.rules import CATEGORIES
from ..db import goal_contributions, goals, utcnow
from .spending import spending_summary

GOAL_KINDS = ("savings", "spending_limit")
GOAL_STATUSES = ("active", "achieved", "abandoned")


class GoalError(ValueError):
    pass


def _month_window(today: date) -> tuple[date, date, int, int]:
    start = today.replace(day=1)
    next_month = (start + timedelta(days=32)).replace(day=1)
    days_in_month = (next_month - start).days
    return start, next_month - timedelta(days=1), days_in_month, (today - start).days + 1


class GoalService:
    def __init__(self, engine: Engine, today: date | None = None):
        self.engine = engine
        self._today = today

    @property
    def today(self) -> date:
        return self._today or date.today()

    def create(
        self,
        name: str,
        kind: str,
        target_amount: float,
        category: str | None = None,
        target_date: date | str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if kind not in GOAL_KINDS:
            raise GoalError(f"kind must be one of {GOAL_KINDS}")
        if target_amount <= 0:
            raise GoalError("target_amount must be positive")
        if kind == "spending_limit" and category not in CATEGORIES:
            raise GoalError(f"spending_limit goals need a category from {CATEGORIES}")
        if isinstance(target_date, str):
            target_date = date.fromisoformat(target_date)
        if target_date is not None and target_date <= self.today:
            raise GoalError("target_date must be in the future")
        with self.engine.begin() as conn:
            goal_id = conn.execute(
                insert(goals).values(
                    name=name.strip()[:200],
                    kind=kind,
                    target_amount=float(target_amount),
                    category=category if kind == "spending_limit" else None,
                    start_date=self.today,
                    target_date=target_date,
                    status="active",
                    notes=notes,
                )
            ).inserted_primary_key[0]
        return self.get(goal_id)

    def add_contribution(
        self, goal_id: int, amount: float, note: str | None = None, on: date | None = None
    ) -> dict[str, Any]:
        goal = self._row(goal_id)
        if goal.kind != "savings":
            raise GoalError("Contributions only apply to savings goals")
        with self.engine.begin() as conn:
            conn.execute(
                insert(goal_contributions).values(
                    goal_id=goal_id, date=on or self.today, amount=float(amount), note=note
                )
            )
        result = self.get(goal_id)
        if result["status"] == "active" and result["current_amount"] >= result["target_amount"]:
            self.set_status(goal_id, "achieved")
            result = self.get(goal_id)
        return result

    def set_status(self, goal_id: int, status: str) -> dict[str, Any]:
        if status not in GOAL_STATUSES:
            raise GoalError(f"status must be one of {GOAL_STATUSES}")
        self._row(goal_id)
        with self.engine.begin() as conn:
            conn.execute(
                update(goals).where(goals.c.id == goal_id).values(status=status, updated_at=utcnow())
            )
        return self.get(goal_id)

    def list(self, include_inactive: bool = False) -> list[dict[str, Any]]:
        q = select(goals.c.id).order_by(goals.c.id)
        if not include_inactive:
            q = q.where(goals.c.status == "active")
        with self.engine.connect() as conn:
            ids = [r.id for r in conn.execute(q)]
        return [self.get(i) for i in ids]

    def get(self, goal_id: int) -> dict[str, Any]:
        g = self._row(goal_id)
        base = {
            "id": g.id,
            "name": g.name,
            "kind": g.kind,
            "target_amount": g.target_amount,
            "category": g.category,
            "start_date": g.start_date.isoformat(),
            "target_date": g.target_date.isoformat() if g.target_date else None,
            "status": g.status,
            "notes": g.notes,
        }
        return base | (self._savings_progress(g) if g.kind == "savings" else self._limit_progress(g))

    # -- progress -----------------------------------------------------------------------------
    def _savings_progress(self, g: Any) -> dict[str, Any]:
        with self.engine.connect() as conn:
            saved = float(
                conn.execute(
                    select(func.coalesce(func.sum(goal_contributions.c.amount), 0.0)).where(
                        goal_contributions.c.goal_id == g.id
                    )
                ).scalar()
                or 0.0
            )
        remaining = max(g.target_amount - saved, 0.0)
        pct = saved / g.target_amount if g.target_amount else 0.0
        out: dict[str, Any] = {
            "current_amount": round(saved, 2),
            "remaining": round(remaining, 2),
            "percent_complete": round(pct, 3),
        }
        if g.target_date:
            months_left = max((g.target_date - self.today).days / 30.44, 0.0)
            elapsed_months = max((self.today - g.start_date).days / 30.44, 0.0)
            total_months = elapsed_months + months_left
            expected = g.target_amount * (elapsed_months / total_months) if total_months else g.target_amount
            out["required_monthly"] = (
                round(remaining / months_left, 2) if months_left >= 0.5 else round(remaining, 2)
            )
            out["on_track"] = saved + 1e-9 >= expected * 0.95
            pace = "on track" if out["on_track"] else "behind pace"
            out["progress_summary"] = (
                f"${saved:,.2f} of ${g.target_amount:,.2f} saved ({pct:.0%}); "
                f"needs ${out['required_monthly']:,.2f}/month to finish by {g.target_date.isoformat()} ({pace})"
            )
        else:
            out["progress_summary"] = f"${saved:,.2f} of ${g.target_amount:,.2f} saved ({pct:.0%})"
        return out

    def _limit_progress(self, g: Any) -> dict[str, Any]:
        start, end, days_in_month, day_n = _month_window(self.today)
        spent = spending_summary(self.engine, start, self.today, g.category)["total_spend"]
        projected = spent / day_n * days_in_month if day_n else spent
        on_track = projected <= g.target_amount
        return {
            "period": f"{start.isoformat()}..{end.isoformat()}",
            "current_amount": round(spent, 2),
            "remaining": round(g.target_amount - spent, 2),
            "percent_complete": round(spent / g.target_amount, 3),
            "projected_month_end": round(projected, 2),
            "on_track": on_track,
            "progress_summary": (
                f"${spent:,.2f} of ${g.target_amount:,.2f} {g.category} budget used this month; "
                f"projected ${projected:,.2f} by month end ({'on track' if on_track else 'over budget pace'})"
            ),
        }

    def _row(self, goal_id: int) -> Any:
        with self.engine.connect() as conn:
            row = conn.execute(select(goals).where(goals.c.id == goal_id)).first()
        if row is None:
            raise GoalError(f"No goal with id {goal_id}")
        return row

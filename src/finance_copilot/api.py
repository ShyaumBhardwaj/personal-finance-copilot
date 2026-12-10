"""HTTP API (FastAPI). Run with ``copilot serve`` or ``uvicorn finance_copilot.api:api``."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .analytics.anomalies import find_anomalies
from .analytics.goals import GoalError
from .analytics.spending import spending_summary
from .analytics.subscriptions import subscription_summary
from .app import FinanceApp
from .gateway import AllProvidersFailed, BudgetExceeded

api = FastAPI(title="Personal Finance Copilot", version="0.1.0")


@lru_cache(maxsize=1)
def _default_app() -> FinanceApp:
    return FinanceApp.create()


def get_app() -> FinanceApp:
    return _default_app()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class GoalCreate(BaseModel):
    name: str
    kind: Literal["savings", "spending_limit"] = "savings"
    target_amount: float = Field(gt=0)
    category: str | None = None
    target_date: date | None = None


class Contribution(BaseModel):
    amount: float
    note: str | None = None


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


@api.post("/sync")
def sync(source: str | None = None, fa: FinanceApp = Depends(get_app)) -> dict:
    result, report = fa.sync(source)
    return {"sync": result.__dict__, "categorization": report.as_dict() if report else None}


@api.post("/chat")
def chat(body: ChatRequest, fa: FinanceApp = Depends(get_app)) -> dict:
    try:
        result = fa.copilot.ask(body.message, body.session_id)
    except BudgetExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AllProvidersFailed as exc:
        raise HTTPException(status_code=503, detail="All LLM providers are unavailable") from exc
    return result.__dict__


@api.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, fa: FinanceApp = Depends(get_app)) -> list[dict]:
    return [m.to_dict() | {"native": None} for m in fa.copilot.history(session_id)]


@api.get("/spending")
def spending(days: int = 30, category: str | None = None, fa: FinanceApp = Depends(get_app)) -> dict:
    today = fa.today or date.today()
    return spending_summary(fa.engine, today - timedelta(days=days - 1), today, category)


@api.get("/subscriptions")
def subscriptions(fa: FinanceApp = Depends(get_app)) -> dict:
    return subscription_summary(fa.engine, fa.today)


@api.get("/anomalies")
def anomalies(days: int = 30, fa: FinanceApp = Depends(get_app)) -> list[dict]:
    return [a.as_dict() for a in find_anomalies(fa.engine, days=days, today=fa.today)]


@api.get("/goals")
def list_goals(include_inactive: bool = False, fa: FinanceApp = Depends(get_app)) -> list[dict]:
    return fa.goals.list(include_inactive)


@api.post("/goals", status_code=201)
def create_goal(body: GoalCreate, fa: FinanceApp = Depends(get_app)) -> dict:
    try:
        return fa.goals.create(body.name, body.kind, body.target_amount, body.category, body.target_date)
    except GoalError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@api.post("/goals/{goal_id}/contributions")
def contribute(goal_id: int, body: Contribution, fa: FinanceApp = Depends(get_app)) -> dict:
    try:
        return fa.goals.add_contribution(goal_id, body.amount, body.note)
    except GoalError as exc:
        raise HTTPException(status_code=404 if "No goal" in str(exc) else 422, detail=str(exc)) from exc


@api.get("/costs")
def costs(fa: FinanceApp = Depends(get_app)) -> dict:
    return fa.gateway.cost_report()

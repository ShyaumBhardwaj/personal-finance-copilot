"""Tools the copilot model can call. Each tool is a typed function over the structured spend data.

Arguments are validated against each tool's JSON Schema before execution, and failures are returned
to the model as error results (``is_error``) so it can correct itself instead of crashing the turn.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from ..analytics import spending
from ..analytics.anomalies import find_anomalies
from ..analytics.goals import GoalError, GoalService
from ..analytics.subscriptions import subscription_summary
from ..categorization.pipeline import set_merchant_category
from ..categorization.rules import CATEGORIES
from ..gateway import ToolSpec

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    engine: Engine
    today: date

    @property
    def goals(self) -> GoalService:
        return GoalService(self.engine, today=self.today)


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., dict[str, Any]]


class ToolError(Exception):
    pass


_DATE = {"type": "string", "format": "date", "description": "ISO date, YYYY-MM-DD"}
_CATEGORY = {"type": "string", "enum": CATEGORIES}
REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None):
    schema = {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }

    def decorator(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        REGISTRY[name] = Tool(ToolSpec(name, description, schema), fn)
        return fn

    return decorator


def _d(value: str | None, field: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolError(f"{field} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


def _range(ctx: ToolContext, start: str | None, end: str | None) -> tuple[date, date]:
    end_d = _d(end, "end_date") or ctx.today
    start_d = _d(start, "start_date") or (end_d - timedelta(days=29))
    if start_d > end_d:
        raise ToolError("start_date must be on or before end_date")
    return start_d, end_d


# --------------------------------------------------------------------------------------------
@tool(
    "get_spending_summary",
    "Total spending and a per-category breakdown for a date range. Spending excludes income and "
    "transfers between the user's own accounts. Use for 'how much did I spend...' questions.",
    {"start_date": _DATE, "end_date": _DATE, "category": _CATEGORY},
    ["start_date", "end_date"],
)
def get_spending_summary(
    ctx: ToolContext, start_date: str, end_date: str, category: str | None = None
) -> dict[str, Any]:
    s, e = _range(ctx, start_date, end_date)
    return spending.spending_summary(ctx.engine, s, e, category)


@tool(
    "get_top_merchants",
    "Merchants ranked by total spend in a date range, optionally within one category.",
    {
        "start_date": _DATE,
        "end_date": _DATE,
        "category": _CATEGORY,
        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
    },
    ["start_date", "end_date"],
)
def get_top_merchants(
    ctx: ToolContext, start_date: str, end_date: str, category: str | None = None, limit: int = 10
) -> dict[str, Any]:
    s, e = _range(ctx, start_date, end_date)
    return spending.top_merchants(ctx.engine, s, e, category, limit)


@tool(
    "compare_periods",
    "Compare spending between two date ranges (A minus B), with the categories that moved most.",
    {
        "period_a_start": _DATE,
        "period_a_end": _DATE,
        "period_b_start": _DATE,
        "period_b_end": _DATE,
        "category": _CATEGORY,
    },
    ["period_a_start", "period_a_end", "period_b_start", "period_b_end"],
)
def compare_periods(
    ctx: ToolContext,
    period_a_start: str,
    period_a_end: str,
    period_b_start: str,
    period_b_end: str,
    category: str | None = None,
) -> dict[str, Any]:
    a = _range(ctx, period_a_start, period_a_end)
    b = _range(ctx, period_b_start, period_b_end)
    return spending.compare_periods(ctx.engine, a[0], a[1], b[0], b[1], category)


@tool(
    "search_transactions",
    "Find individual transactions by merchant text, category, date range and amount. Positive amounts "
    "are money spent, negative are money received.",
    {
        "query": {"type": "string", "description": "Case-insensitive merchant/descriptor substring"},
        "category": _CATEGORY,
        "start_date": _DATE,
        "end_date": _DATE,
        "min_amount": {"type": "number"},
        "max_amount": {"type": "number"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
)
def search_transactions(
    ctx: ToolContext,
    query: str | None = None,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    return spending.search_transactions(
        ctx.engine,
        query=query,
        category=category,
        start=_d(start_date, "start_date"),
        end=_d(end_date, "end_date"),
        min_amount=min_amount,
        max_amount=max_amount,
        limit=limit,
    )


@tool(
    "get_cashflow",
    "Monthly income, spending, net and savings rate for the last N months (current month is partial).",
    {"months": {"type": "integer", "minimum": 1, "maximum": 24}},
)
def get_cashflow(ctx: ToolContext, months: int = 6) -> dict[str, Any]:
    return spending.monthly_cashflow(ctx.engine, months, ctx.today)


@tool(
    "list_subscriptions",
    "Detected recurring charges (subscriptions and bills) with cadence, monthly/annual cost, next "
    "expected charge, price increases, and ones that look cancelled.",
    {},
)
def list_subscriptions(ctx: ToolContext) -> dict[str, Any]:
    return subscription_summary(ctx.engine, ctx.today)


@tool(
    "find_anomalies",
    "Unusual activity in the last N days: outsized charges for their category, possible duplicate "
    "charges, large first-time merchants, and category spending spikes.",
    {"days": {"type": "integer", "minimum": 1, "maximum": 180}},
)
def find_anomalies_tool(ctx: ToolContext, days: int = 30) -> dict[str, Any]:
    items = find_anomalies(ctx.engine, days=days, today=ctx.today)
    return {"window_days": days, "count": len(items), "anomalies": [a.as_dict() for a in items]}


@tool(
    "list_goals",
    "The user's saved financial goals with live progress. Goals persist across sessions.",
    {"include_inactive": {"type": "boolean"}},
)
def list_goals(ctx: ToolContext, include_inactive: bool = False) -> dict[str, Any]:
    return {"goals": ctx.goals.list(include_inactive=include_inactive)}


@tool(
    "create_goal",
    "Save a new goal. kind='savings' tracks money set aside toward target_amount (optionally by "
    "target_date). kind='spending_limit' caps monthly spend in one category at target_amount.",
    {
        "name": {"type": "string"},
        "kind": {"type": "string", "enum": ["savings", "spending_limit"]},
        "target_amount": {"type": "number", "exclusiveMinimum": 0},
        "category": _CATEGORY,
        "target_date": _DATE,
        "notes": {"type": "string"},
    },
    ["name", "kind", "target_amount"],
)
def create_goal(
    ctx: ToolContext,
    name: str,
    kind: str,
    target_amount: float,
    category: str | None = None,
    target_date: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    try:
        return {"goal": ctx.goals.create(name, kind, target_amount, category, target_date, notes)}
    except GoalError as exc:
        raise ToolError(str(exc)) from exc


@tool(
    "add_goal_contribution",
    "Record money the user set aside toward a savings goal.",
    {"goal_id": {"type": "integer"}, "amount": {"type": "number"}, "note": {"type": "string"}},
    ["goal_id", "amount"],
)
def add_goal_contribution(
    ctx: ToolContext, goal_id: int, amount: float, note: str | None = None
) -> dict[str, Any]:
    try:
        return {"goal": ctx.goals.add_contribution(goal_id, amount, note)}
    except GoalError as exc:
        raise ToolError(str(exc)) from exc


@tool(
    "update_goal_status",
    "Mark a goal achieved or abandoned (or re-activate it).",
    {
        "goal_id": {"type": "integer"},
        "status": {"type": "string", "enum": ["active", "achieved", "abandoned"]},
    },
    ["goal_id", "status"],
)
def update_goal_status(ctx: ToolContext, goal_id: int, status: str) -> dict[str, Any]:
    try:
        return {"goal": ctx.goals.set_status(goal_id, status)}
    except GoalError as exc:
        raise ToolError(str(exc)) from exc


@tool(
    "recategorize_merchant",
    "Correct the category for every transaction from a merchant. The correction is remembered and "
    "applied to future transactions. Use the exact merchant name returned by other tools.",
    {"merchant": {"type": "string"}, "category": _CATEGORY},
    ["merchant", "category"],
)
def recategorize_merchant(ctx: ToolContext, merchant: str, category: str) -> dict[str, Any]:
    updated = set_merchant_category(ctx.engine, merchant, category)
    if updated == 0:
        raise ToolError(
            f"No transactions found for merchant {merchant!r}; use search_transactions to find the exact name"
        )
    return {"merchant": merchant, "category": category, "transactions_updated": updated}


# ----- read-only SQL ----------------------------------------------------------------------------
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|grant|revoke|truncate|copy|"
    r"call|execute|load_extension)\b",
    re.IGNORECASE,
)
_ALLOWED_TABLES = {"transactions", "accounts"}
_TABLE_REF = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][\w.]*)", re.IGNORECASE)
SQL_ROW_LIMIT = 200


def validate_readonly_sql(query: str) -> str:
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        raise ToolError("Only a single statement is allowed")
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        raise ToolError("Only SELECT queries are allowed")
    if _FORBIDDEN.search(q):
        raise ToolError("Query contains a forbidden keyword")
    ctes = {m.lower() for m in re.findall(r"\b(\w+)\s+as\s*\(", q, re.IGNORECASE)}
    for table in _TABLE_REF.findall(q):
        name = table.lower()
        if name not in _ALLOWED_TABLES and name not in ctes:
            raise ToolError(f"Table {table!r} is not available; use transactions or accounts")
    return q


@tool(
    "run_sql",
    "Run a read-only SQL SELECT for questions the other tools can't answer. Tables: "
    "transactions(id, account_id, date, amount, raw_name, normalized_merchant, category, "
    "category_source, pending) where amount > 0 is spending; accounts(id, name, type, subtype, "
    "current_balance, available_balance). Categories 'Income' and 'Transfers' are not spending. "
    f"Results are capped at {SQL_ROW_LIMIT} rows.",
    {"query": {"type": "string"}},
    ["query"],
)
def run_sql(ctx: ToolContext, query: str) -> dict[str, Any]:
    q = validate_readonly_sql(query)
    wrapped = f"SELECT * FROM ({q}) AS sub LIMIT {SQL_ROW_LIMIT + 1}"
    with ctx.engine.connect() as conn:
        dialect = conn.engine.dialect.name
        if dialect == "sqlite":
            conn.exec_driver_sql("PRAGMA query_only = ON")
        elif dialect == "postgresql":
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        try:
            result = conn.execute(text(wrapped))
            columns = list(result.keys())
            rows = [[_jsonable(v) for v in r] for r in result.fetchall()]
        except Exception as exc:  # surface DB errors to the model so it can fix its query
            raise ToolError(f"SQL error: {exc.__class__.__name__}: {str(exc).splitlines()[0][:300]}") from exc
        finally:
            if dialect == "sqlite":
                conn.exec_driver_sql("PRAGMA query_only = OFF")
            conn.rollback()
    truncated = len(rows) > SQL_ROW_LIMIT
    return {
        "columns": columns,
        "rows": rows[:SQL_ROW_LIMIT],
        "row_count": min(len(rows), SQL_ROW_LIMIT),
        "truncated": truncated,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        return round(value, 2)
    return value


# ----- execution --------------------------------------------------------------------------------
_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_args(schema: dict[str, Any], args: dict[str, Any]) -> None:
    if not isinstance(args, dict):
        raise ToolError("Arguments must be a JSON object")
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"Missing required argument(s): {', '.join(missing)}")
    unknown = [k for k in args if k not in props]
    if unknown:
        raise ToolError(f"Unknown argument(s): {', '.join(unknown)}")
    for key, value in args.items():
        spec = props[key]
        expected = _TYPES.get(spec.get("type", ""))
        if value is None:
            continue
        if expected and (
            not isinstance(value, expected)
            or (spec.get("type") in ("integer", "number") and isinstance(value, bool))
        ):
            raise ToolError(f"Argument {key!r} must be of type {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"Argument {key!r} must be one of {spec['enum']}")


def tool_specs() -> list[ToolSpec]:
    return [t.spec for t in REGISTRY.values()]


def execute_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool; returns (json_result, is_error)."""
    entry = REGISTRY.get(name)
    if entry is None:
        return json.dumps({"error": f"Unknown tool {name!r}"}), True
    try:
        validate_args(entry.spec.parameters, args)
        clean = {k: v for k, v in args.items() if v is not None}
        result = entry.fn(ctx, **clean)
        return json.dumps(result, default=str), False
    except ToolError as exc:
        return json.dumps({"error": str(exc)}), True
    except Exception as exc:  # never let one bad tool call kill the conversation
        log.exception("Tool %s failed", name)
        return json.dumps({"error": f"{name} failed: {exc.__class__.__name__}"}), True

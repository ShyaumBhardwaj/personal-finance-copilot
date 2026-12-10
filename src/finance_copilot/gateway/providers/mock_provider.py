"""A deterministic, offline provider.

It lets the full system (function calling loop, categorization pipeline, gateway accounting) run in
CI and in demos with no API keys. For chat it routes the user's question to tools with simple
intent rules, then writes an answer from the tool results; for categorization it applies keyword
heuristics. It is intentionally simple: a real model does far better, which the eval shows.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from ..types import LLMRequest, LLMResponse, Message, ToolCall, Usage

_CATEGORY_WORDS = {
    "Groceries": ["grocer", "market", "safeway", "foods", "trader", "kroger", "aldi"],
    "Dining": [
        "pizza",
        "restaurant",
        "grill",
        "doordash",
        "sweetgreen",
        "burger",
        "taco",
        "sushi",
        "kitchen",
        "dining",
        "food",
    ],
    "Coffee": ["coffee", "cafe", "espresso", "starbucks", "bottle"],
    "Transportation": [
        "uber",
        "lyft",
        "shell",
        "chevron",
        "transit",
        "clipper",
        "parking",
        "fuel",
        "gas",
        "transport",
    ],
    "Travel": ["airline", "airlines", "hotel", "airbnb", "delta", "united", "travel"],
    "Shopping": ["amazon", "target", "best buy", "shop", "store", "walmart"],
    "Entertainment": ["steam", "theatre", "theater", "cinema", "game", "concert", "entertainment"],
    "Subscriptions": ["netflix", "spotify", "hulu", "subscr", "apple services", "chatgpt", "subscription"],
    "Health": ["walgreens", "cvs", "pharmacy", "equinox", "gym", "fitness", "health", "clinic"],
    "Utilities": ["pg&e", "electric", "comcast", "xfinity", "water", "utility", "utilities", "internet"],
    "Insurance": ["geico", "insurance", "allstate"],
    "Housing": ["rent", "apts", "apartment", "mortgage", "housing"],
    "Income": ["payroll", "salary", "deposit", "income"],
    "Transfers": ["transfer", "autopay", "zelle", "venmo"],
    "Fees": ["fee", "interest charge", "fees"],
}


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _last_user_text(messages: list[Message]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    return ""


def _keyword_category(text: str) -> tuple[str, float]:
    lowered = text.lower()
    for category, words in _CATEGORY_WORDS.items():
        if any(w in lowered for w in words):
            return category, 0.8
    return "Other", 0.3


def _month_bounds(today: date, months_back: int = 0) -> tuple[date, date]:
    year, month = today.year, today.month - months_back
    while month <= 0:
        month += 12
        year -= 1
    start = date(year, month, 1)
    next_month = date(year + (month == 12), month % 12 + 1, 1)
    end = min(next_month - timedelta(days=1), today)
    return start, end


def _date_range(text: str, today: date) -> tuple[date, date]:
    t = text.lower()
    if "last month" in t:
        return _month_bounds(today, 1)
    if "this month" in t or "so far" in t:
        return _month_bounds(today, 0)
    if "this year" in t or "ytd" in t:
        return date(today.year, 1, 1), today
    m = re.search(r"(?:last|past)\s+(\d+)\s+(day|week|month)s?", t)
    if m:
        n = int(m.group(1)) * {"day": 1, "week": 7, "month": 30}[m.group(2)]
        return today - timedelta(days=n - 1), today
    if "last week" in t or "past week" in t:
        return today - timedelta(days=6), today
    return today - timedelta(days=29), today


def _find_category(text: str) -> str | None:
    lowered = text.lower()
    for category, words in _CATEGORY_WORDS.items():
        if category.lower() in lowered or any(re.search(rf"\b{re.escape(w)}\b", lowered) for w in words):
            return category
    if "eating out" in lowered or "restaurants" in lowered:
        return "Dining"
    return None


def _money(value: float) -> str:
    return f"-${-value:,.2f}" if value < 0 else f"${value:,.2f}"


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock-copilot-1", today: date | None = None):
        self.model = model
        self._today = today

    @property
    def today(self) -> date:
        return self._today or date.today()

    def complete(self, request: LLMRequest) -> LLMResponse:
        prompt_text = "".join(m.content for m in request.messages)
        if request.purpose == "categorize":
            text, calls = self._categorize(request)
        else:
            text, calls = self._chat(request)
        out_text = text + json.dumps([c.arguments for c in calls])
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(input_tokens=_estimate_tokens(prompt_text), output_tokens=_estimate_tokens(out_text)),
            provider=self.name,
            model=self.model,
            stop_reason="tool_use" if calls else "end_turn",
        )

    # -- categorization --------------------------------------------------------------------
    def _categorize(self, request: LLMRequest) -> tuple[str, list[ToolCall]]:
        payload = _last_user_text(request.messages)
        match = re.search(r"<transactions>\s*(\[.*\])\s*</transactions>", payload, re.DOTALL)
        items = json.loads(match.group(1)) if match else []
        results = []
        for item in items:
            category, confidence = _keyword_category(
                f"{item.get('merchant', '')} {item.get('description', '')}"
            )
            results.append({"id": item["id"], "category": category, "confidence": confidence})
        return "", [ToolCall(id="mock_cat_1", name="submit_categories", arguments={"results": results})]

    # -- chat --------------------------------------------------------------------------------
    def _chat(self, request: LLMRequest) -> tuple[str, list[ToolCall]]:
        messages = request.messages
        if messages and messages[-1].role == "tool":
            return self._answer_from_tools(messages), []
        question = _last_user_text(messages)
        calls = self._route(question, {t.name for t in request.tools})
        if not calls:
            return (
                "I can help with spending summaries, subscriptions, unusual charges, cash flow and savings "
                "goals. Try: 'How much did I spend on dining this month?'",
                [],
            )
        return "", calls

    def _route(self, question: str, available: set[str]) -> list[ToolCall]:
        q = question.lower()
        start, end = _date_range(q, self.today)
        category = _find_category(q)
        calls: list[tuple[str, dict[str, Any]]] = []
        if "goal" in q or "saving for" in q or "save " in q:
            amount = re.search(r"\$?\s?([\d,]+(?:\.\d+)?)\s*(k)?", q)
            wants_create = any(
                w in q for w in ("create", "set", "add", "new", "start", "want to save", "i want")
            )
            if wants_create and amount:
                value = float(amount.group(1).replace(",", "")) * (1000 if amount.group(2) else 1)
                name_match = re.search(r"for (?:an? |my )?([a-z ]+?)(?: by| of| with|$|\.|,)", q)
                name = (
                    name_match.group(1).strip().title() if name_match else "Savings Goal"
                ) or "Savings Goal"
                args: dict[str, Any] = {"name": name, "kind": "savings", "target_amount": value}
                if category and ("spend" in q or "limit" in q or "budget" in q):
                    args = {
                        "name": f"{category} budget",
                        "kind": "spending_limit",
                        "target_amount": value,
                        "category": category,
                    }
                by = re.search(r"by (\d{4}-\d{2}-\d{2})", q)
                if by:
                    args["target_date"] = by.group(1)
                calls.append(("create_goal", args))
            else:
                calls.append(("list_goals", {}))
        elif any(w in q for w in ("subscription", "recurring", "subscribed")):
            calls.append(("list_subscriptions", {}))
        elif any(
            w in q for w in ("unusual", "anomal", "weird", "suspicious", "strange", "fraud", "duplicate")
        ):
            calls.append(("find_anomalies", {"days": 30}))
        elif "cash flow" in q or "cashflow" in q or "income" in q or "net" in q.split():
            calls.append(("get_cashflow", {"months": 3}))
        elif "compare" in q or " vs" in q or "versus" in q:
            a_start, a_end = _month_bounds(self.today, 0)
            b_start, b_end = _month_bounds(self.today, 1)
            args = {
                "period_a_start": a_start.isoformat(),
                "period_a_end": a_end.isoformat(),
                "period_b_start": b_start.isoformat(),
                "period_b_end": b_end.isoformat(),
            }
            if category:
                args["category"] = category
            calls.append(("compare_periods", args))
        elif any(w in q for w in ("merchant", "where do i", "most money", "top ")):
            calls.append(
                (
                    "get_top_merchants",
                    {"start_date": start.isoformat(), "end_date": end.isoformat(), "limit": 5},
                )
            )
        elif any(w in q for w in ("show", "list", "find", "transactions", "charges from")):
            args = {"start_date": start.isoformat(), "end_date": end.isoformat(), "limit": 10}
            if category:
                args["category"] = category
            calls.append(("search_transactions", args))
        elif any(w in q for w in ("spend", "spent", "how much", "budget", "cost")):
            args = {"start_date": start.isoformat(), "end_date": end.isoformat()}
            if category:
                args["category"] = category
            calls.append(("get_spending_summary", args))
        return [
            ToolCall(id=f"mock_call_{i}", name=n, arguments=a)
            for i, (n, a) in enumerate(calls)
            if n in available
        ]

    def _answer_from_tools(self, messages: list[Message]) -> str:
        names: dict[str, str] = {}
        for msg in messages:
            for call in msg.tool_calls:
                names[call.id] = call.name
        parts: list[str] = []
        i = len(messages) - 1
        while i >= 0 and messages[i].role == "tool":
            msg = messages[i]
            name = names.get(msg.tool_call_id or "", "")
            try:
                data = json.loads(msg.content)
            except json.JSONDecodeError:
                data = msg.content
            parts.insert(0, self._format(name, data, msg.is_error))
            i -= 1
        return "\n\n".join(p for p in parts if p)

    def _format(self, name: str, data: Any, is_error: bool) -> str:
        if is_error:
            return f"I couldn't complete that: {data}"
        if name == "get_spending_summary":
            lines = [
                f"You spent {_money(data['total_spend'])} from {data['start_date']} to {data['end_date']}."
            ]
            for row in data.get("by_category", [])[:5]:
                lines.append(f"- {row['category']}: {_money(row['total'])} ({row['count']} transactions)")
            return "\n".join(lines)
        if name == "get_top_merchants":
            lines = ["Your top merchants:"]
            lines += [
                f"- {r['merchant']}: {_money(r['total'])} across {r['count']} charges"
                for r in data.get("merchants", [])
            ]
            return "\n".join(lines)
        if name == "search_transactions":
            rows = data.get("transactions", [])
            lines = [f"Found {data.get('count', len(rows))} matching transactions:"]
            lines += [
                f"- {r['date']} {r['merchant']} {_money(r['amount'])} ({r['category']})" for r in rows[:10]
            ]
            return "\n".join(lines)
        if name == "list_subscriptions":
            subs = data.get("subscriptions", [])
            lines = [
                f"You have {len(subs)} recurring charges costing about {_money(data.get('total_monthly', 0))}/month "
                f"({_money(data.get('total_annual', 0))}/year)."
            ]
            for s in subs:
                note = f" ⚠ {s['alert']}" if s.get("alert") else ""
                lines.append(f"- {s['merchant']}: {_money(s['last_amount'])} {s['cadence']}{note}")
            return "\n".join(lines)
        if name == "find_anomalies":
            items = data.get("anomalies", [])
            if not items:
                return "Nothing unusual in that window."
            lines = [f"I found {len(items)} charges worth a look:"]
            lines += [f"- {a['date']} {a['merchant']} {_money(a['amount'])}: {a['reason']}" for a in items]
            return "\n".join(lines)
        if name == "get_cashflow":
            lines = ["Monthly cash flow:"]
            lines += [
                f"- {m['month']}: income {_money(m['income'])}, spending {_money(m['spending'])}, net {_money(m['net'])}"
                for m in data.get("months", [])
            ]
            return "\n".join(lines)
        if name == "compare_periods":
            a, b = data["period_a"], data["period_b"]
            direction = "more" if data["change"] > 0 else "less"
            return (
                f"You spent {_money(a['total'])} in {a['start_date']}..{a['end_date']} vs {_money(b['total'])} in "
                f"{b['start_date']}..{b['end_date']}: {_money(abs(data['change']))} {direction}."
            )
        if name in ("list_goals", "create_goal", "add_goal_contribution", "update_goal_status"):
            goals = data.get("goals") or ([data["goal"]] if data.get("goal") else [])
            if not goals:
                return "You don't have any goals yet. Tell me what you're saving for and I'll track it."
            prefix = "Created your goal." if name == "create_goal" else "Here's where your goals stand:"
            lines = [prefix]
            for g in goals:
                lines.append(f"- #{g['id']} {g['name']}: {g['progress_summary']}")
            return "\n".join(lines)
        return json.dumps(data, indent=2, default=str)[:1500]

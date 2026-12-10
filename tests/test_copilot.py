import json

import pytest

from finance_copilot.copilot.agent import Copilot
from finance_copilot.copilot.tools import (
    ToolContext,
    ToolError,
    execute_tool,
    tool_specs,
    validate_readonly_sql,
)
from finance_copilot.gateway import LLMGateway, LLMResponse, ToolCall, Usage

from .conftest import TODAY


# ---- tools -------------------------------------------------------------------------------------
def test_tool_specs_are_valid_json_schema_objects():
    specs = tool_specs()
    assert len(specs) >= 12
    for s in specs:
        assert s.parameters["type"] == "object" and s.parameters["additionalProperties"] is False
        assert set(s.parameters["required"]) <= set(s.parameters["properties"])


def test_tool_argument_validation_returns_errors(synced):
    ctx = ToolContext(synced, TODAY)
    out, err = execute_tool(ctx, "get_spending_summary", {"start_date": "2026-03-01"})
    assert err and "Missing required" in json.loads(out)["error"]
    out, err = execute_tool(
        ctx,
        "get_spending_summary",
        {"start_date": "2026-03-01", "end_date": "2026-03-10", "category": "Crypto"},
    )
    assert err and "must be one of" in json.loads(out)["error"]
    out, err = execute_tool(
        ctx, "get_spending_summary", {"start_date": "03/01/2026", "end_date": "2026-03-10"}
    )
    assert err and "ISO date" in json.loads(out)["error"]
    out, err = execute_tool(ctx, "nope", {})
    assert err


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM transactions",
        "SELECT 1; DROP TABLE transactions",
        "select * from llm_calls",
        "select * from sqlite_master",
        "WITH x AS (SELECT 1) INSERT INTO goals VALUES (1)",
        "PRAGMA table_info(transactions)",
    ],
)
def test_sql_guard_rejects_unsafe_queries(query):
    with pytest.raises(ToolError):
        validate_readonly_sql(query)


def test_run_sql_answers_ad_hoc_questions(synced):
    ctx = ToolContext(synced, TODAY)
    q = (
        "WITH m AS (SELECT normalized_merchant, COUNT(*) AS n FROM transactions WHERE amount > 0 GROUP BY normalized_merchant) "
        "SELECT normalized_merchant, n FROM m ORDER BY n DESC"
    )
    out, err = execute_tool(ctx, "run_sql", {"query": q})
    data = json.loads(out)
    assert not err and data["columns"] == ["normalized_merchant", "n"] and data["row_count"] > 5
    # The connection is left writable for the rest of the app
    out, err = execute_tool(ctx, "create_goal", {"name": "x", "kind": "savings", "target_amount": 10})
    assert not err


def test_recategorize_tool(synced):
    ctx = ToolContext(synced, TODAY)
    out, err = execute_tool(ctx, "recategorize_merchant", {"merchant": "Chipotle", "category": "Dining"})
    assert not err and json.loads(out)["transactions_updated"] > 0
    out, err = execute_tool(ctx, "recategorize_merchant", {"merchant": "Nope Inc", "category": "Dining"})
    assert err


# ---- agent loop --------------------------------------------------------------------------------
def test_copilot_answers_with_tools(synced, mock_gateway):
    bot = Copilot(synced, mock_gateway, today=TODAY)
    r = bot.ask("How much did I spend on groceries this month?")
    assert [c["name"] for c in r.tool_calls] == ["get_spending_summary"]
    assert r.tool_calls[0]["arguments"]["category"] == "Groceries"
    assert "$" in r.answer and r.steps == 2


def test_sessions_and_goals_persist(synced, mock_gateway):
    bot = Copilot(synced, mock_gateway, today=TODAY)
    r1 = bot.ask("I want to save $4000 for a new laptop by 2026-12-01")
    assert r1.tool_calls[0]["name"] == "create_goal"
    # Same session: full history is kept (user, assistant+tool call, tool result, answer)
    r2 = bot.ask("show my subscriptions", r1.session_id)
    assert r2.session_id == r1.session_id
    assert len(bot.history(r1.session_id)) == 8
    # A brand-new session and a brand-new Copilot still see the goal (it lives in the DB)
    fresh = Copilot(synced, mock_gateway, today=TODAY)
    assert "New Laptop" in fresh._system_prompt()
    r3 = fresh.ask("how are my goals doing?")
    assert r3.session_id != r1.session_id and "New Laptop" in r3.answer


class _ScriptedLLM:
    """Calls a tool with bad args first, then fixes them, then answers."""

    name, model = "scripted", "scripted-1"

    def __init__(self):
        self.seen = []

    def complete(self, request):
        self.seen.append(request.messages[-1])
        n = len(self.seen)
        if n == 1:
            calls = [
                ToolCall("a", "get_spending_summary", {"start_date": "yesterday", "end_date": "2026-03-18"})
            ]
        elif n == 2:
            assert request.messages[-1].is_error
            calls = [
                ToolCall("b", "get_spending_summary", {"start_date": "2026-03-01", "end_date": "2026-03-18"})
            ]
        else:
            return LLMResponse("Done.", [], Usage(10, 2), self.name, self.model)
        return LLMResponse("", calls, Usage(10, 2), self.name, self.model)


def test_copilot_recovers_from_tool_errors(synced):
    llm = _ScriptedLLM()
    gw = LLMGateway(synced, {"chat": [llm]}, sleep=lambda s: None)
    r = Copilot(synced, gw, today=TODAY).ask("spend this month?")
    assert r.answer == "Done." and [c["is_error"] for c in r.tool_calls] == [True, False]


class _Looping:
    name, model = "loop", "loop-1"

    def complete(self, request):
        return LLMResponse(
            "", [ToolCall(f"x{len(request.messages)}", "list_goals", {})], Usage(1, 1), self.name, self.model
        )


def test_copilot_step_limit(synced):
    gw = LLMGateway(synced, {"chat": [_Looping()]}, sleep=lambda s: None)
    r = Copilot(synced, gw, today=TODAY).ask("loop forever")
    assert "step limit" in r.answer

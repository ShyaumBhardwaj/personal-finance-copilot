from sqlalchemy import select

from finance_copilot.categorization.llm import LLMCategorizer
from finance_copilot.categorization.pipeline import CategorizationPipeline, set_merchant_category
from finance_copilot.categorization.rules import CATEGORIES, apply_rules
from finance_copilot.db import merchant_categories, transactions
from finance_copilot.gateway import LLMResponse, ToolCall, Usage
from finance_copilot.ingestion.fixtures import generate_fixture_data
from finance_copilot.ingestion.sources import FixtureSource
from finance_copilot.ingestion.sync import sync_transactions

from .conftest import TODAY


def test_rules_match_and_respect_direction():
    m = apply_rules("Acme Corp Payroll", "ACME CORP PAYROLL PPD", -3000, None)
    assert m.category == "Income" and m.source == "rule"
    # payroll rule only applies to inflows
    assert apply_rules("Acme Corp Payroll", "ACME CORP PAYROLL", 50, None) is None
    assert apply_rules("Uber Eats", "UBER EATS", 20, None).category == "Dining"
    assert apply_rules("Uber", "UBER TRIP", 20, None).category == "Transportation"


def test_plaid_hint_is_a_weaker_signal():
    m = apply_rules("Some Diner", "SOME DINER", 20, "FOOD_AND_DRINK")
    assert m.source == "plaid" and m.confidence < 0.75


def _labels():
    return {t["transaction_id"]: t["_label"] for t in generate_fixture_data(end=TODAY)["transactions"]}


def test_hybrid_pipeline_categorizes_everything_and_learns(engine, mock_gateway):
    sync_transactions(engine, FixtureSource(end=TODAY))
    pipeline = CategorizationPipeline(engine, LLMCategorizer(mock_gateway))
    report = pipeline.run()
    assert report.total > 300
    assert report.by_source["rule"] > report.by_source["llm"] > 0
    # LLM work is de-duplicated per merchant
    assert report.llm_merchants < report.by_source["llm"]

    with engine.connect() as conn:
        rows = conn.execute(select(transactions.c.id, transactions.c.category)).fetchall()
        learned = conn.execute(select(merchant_categories)).fetchall()
    assert all(r.category in CATEGORIES for r in rows)
    labels = _labels()
    accuracy = sum(labels[r.id] == r.category for r in rows) / len(rows)
    assert accuracy > 0.9
    assert learned and all(m.source == "llm" for m in learned)

    # Re-running over everything uses merchant memory instead of new LLM calls.
    calls_before = mock_gateway.cost_report()["total_calls"]
    report2 = pipeline.run(recategorize_all=True)
    assert report2.by_source["memory"] > 0
    assert mock_gateway.cost_report()["total_calls"] - calls_before <= 1


def test_rules_only_mode_falls_back_without_llm(engine):
    sync_transactions(engine, FixtureSource(end=TODAY))
    report = CategorizationPipeline(engine, None).run()
    assert report.by_source["fallback"] > 0
    assert "llm" not in report.by_source


def test_manual_correction_wins_and_persists(engine, mock_gateway):
    sync_transactions(engine, FixtureSource(end=TODAY))
    CategorizationPipeline(engine, LLMCategorizer(mock_gateway)).run()
    n = set_merchant_category(engine, "Chipotle", "Dining")
    assert n > 0
    report = CategorizationPipeline(engine, LLMCategorizer(mock_gateway)).run(recategorize_all=True)
    assert report.by_source["manual"] == n
    with engine.connect() as conn:
        cats = {
            r.category
            for r in conn.execute(
                select(transactions.c.category).where(transactions.c.normalized_merchant == "Chipotle")
            )
        }
    assert cats == {"Dining"}


class _BadLLM:
    """Returns an invalid category, an unknown id, and omits one item."""

    def complete(self, request):
        return LLMResponse(
            text="",
            tool_calls=[
                ToolCall(
                    "c1",
                    "submit_categories",
                    {
                        "results": [
                            {"id": "a", "category": "Crypto", "confidence": 0.99},
                            {"id": "zzz", "category": "Dining", "confidence": 1},
                        ]
                    },
                )
            ],
            usage=Usage(),
            provider="fake",
            model="fake",
        )


def test_llm_output_is_validated():
    labels = LLMCategorizer(_BadLLM()).categorize(
        [
            {"id": "a", "merchant": "X", "description": "X", "amount": 1},
            {"id": "b", "merchant": "Y", "description": "Y", "amount": 2},
        ]
    )
    assert labels["a"].category == "Other" and labels["a"].confidence == 0.0
    assert "zzz" not in labels and "b" not in labels

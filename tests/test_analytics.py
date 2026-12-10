from datetime import date, timedelta

import pytest

from finance_copilot.analytics import spending
from finance_copilot.analytics.anomalies import find_anomalies, robust_z
from finance_copilot.analytics.goals import GoalError, GoalService
from finance_copilot.analytics.subscriptions import detect_recurring, find_recurring
from finance_copilot.db import make_engine

from .conftest import TODAY


# ---- subscriptions -----------------------------------------------------------------------------
def _monthly(n, amount, start=date(2025, 6, 5)):
    return [(start + timedelta(days=30 * i), amount) for i in range(n)]


def test_detects_monthly_subscription():
    r = detect_recurring(_monthly(5, 15.49), "Netflix", "Subscriptions", today=date(2025, 10, 10))
    assert r.cadence == "monthly" and r.kind == "subscription" and r.status == "active"
    assert r.annual_cost == pytest.approx(15.49 * 12)


def test_irregular_merchant_is_not_recurring():
    days = [0, 3, 4, 19, 22, 40, 41, 77]
    charges = [(date(2025, 1, 1) + timedelta(days=d), 6.0) for d in days]
    assert detect_recurring(charges, "Coffee", "Coffee", today=date(2025, 4, 1)) is None


def test_price_increase_and_cancellation_alerts():
    charges = _monthly(4, 11.99) + [(date(2025, 6, 5) + timedelta(days=120), 12.99)]
    r = detect_recurring(charges, "Spotify", "Subscriptions", today=date(2025, 10, 5))
    assert "price increased" in r.alert
    stale = detect_recurring(_monthly(4, 17.99), "Hulu", "Subscriptions", today=date(2026, 1, 1))
    assert stale.status == "possibly_cancelled"


def test_fixture_subscriptions(synced):
    found = {r.merchant: r for r in find_recurring(synced, today=TODAY)}
    for name in ("Netflix", "Spotify", "Apple Services", "Comcast Xfinity"):
        assert found[name].cadence == "monthly"
    assert "price increased" in (found["Spotify"].alert or "")
    assert found["Hulu"].status == "possibly_cancelled"
    assert found["PG&E Web Online Payment"].kind == "bill"
    assert "Blue Bottle Coffee Oakland" not in found


# ---- anomalies ---------------------------------------------------------------------------------
def test_robust_z():
    hist = [10, 11, 9, 10, 12, 10, 11]
    assert robust_z(10, hist) == pytest.approx(0)
    assert robust_z(100, hist) > 10
    assert robust_z(100, [1, 2]) == 0.0  # not enough history


def test_fixture_anomalies(synced):
    found = find_anomalies(synced, days=30, today=TODAY)
    kinds = {(a.kind, a.merchant) for a in found}
    assert ("amount_outlier", "Best Buy San Francisco") in kinds
    assert ("duplicate_charge", "Nopa Restaurant San Francisco") in kinds
    assert ("new_merchant", "United Airlines") in kinds
    # Regular, if pricey, recurring charges are not flagged as outliers
    assert not any(a.merchant == "Equinox Membership" for a in found)


# ---- spending ----------------------------------------------------------------------------------
def test_spending_excludes_transfers_and_income(synced):
    s = spending.spending_summary(synced, TODAY - timedelta(days=89), TODAY)
    cats = {r["category"] for r in s["by_category"]}
    assert "Transfers" not in cats and "Income" not in cats
    assert s["total_spend"] == pytest.approx(sum(r["total"] for r in s["by_category"]), abs=0.05)


def test_cashflow_and_compare(synced):
    cf = spending.monthly_cashflow(synced, 3, TODAY)
    assert len(cf["months"]) == 3 and all(m["income"] > 0 for m in cf["months"])
    cmp = spending.compare_periods(
        synced, date(2026, 2, 1), date(2026, 2, 28), date(2026, 1, 1), date(2026, 1, 31)
    )
    assert cmp["change"] == pytest.approx(cmp["period_a"]["total"] - cmp["period_b"]["total"], abs=0.01)


def test_search_transactions(synced):
    res = spending.search_transactions(synced, query="netflix", limit=3)
    assert res["count"] >= 3 and len(res["transactions"]) == 3
    assert all(t["merchant"] == "Netflix" for t in res["transactions"])


# ---- goals -------------------------------------------------------------------------------------
def test_savings_goal_progress_and_achievement(engine):
    svc = GoalService(engine, today=TODAY)
    g = svc.create("Emergency fund", "savings", 3000, target_date=TODAY + timedelta(days=180))
    g = svc.add_contribution(g["id"], 1000)
    assert g["current_amount"] == 1000 and g["percent_complete"] == pytest.approx(0.333, abs=1e-3)
    assert g["required_monthly"] > 0
    g = svc.add_contribution(g["id"], 2000)
    assert g["status"] == "achieved"
    assert svc.list() == [] and len(svc.list(include_inactive=True)) == 1


def test_spending_limit_goal_uses_live_transactions(synced):
    svc = GoalService(synced, today=TODAY)
    g = svc.create("Dining cap", "spending_limit", 300, category="Dining")
    month = spending.spending_summary(synced, TODAY.replace(day=1), TODAY, "Dining")["total_spend"]
    assert g["current_amount"] == pytest.approx(month)
    assert "projected_month_end" in g


def test_goal_validation(engine):
    svc = GoalService(engine, today=TODAY)
    with pytest.raises(GoalError):
        svc.create("x", "spending_limit", 100)  # missing category
    with pytest.raises(GoalError):
        svc.create("x", "savings", -5)
    with pytest.raises(GoalError):
        svc.create("x", "savings", 5, target_date="2000-01-01")


def test_goals_persist_across_connections(engine):
    GoalService(engine, today=TODAY).create("House", "savings", 50000)
    fresh = make_engine(str(engine.url.render_as_string(hide_password=False)))
    assert [g["name"] for g in GoalService(fresh, today=TODAY).list()] == ["House"]
    fresh.dispose()

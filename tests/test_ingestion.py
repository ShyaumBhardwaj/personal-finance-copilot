from sqlalchemy import func, select

from finance_copilot.db import accounts, sync_cursors, transactions
from finance_copilot.ingestion.sources import FixtureSource, SyncPage
from finance_copilot.ingestion.sync import sync_transactions
from finance_copilot.merchants import normalize_merchant

from .conftest import TODAY


def _count(engine):
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(transactions)).scalar()


def test_normalize_merchant_strips_processor_noise():
    assert normalize_merchant("SQ *BLUE BOTTLE COFFEE #0423 OAKLAND CA") == "Blue Bottle Coffee Oakland"
    assert normalize_merchant("NETFLIX.COM 866-579-7172 CA") == "Netflix"
    assert normalize_merchant("TST* JOE'S PIZZA NY") == "Joe's Pizza"
    assert normalize_merchant("AMZN Mktp US*2K4RT1") == "Amazon"
    assert normalize_merchant("WHOLEFDS MKT 10234 SAN FRANCISCO CA") == "Whole Foods"
    assert normalize_merchant("PG&E WEB ONLINE PAYMENT") == "PG&E Web Online Payment"
    # The provider's cleaned merchant name wins when present
    assert normalize_merchant("STARBUCKS STORE 08812", "Starbucks") == "Starbucks"


def test_fixture_data_is_deterministic():
    a = FixtureSource(end=TODAY)._transactions
    b = FixtureSource(end=TODAY)._transactions
    assert a == b
    assert len({t["transaction_id"] for t in a}) == len(a)


def test_sync_is_idempotent_and_pages(engine):
    first = sync_transactions(engine, FixtureSource(end=TODAY, page_size=100))
    assert first.pages > 1
    n = _count(engine)
    assert n == first.added > 300
    second = sync_transactions(engine, FixtureSource(end=TODAY, page_size=100))
    assert second.added == 0 and _count(engine) == n
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(accounts)).scalar() == 2
        assert conn.execute(select(sync_cursors.c.cursor)).scalar() == str(n)


class _ScriptedSource:
    """Replays Plaid-style pages: one add, then a modification and a removal."""

    name = "scripted"
    item_id = "item_x"

    def __init__(self, pages):
        self.pages = pages
        self.cursors_seen = []

    def get_accounts(self):
        return [{"account_id": "a1", "name": "Checking", "balances": {"current": 10}}]

    def sync_page(self, cursor):
        self.cursors_seen.append(cursor)
        return self.pages[int(cursor or 0)]


def _plaid_txn(tid, amount, name="COFFEE SHOP", pending=False):
    return {
        "transaction_id": tid,
        "account_id": "a1",
        "date": "2026-03-01",
        "amount": amount,
        "name": name,
        "pending": pending,
    }


def test_sync_applies_modified_and_removed(engine):
    pages = [
        SyncPage(
            added=[_plaid_txn("t1", 5.0, pending=True), _plaid_txn("t2", 9.0)], next_cursor="1", has_more=True
        ),
        SyncPage(modified=[_plaid_txn("t1", 5.5)], removed=["t2"], next_cursor="2", has_more=False),
    ]
    src = _ScriptedSource(pages)
    result = sync_transactions(engine, src)
    assert (result.added, result.modified, result.removed) == (2, 1, 1)
    assert src.cursors_seen == [None, "1"]
    with engine.connect() as conn:
        rows = conn.execute(
            select(transactions.c.id, transactions.c.amount, transactions.c.pending)
        ).fetchall()
    assert [(r.id, r.amount, r.pending) for r in rows] == [("t1", 5.5, False)]

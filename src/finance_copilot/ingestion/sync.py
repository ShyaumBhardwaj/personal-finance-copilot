"""Idempotent, cursor-based sync from a DataSource into the database."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from ..config import Settings
from ..db import accounts, sync_cursors, transactions, upsert, utcnow
from ..merchants import normalize_merchant
from .sources import DataSource, FixtureSource, PlaidSandboxSource

log = logging.getLogger(__name__)


@dataclass
class SyncResult:
    source: str
    item_id: str
    accounts: int = 0
    added: int = 0
    modified: int = 0
    removed: int = 0
    pages: int = 0


def _as_date(value: Any) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def transaction_row(t: dict[str, Any]) -> dict[str, Any]:
    """Map a Plaid transaction object onto our ``transactions`` row."""
    pfc = t.get("personal_finance_category") or {}
    raw_name = t.get("name") or t.get("original_description") or t.get("merchant_name") or "Unknown"
    return {
        "id": t["transaction_id"],
        "account_id": t["account_id"],
        "date": _as_date(t["date"]),
        "authorized_date": _as_date(t.get("authorized_date")),
        "amount": float(t["amount"]),
        "iso_currency_code": t.get("iso_currency_code") or "USD",
        "raw_name": raw_name,
        "merchant_name": t.get("merchant_name"),
        "normalized_merchant": normalize_merchant(raw_name, t.get("merchant_name")),
        "plaid_category": pfc.get("primary"),
        "plaid_category_detailed": pfc.get("detailed"),
        "payment_channel": t.get("payment_channel"),
        "pending": bool(t.get("pending", False)),
        "updated_at": utcnow(),
    }


def account_row(a: dict[str, Any], item_id: str) -> dict[str, Any]:
    balances = a.get("balances") or {}
    return {
        "id": a["account_id"],
        "item_id": item_id,
        "name": a.get("name") or "Account",
        "official_name": a.get("official_name"),
        "type": str(a.get("type")) if a.get("type") else None,
        "subtype": str(a.get("subtype")) if a.get("subtype") else None,
        "mask": a.get("mask"),
        "current_balance": balances.get("current"),
        "available_balance": balances.get("available"),
        "iso_currency_code": balances.get("iso_currency_code") or "USD",
        "updated_at": utcnow(),
    }


def build_source(
    settings: Settings, engine: Engine | None = None, prefer: str | None = None, today: date | None = None
) -> DataSource:
    choice = (prefer or settings.data_source or "auto").lower()
    if choice == "auto":
        choice = "plaid" if settings.plaid_enabled else "fixtures"
    if choice == "fixtures":
        return FixtureSource(end=today)
    if choice == "plaid":
        if not settings.plaid_enabled:
            raise RuntimeError("PLAID_CLIENT_ID and PLAID_SECRET must be set to use the Plaid source.")
        token = None
        if engine is not None:
            with engine.connect() as conn:
                token = conn.execute(
                    select(sync_cursors.c.access_token).where(sync_cursors.c.source == "plaid")
                ).scalar()
        return PlaidSandboxSource(
            settings.plaid_client_id or "",
            settings.plaid_secret or "",
            env=settings.plaid_env,
            institution_id=settings.plaid_institution_id,
            access_token=token,
        )
    raise ValueError(f"Unknown data source {choice!r}")


def sync_transactions(engine: Engine, source: DataSource, max_pages: int = 200) -> SyncResult:
    """Pull every page since the stored cursor and apply it transactionally, page by page.

    Re-running is safe: rows are upserted by Plaid's stable ``transaction_id`` and the cursor only
    advances after a page is committed.
    """
    acct_rows = source.get_accounts()
    result = SyncResult(source=source.name, item_id=source.item_id)
    with engine.begin() as conn:
        result.accounts = upsert(conn, accounts, [account_row(a, source.item_id) for a in acct_rows], ["id"])
        cursor = conn.execute(
            select(sync_cursors.c.cursor).where(sync_cursors.c.item_id == source.item_id)
        ).scalar()

    has_more = True
    while has_more and result.pages < max_pages:
        page = source.sync_page(cursor)
        result.pages += 1
        with engine.begin() as conn:
            changed = [transaction_row(t) for t in [*page.added, *page.modified]]
            upsert(conn, transactions, changed, ["id"])
            if page.removed:
                conn.execute(delete(transactions).where(transactions.c.id.in_(page.removed)))
            upsert(
                conn,
                sync_cursors,
                [
                    {
                        "item_id": source.item_id,
                        "source": source.name,
                        "cursor": page.next_cursor,
                        "access_token": getattr(source, "_access_token", None),
                        "updated_at": utcnow(),
                    }
                ],
                ["item_id"],
            )
        result.added += len(page.added)
        result.modified += len(page.modified)
        result.removed += len(page.removed)
        cursor = page.next_cursor
        has_more = page.has_more
    log.info("Sync complete: %s", result)
    return result

"""Database schema and helpers (SQLAlchemy Core; works on SQLite and Postgres)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Connection, Engine

metadata = MetaData()


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


accounts = Table(
    "accounts",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("item_id", String(64)),
    Column("name", String(200), nullable=False),
    Column("official_name", String(200)),
    Column("type", String(40)),
    Column("subtype", String(40)),
    Column("mask", String(8)),
    Column("current_balance", Float),
    Column("available_balance", Float),
    Column("iso_currency_code", String(8), default="USD"),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
)

# Plaid sign convention: positive amount = money leaving the account, negative = money coming in.
transactions = Table(
    "transactions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("account_id", String(64), ForeignKey("accounts.id"), nullable=False),
    Column("date", Date, nullable=False),
    Column("authorized_date", Date),
    Column("amount", Float, nullable=False),
    Column("iso_currency_code", String(8), default="USD"),
    Column("raw_name", String(300), nullable=False),
    Column("merchant_name", String(200)),
    Column("normalized_merchant", String(200), nullable=False),
    Column("plaid_category", String(100)),
    Column("plaid_category_detailed", String(150)),
    Column("payment_channel", String(30)),
    Column("pending", Boolean, default=False, nullable=False),
    Column("category", String(60)),
    Column("category_source", String(20)),  # manual | memory | rule | plaid | llm | fallback
    Column("category_confidence", Float),
    Column("created_at", DateTime, default=utcnow),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
    Index("ix_transactions_date", "date"),
    Index("ix_transactions_category_date", "category", "date"),
    Index("ix_transactions_merchant", "normalized_merchant"),
)

sync_cursors = Table(
    "sync_cursors",
    metadata,
    Column("item_id", String(64), primary_key=True),
    Column("source", String(20), nullable=False),
    Column("cursor", Text),
    # Sandbox convenience only. In production, keep access tokens in a secrets manager / KMS.
    Column("access_token", Text),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
)

# Learned merchant -> category mappings. Populated by LLM results and user corrections, so the
# same merchant never needs a second LLM call.
merchant_categories = Table(
    "merchant_categories",
    metadata,
    Column("normalized_merchant", String(200), primary_key=True),
    Column("category", String(60), nullable=False),
    Column("source", String(20), nullable=False),  # llm | manual
    Column("confidence", Float, nullable=False),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
)

goals = Table(
    "goals",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(200), nullable=False),
    Column("kind", String(20), nullable=False),  # savings | spending_limit
    Column("target_amount", Float, nullable=False),
    Column("category", String(60)),  # spending_limit goals only
    Column("start_date", Date, nullable=False),
    Column("target_date", Date),
    Column("status", String(20), nullable=False, default="active"),  # active | achieved | abandoned
    Column("notes", Text),
    Column("created_at", DateTime, default=utcnow),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
)

goal_contributions = Table(
    "goal_contributions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("goal_id", Integer, ForeignKey("goals.id", ondelete="CASCADE"), nullable=False),
    Column("date", Date, nullable=False),
    Column("amount", Float, nullable=False),
    Column("note", Text),
    Column("created_at", DateTime, default=utcnow),
)

chat_sessions = Table(
    "chat_sessions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("title", String(200)),
    Column("created_at", DateTime, default=utcnow),
    Column("updated_at", DateTime, default=utcnow, onupdate=utcnow),
)

chat_messages = Table(
    "chat_messages",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String(64), ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False),
    Column("role", String(20), nullable=False),
    Column("payload", JSON, nullable=False),
    Column("created_at", DateTime, default=utcnow),
    Index("ix_chat_messages_session", "session_id", "id"),
)

llm_calls = Table(
    "llm_calls",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, default=utcnow),
    Column("purpose", String(40), nullable=False),
    Column("provider", String(40), nullable=False),
    Column("model", String(80), nullable=False),
    Column("attempt", Integer, nullable=False, default=1),
    Column("success", Boolean, nullable=False),
    Column("cache_hit", Boolean, nullable=False, default=False),
    Column("input_tokens", Integer, default=0),
    Column("output_tokens", Integer, default=0),
    Column("cached_input_tokens", Integer, default=0),
    Column("cost_usd", Float, default=0.0),
    Column("latency_ms", Float, default=0.0),
    Column("error", Text),
    Index("ix_llm_calls_created", "created_at"),
)

llm_cache = Table(
    "llm_cache",
    metadata,
    Column("key", String(64), primary_key=True),
    Column("response", JSON, nullable=False),
    Column("created_at", DateTime, default=utcnow),
    Column("expires_at", DateTime, nullable=False),
)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        path = url.removeprefix("sqlite:///")
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
    engine = create_engine(url, future=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()

    return engine


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)


def upsert(conn: Connection, table: Table, rows: Sequence[dict[str, Any]], key: Iterable[str]) -> int:
    """Dialect-aware INSERT ... ON CONFLICT DO UPDATE."""
    if not rows:
        return 0
    key = list(key)
    dialect = conn.engine.dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    else:  # pragma: no cover
        raise NotImplementedError(f"upsert not implemented for {dialect}")
    stmt = dialect_insert(table)
    update_cols = {c: stmt.excluded[c] for c in rows[0] if c not in key}
    stmt = (
        stmt.on_conflict_do_update(index_elements=key, set_=update_cols)
        if update_cols
        else stmt.on_conflict_do_nothing(index_elements=key)
    )
    conn.execute(stmt, list(rows))
    return len(rows)

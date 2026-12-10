from __future__ import annotations

import os
from datetime import date

import pytest

from finance_copilot.categorization.llm import LLMCategorizer
from finance_copilot.categorization.pipeline import CategorizationPipeline
from finance_copilot.db import init_db, make_engine, metadata
from finance_copilot.gateway import LLMGateway
from finance_copilot.gateway.providers.mock_provider import MockProvider
from finance_copilot.ingestion.sources import FixtureSource
from finance_copilot.ingestion.sync import sync_transactions

TODAY = date(2026, 3, 18)


@pytest.fixture
def engine(tmp_path):
    """SQLite by default; set TEST_DATABASE_URL to run the suite against Postgres."""
    url = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    eng = make_engine(url)
    metadata.drop_all(eng)
    init_db(eng)
    yield eng
    metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture
def mock_gateway(engine):
    return LLMGateway(
        engine,
        {
            "chat": [MockProvider("mock-copilot-1", today=TODAY)],
            "categorize": [MockProvider("mock-categorizer-1", today=TODAY)],
        },
        sleep=lambda _s: None,
    )


@pytest.fixture
def synced(engine, mock_gateway):
    """Database with fixture data synced and categorized."""
    sync_transactions(engine, FixtureSource(end=TODAY))
    CategorizationPipeline(engine, LLMCategorizer(mock_gateway)).run()
    return engine

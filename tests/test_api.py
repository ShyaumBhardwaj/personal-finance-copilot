import dataclasses

import pytest
from fastapi.testclient import TestClient

from finance_copilot.api import api, get_app
from finance_copilot.app import FinanceApp
from finance_copilot.config import Settings

from .conftest import TODAY


@pytest.fixture
def client(engine):
    settings = dataclasses.replace(
        Settings(),
        llm_providers=("mock",),
        database_url=str(engine.url),
        chat_models={"mock": "mock-copilot-1"},
        categorize_models={"mock": "mock-categorizer-1"},
    )
    fa = FinanceApp(settings, engine, today=TODAY)
    api.dependency_overrides[get_app] = lambda: fa
    yield TestClient(api)
    api.dependency_overrides.clear()


def test_end_to_end_http(client):
    assert client.get("/health").json() == {"status": "ok"}
    sync = client.post("/sync", params={"source": "fixtures"}).json()
    assert sync["sync"]["added"] > 300 and sync["categorization"]["total"] > 300

    subs = client.get("/subscriptions").json()
    assert subs["active_count"] >= 5

    assert any(a["kind"] == "duplicate_charge" for a in client.get("/anomalies").json())

    goal = client.post("/goals", json={"name": "Trip", "target_amount": 1200, "target_date": "2026-09-01"})
    assert goal.status_code == 201
    gid = goal.json()["id"]
    assert client.post(f"/goals/{gid}/contributions", json={"amount": 200}).json()["current_amount"] == 200
    assert client.post("/goals/999/contributions", json={"amount": 1}).status_code == 404
    assert (
        client.post("/goals", json={"name": "bad", "kind": "spending_limit", "target_amount": 5}).status_code
        == 422
    )

    chat = client.post("/chat", json={"message": "What subscriptions do I have?"}).json()
    assert chat["tool_calls"][0]["name"] == "list_subscriptions"
    msgs = client.get(f"/sessions/{chat['session_id']}/messages").json()
    assert msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant"

    costs = client.get("/costs").json()
    assert costs["total_calls"] >= 3

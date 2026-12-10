"""Plaid source against a mocked Plaid REST API (httpx.MockTransport)."""

import json

import httpx
import pytest

from finance_copilot.ingestion.sources import PlaidError, PlaidSandboxSource
from finance_copilot.ingestion.sync import sync_transactions


def _plaid_api():
    state = {"sync_calls": 0, "paths": []}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        state["paths"].append(request.url.path)
        assert body["client_id"] == "cid" and body["secret"] == "sec"
        if request.url.path == "/sandbox/public_token/create":
            assert body["initial_products"] == ["transactions"]
            return httpx.Response(200, json={"public_token": "public-sandbox-1"})
        if request.url.path == "/item/public_token/exchange":
            return httpx.Response(200, json={"access_token": "access-sandbox-1", "item_id": "item-1"})
        if request.url.path == "/accounts/get":
            return httpx.Response(
                200,
                json={
                    "item": {"item_id": "item-1"},
                    "accounts": [
                        {
                            "account_id": "acc1",
                            "name": "Plaid Checking",
                            "type": "depository",
                            "subtype": "checking",
                            "mask": "0000",
                            "balances": {"current": 110.0},
                        }
                    ],
                },
            )
        if request.url.path == "/transactions/sync":
            state["sync_calls"] += 1
            if state["sync_calls"] == 1:
                return httpx.Response(
                    400,
                    json={
                        "error_type": "ITEM_ERROR",
                        "error_code": "PRODUCT_NOT_READY",
                        "error_message": "not ready",
                    },
                )
            cursor = body.get("cursor")
            txn = {
                "transaction_id": f"tx-{cursor or 0}",
                "account_id": "acc1",
                "date": "2026-03-01",
                "amount": 12.5,
                "name": "Uber 063015 SF**POOL**",
                "merchant_name": "Uber",
                "personal_finance_category": {
                    "primary": "TRANSPORTATION",
                    "detailed": "TRANSPORTATION_TAXIS_AND_RIDE_SHARES",
                },
                "pending": False,
            }
            if cursor is None:
                return httpx.Response(
                    200,
                    json={
                        "added": [txn],
                        "modified": [],
                        "removed": [],
                        "next_cursor": "c1",
                        "has_more": True,
                        "transactions_update_status": "HISTORICAL_UPDATE_COMPLETE",
                    },
                )
            return httpx.Response(
                200,
                json={"added": [txn], "modified": [], "removed": [], "next_cursor": "c2", "has_more": False},
            )
        return httpx.Response(404, json={"error_message": "unknown"})

    return handler, state


def test_plaid_sandbox_bootstrap_and_sync(engine, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    handler, state = _plaid_api()
    http = httpx.Client(base_url="https://sandbox.plaid.com", transport=httpx.MockTransport(handler))
    src = PlaidSandboxSource("cid", "sec", http=http)
    result = sync_transactions(engine, src)
    assert result.added == 2 and result.pages == 2 and result.item_id == "item-1"
    assert state["paths"][:3] == [
        "/sandbox/public_token/create",
        "/item/public_token/exchange",
        "/accounts/get",
    ]
    assert state["sync_calls"] == 3  # one PRODUCT_NOT_READY retry, then two pages


def test_plaid_errors_surface():
    def handler(request):
        return httpx.Response(
            400,
            json={
                "error_type": "INVALID_INPUT",
                "error_code": "INVALID_API_KEYS",
                "error_message": "bad keys",
            },
        )

    http = httpx.Client(base_url="https://sandbox.plaid.com", transport=httpx.MockTransport(handler))
    with pytest.raises(PlaidError, match="INVALID_API_KEYS"):
        PlaidSandboxSource("cid", "sec", http=http).get_accounts()

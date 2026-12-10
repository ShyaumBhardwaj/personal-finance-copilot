"""Transaction data sources: Plaid Sandbox (real API) and an offline fixture source.

Both implement the same cursor-based contract as Plaid's ``/transactions/sync`` endpoint
(added / modified / removed + next_cursor + has_more), so the sync engine is source-agnostic.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

import httpx

from .fixtures import generate_fixture_data

log = logging.getLogger(__name__)

PLAID_HOSTS = {
    "sandbox": "https://sandbox.plaid.com",
    "production": "https://production.plaid.com",
}


@dataclass
class SyncPage:
    added: list[dict[str, Any]] = field(default_factory=list)
    modified: list[dict[str, Any]] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    next_cursor: str | None = None
    has_more: bool = False


class DataSource(Protocol):
    name: str
    item_id: str

    def get_accounts(self) -> list[dict[str, Any]]: ...

    def sync_page(self, cursor: str | None) -> SyncPage: ...


class FixtureSource:
    """Serves the synthetic dataset in pages, mimicking ``/transactions/sync`` semantics."""

    name = "fixtures"

    def __init__(self, end: date | None = None, days: int = 180, seed: int = 7, page_size: int = 250):
        data = generate_fixture_data(end=end, days=days, seed=seed)
        self.item_id: str = data["item_id"]
        self._accounts = data["accounts"]
        self._transactions = data["transactions"]
        self._page_size = page_size

    def get_accounts(self) -> list[dict[str, Any]]:
        return self._accounts

    def sync_page(self, cursor: str | None) -> SyncPage:
        offset = int(cursor) if cursor else 0
        chunk = self._transactions[offset : offset + self._page_size]
        next_offset = offset + len(chunk)
        return SyncPage(
            added=chunk,
            next_cursor=str(next_offset),
            has_more=next_offset < len(self._transactions),
        )


class PlaidError(RuntimeError):
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.code = payload.get("error_code")
        super().__init__(f"{payload.get('error_type')}/{self.code}: {payload.get('error_message')}")


class PlaidSandboxSource:
    """Talks to the Plaid REST API directly with httpx.

    In Sandbox it bootstraps itself: it creates a public token for a test institution, exchanges it
    for an access token, then pages through ``/transactions/sync``.
    """

    name = "plaid"

    def __init__(
        self,
        client_id: str,
        secret: str,
        env: str = "sandbox",
        institution_id: str = "ins_109508",
        access_token: str | None = None,
        http: httpx.Client | None = None,
    ):
        if env not in PLAID_HOSTS:
            raise ValueError(f"Unknown Plaid env {env!r}")
        self._client_id = client_id
        self._secret = secret
        self._env = env
        self._institution_id = institution_id
        self._http = http or httpx.Client(base_url=PLAID_HOSTS[env], timeout=30)
        self._access_token = access_token
        self.item_id = ""

    # -- low-level -------------------------------------------------------------------------
    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        payload = {"client_id": self._client_id, "secret": self._secret, **body}
        resp = self._http.post(path, json=payload)
        data = resp.json()
        if resp.status_code >= 400:
            raise PlaidError(data)
        return data

    def _ensure_access_token(self) -> str:
        if self._access_token:
            return self._access_token
        if self._env != "sandbox":
            raise RuntimeError("An access token is required outside Sandbox (obtain one via Plaid Link).")
        public = self._post(
            "/sandbox/public_token/create",
            {
                "institution_id": self._institution_id,
                "initial_products": ["transactions"],
                "options": {"transactions": {"days_requested": 180}},
            },
        )["public_token"]
        exchanged = self._post("/item/public_token/exchange", {"public_token": public})
        self._access_token = exchanged["access_token"]
        self.item_id = exchanged["item_id"]
        log.info("Created Plaid Sandbox item %s", self.item_id)
        return self._access_token

    # -- DataSource --------------------------------------------------------------------------
    def get_accounts(self) -> list[dict[str, Any]]:
        data = self._post("/accounts/get", {"access_token": self._ensure_access_token()})
        self.item_id = data.get("item", {}).get("item_id", self.item_id)
        return data["accounts"]

    def sync_page(self, cursor: str | None, max_wait_s: float = 60.0) -> SyncPage:
        body: dict[str, Any] = {"access_token": self._ensure_access_token(), "count": 500}
        if cursor:
            body["cursor"] = cursor
        deadline = time.monotonic() + max_wait_s
        while True:
            try:
                data = self._post("/transactions/sync", body)
            except PlaidError as exc:
                # A brand-new Sandbox item needs a few seconds before transactions are ready.
                if exc.code == "PRODUCT_NOT_READY" and time.monotonic() < deadline:
                    time.sleep(2)
                    continue
                raise
            status = data.get("transactions_update_status")
            if not cursor and status == "NOT_READY" and time.monotonic() < deadline:
                time.sleep(2)
                continue
            return SyncPage(
                added=data.get("added", []),
                modified=data.get("modified", []),
                removed=[r["transaction_id"] for r in data.get("removed", [])],
                next_cursor=data.get("next_cursor"),
                has_more=bool(data.get("has_more")),
            )

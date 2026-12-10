"""Deterministic, Plaid-shaped synthetic data so the whole system runs with no API keys.

The generator produces ~6 months of realistic activity for one checking and one credit account:
paychecks, rent, utilities with variable amounts, subscriptions (including a price increase and a
cancelled one), everyday spend with noisy bank descriptors, and a handful of planted anomalies
(a large one-off purchase, a duplicate charge, a dining spike). Every transaction carries a
hidden ``_label`` with its true category, which the categorization eval uses as ground truth.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

CHECKING = "acc_checking_0001"
CREDIT = "acc_credit_0002"
ITEM_ID = "item_fixture_0001"


@dataclass(frozen=True)
class _Merchant:
    raw: str
    merchant_name: str | None
    pfc: str | None  # Plaid personal_finance_category.primary (None = provider gave no hint)
    label: str
    low: float
    high: float
    account: str = CREDIT


# Everyday merchants. Roughly half have no merchant_name / category hint, so rules and the LLM
# have real work to do.
_EVERYDAY: list[tuple[_Merchant, float]] = [
    (
        _Merchant(
            "WHOLEFDS MKT 10234 SAN FRANCISCO CA", "Whole Foods", "FOOD_AND_DRINK", "Groceries", 38, 140
        ),
        0.9,
    ),
    (_Merchant("TRADER JOE S #552 SAN FRANCISCO CA", "Trader Joe's", None, "Groceries", 25, 95), 0.7),
    (_Merchant("SAFEWAY #1789 OAKLAND CA", None, None, "Groceries", 18, 80), 0.4),
    (_Merchant("SQ *BLUE BOTTLE COFFEE #0423 OAKLAND CA", None, None, "Coffee", 4.5, 9.5), 2.2),
    (
        _Merchant("STARBUCKS STORE 08812 SAN FRANCISCO CA", "Starbucks", "FOOD_AND_DRINK", "Coffee", 4, 8.5),
        1.4,
    ),
    (_Merchant("TST* JOE'S PIZZA NY", None, None, "Dining", 14, 32), 0.5),
    (_Merchant("CHIPOTLE 2210 SAN FRANCISCO CA", "Chipotle", "FOOD_AND_DRINK", "Dining", 11, 19), 0.8),
    (_Merchant("DD *DOORDASH SWEETGREEN", None, None, "Dining", 18, 42), 0.6),
    (_Merchant("TST* NOPA RESTAURANT SAN FRANCISCO CA", None, None, "Dining", 45, 110), 0.25),
    (_Merchant("UBER   TRIP HELP.UBER.COM", "Uber", "TRANSPORTATION", "Transportation", 9, 34), 1.0),
    (_Merchant("LYFT   RIDE SUN 8PM", None, None, "Transportation", 8, 28), 0.4),
    (_Merchant("SHELL OIL 57444192 DALY CITY CA", None, None, "Transportation", 35, 62), 0.35),
    (_Merchant("CLIPPER TRANSIT FARE", None, None, "Transportation", 20, 20), 0.25),
    (_Merchant("AMZN Mktp US*2K4RT1", None, None, "Shopping", 12, 85), 0.7),
    (_Merchant("TARGET 00027845 COLMA CA", "Target", "GENERAL_MERCHANDISE", "Shopping", 15, 120), 0.35),
    (_Merchant("WALGREENS #3021 SAN FRANCISCO CA", None, None, "Health", 8, 40), 0.3),
    (_Merchant("PAYPAL *STEAMGAMES 4259522985", None, None, "Entertainment", 9, 45), 0.15),
    (_Merchant("AMC THEATRES 2134 SAN FRANCISCO CA", None, None, "Entertainment", 16, 34), 0.15),
]

# (merchant, cadence_days, day_offset, base_amount, jitter, months_active (None = all))
_RECURRING: list[tuple[_Merchant, int, int, float, float, range | None]] = [
    (
        _Merchant("NETFLIX.COM 866-579-7172 CA", "Netflix", "ENTERTAINMENT", "Subscriptions", 0, 0),
        30,
        3,
        15.49,
        0,
        None,
    ),
    (
        _Merchant("SPOTIFY USA 877-778-1161", "Spotify", "ENTERTAINMENT", "Subscriptions", 0, 0),
        30,
        11,
        11.99,
        0,
        None,
    ),
    (_Merchant("APPLE.COM/BILL 866-712-7753 CA", None, None, "Subscriptions", 0, 0), 30, 17, 2.99, 0, None),
    (_Merchant("OPENAI *CHATGPT SUBSCR", None, None, "Subscriptions", 0, 0), 30, 21, 20.00, 0, None),
    (_Merchant("EQUINOX MEMBERSHIP 212-774-6363", None, None, "Health", 0, 0), 30, 1, 185.00, 0, None),
    (
        _Merchant("PG&E WEB ONLINE PAYMENT", None, "RENT_AND_UTILITIES", "Utilities", 0, 0, CHECKING),
        30,
        14,
        92.0,
        28.0,
        None,
    ),
    (
        _Merchant("COMCAST XFINITY 800-266-2278", None, None, "Utilities", 0, 0, CHECKING),
        30,
        9,
        79.99,
        0,
        None,
    ),
    (_Merchant("GEICO AUTO INSURANCE", None, None, "Insurance", 0, 0, CHECKING), 30, 6, 142.30, 0, None),
    (
        _Merchant("HULU 877-8244858 CA", "Hulu", "ENTERTAINMENT", "Subscriptions", 0, 0),
        30,
        25,
        17.99,
        0,
        range(0, 4),
    ),
]


def _txn_id(*parts: Any) -> str:
    return "txn_" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _txn(day: date, merchant: _Merchant, amount: float, seq: int, **extra: Any) -> dict[str, Any]:
    return {
        "transaction_id": _txn_id(merchant.raw, day.isoformat(), seq, amount),
        "account_id": merchant.account,
        "date": day.isoformat(),
        "authorized_date": (day - timedelta(days=1)).isoformat(),
        "amount": round(amount, 2),
        "iso_currency_code": "USD",
        "name": merchant.raw,
        "merchant_name": merchant.merchant_name,
        "personal_finance_category": {"primary": merchant.pfc, "detailed": None} if merchant.pfc else None,
        "payment_channel": "online" if "*" in merchant.raw or ".COM" in merchant.raw.upper() else "in store",
        "pending": False,
        "_label": merchant.label,
        **extra,
    }


def generate_fixture_data(end: date | None = None, days: int = 180, seed: int = 7) -> dict[str, Any]:
    """Return ``{"item_id", "accounts", "transactions"}`` shaped like Plaid's API responses."""
    end = end or date.today()
    start = end - timedelta(days=days - 1)
    rng = random.Random(seed)
    txns: list[dict[str, Any]] = []
    seq = 0

    def add(day: date, merchant: _Merchant, amount: float, **extra: Any) -> None:
        nonlocal seq
        seq += 1
        txns.append(_txn(day, merchant, amount, seq, **extra))

    payroll = _Merchant("ACME CORP PAYROLL PPD ID 9873", None, "INCOME", "Income", 0, 0, CHECKING)
    rent = _Merchant("ZELLE TO PARKVIEW APTS LLC", None, None, "Housing", 0, 0, CHECKING)
    card_payment = _Merchant("CHASE CREDIT CRD AUTOPAY", None, "TRANSFER_OUT", "Transfers", 0, 0, CHECKING)
    atm_fee = _Merchant("NON-CHASE ATM FEE", None, None, "Fees", 0, 0, CHECKING)
    savings = _Merchant("TRANSFER TO SAVINGS 4471", None, "TRANSFER_OUT", "Transfers", 0, 0, CHECKING)

    day = start
    month_index = 0
    last_month = start.month
    while day <= end:
        if day.month != last_month:
            month_index += 1
            last_month = day.month
        # Biweekly paycheck on Fridays (negative = inflow, Plaid convention)
        if day.weekday() == 4 and ((day - start).days // 7) % 2 == 0:
            add(day, payroll, -3125.00)
        if day.day == 1:
            add(day, rent, 2450.00)
        if day.day == 2:
            add(day, savings, 500.00)
        if day.day == 20:
            add(day, card_payment, round(rng.uniform(1400, 2100), 2))
        # Everyday spend: Poisson-ish draws per merchant per day
        for merchant, weekly_rate in _EVERYDAY:
            if rng.random() < weekly_rate / 7:
                add(day, merchant, rng.uniform(merchant.low, merchant.high))
        # Recurring charges
        for merchant, cadence, offset, base, jitter, active in _RECURRING:
            if (day - start).days % cadence == offset and (active is None or month_index in active):
                amount = base + (rng.uniform(-jitter, jitter) if jitter else 0)
                # Spotify raises its price for the last two billing cycles.
                if merchant.merchant_name == "Spotify" and (end - day).days < 60:
                    amount = 12.99
                add(day, merchant, amount)
        if rng.random() < 0.02:
            add(day, atm_fee, 3.00)
        day += timedelta(days=1)

    # Planted anomalies, all inside the last ~3 weeks so "recent" queries surface them.
    best_buy = _Merchant("BEST BUY 00011189 SAN FRANCISCO CA", None, None, "Shopping", 0, 0)
    add(end - timedelta(days=9), best_buy, 1249.99, _anomaly="large_purchase")
    dup = _Merchant("TST* NOPA RESTAURANT SAN FRANCISCO CA", None, None, "Dining", 0, 0)
    add(end - timedelta(days=5), dup, 386.40, _anomaly="dining_spike")
    add(end - timedelta(days=5), dup, 386.40, _anomaly="duplicate")
    travel = _Merchant("UNITED AIRLINES 0162345678901", None, None, "Travel", 0, 0)
    add(end - timedelta(days=14), travel, 612.80, _anomaly="new_merchant")

    txns.sort(key=lambda t: (t["date"], t["transaction_id"]))
    accounts = [
        {
            "account_id": CHECKING,
            "name": "Everyday Checking",
            "official_name": "Platypus Everyday Checking",
            "type": "depository",
            "subtype": "checking",
            "mask": "0001",
            "balances": {"current": 6843.12, "available": 6843.12, "iso_currency_code": "USD"},
        },
        {
            "account_id": CREDIT,
            "name": "Rewards Credit Card",
            "official_name": "Platypus Rewards Visa",
            "type": "credit",
            "subtype": "credit card",
            "mask": "0002",
            "balances": {"current": 1288.41, "available": 8711.59, "iso_currency_code": "USD"},
        },
    ]
    return {"item_id": ITEM_ID, "accounts": accounts, "transactions": txns}

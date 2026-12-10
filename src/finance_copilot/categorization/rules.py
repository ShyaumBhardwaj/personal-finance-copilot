"""Deterministic categorization rules: cheap, explainable, and evaluated before any LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass

CATEGORIES: list[str] = [
    "Income",
    "Housing",
    "Utilities",
    "Groceries",
    "Dining",
    "Coffee",
    "Transportation",
    "Travel",
    "Shopping",
    "Entertainment",
    "Subscriptions",
    "Health",
    "Insurance",
    "Transfers",
    "Fees",
    "Other",
]

# Categories that are not "spending" (excluded from spend totals and anomaly detection).
NON_SPEND_CATEGORIES = {"Income", "Transfers"}


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    category: str
    confidence: float = 0.95
    direction: str = "any"  # "outflow" | "inflow" | "any"

    def matches(self, text: str, amount: float) -> bool:
        if self.direction == "outflow" and amount <= 0:
            return False
        if self.direction == "inflow" and amount >= 0:
            return False
        return bool(self.pattern.search(text))


def _r(name: str, pattern: str, category: str, confidence: float = 0.95, direction: str = "any") -> Rule:
    return Rule(name, re.compile(pattern, re.IGNORECASE), category, confidence, direction)


# Ordered: first match wins. Keep these high-precision; the LLM handles the long tail.
DEFAULT_RULES: list[Rule] = [
    _r("payroll", r"\b(payroll|direct dep|salary)\b", "Income", 0.99, "inflow"),
    _r("card_autopay", r"\b(crd autopay|credit card payment|card payment|autopay)\b", "Transfers", 0.97),
    _r("internal_transfer", r"\btransfer (to|from) (savings|checking)\b", "Transfers", 0.97),
    _r("atm_fee", r"\b(atm fee|overdraft|service fee|late fee|foreign transaction fee)\b", "Fees", 0.97),
    _r(
        "streaming",
        r"\b(netflix|spotify|hulu|disney\+?|hbo ?max|youtube premium|apple services|chatgpt)\b",
        "Subscriptions",
        0.95,
    ),
    _r("coffee", r"\b(starbucks|blue bottle|peet'?s|philz|dutch bros)\b", "Coffee", 0.95),
    _r("grocery", r"\b(whole foods|trader joe'?s|safeway|kroger|costco|aldi|sprouts)\b", "Groceries", 0.93),
    _r("rideshare", r"\b(uber|lyft)\b(?! eats)", "Transportation", 0.9),
    _r("fuel", r"\b(shell|chevron|exxon|76 gas|arco)\b", "Transportation", 0.9),
    _r("transit", r"\b(clipper|bart|mta|transit fare)\b", "Transportation", 0.95),
    _r("food_delivery", r"\b(doordash|uber eats|grubhub|postmates)\b", "Dining", 0.9),
    _r("airline", r"\b(airlines?|delta air|southwest|jetblue|alaska air)\b", "Travel", 0.93),
    _r("utilities", r"\b(pg&e|comcast|xfinity|at&t|verizon wireless|water dept)\b", "Utilities", 0.93),
    _r("insurance", r"\b(geico|state farm|allstate|progressive ins|insurance)\b", "Insurance", 0.93),
    _r("pharmacy", r"\b(walgreens|cvs|rite aid)\b", "Health", 0.85),
    _r("gym", r"\b(equinox|24 hour fitness|planet fitness|gym|crossfit)\b", "Health", 0.9),
]

# Plaid personal_finance_category.primary -> our taxonomy. Used as a weaker signal than our rules.
PLAID_CATEGORY_MAP: dict[str, tuple[str, float]] = {
    "INCOME": ("Income", 0.9),
    "TRANSFER_IN": ("Transfers", 0.85),
    "TRANSFER_OUT": ("Transfers", 0.85),
    "LOAN_PAYMENTS": ("Transfers", 0.8),
    "BANK_FEES": ("Fees", 0.9),
    "ENTERTAINMENT": ("Entertainment", 0.7),
    "FOOD_AND_DRINK": ("Dining", 0.6),  # too coarse (groceries, coffee also land here) -> low confidence
    "GENERAL_MERCHANDISE": ("Shopping", 0.8),
    "HOME_IMPROVEMENT": ("Shopping", 0.75),
    "MEDICAL": ("Health", 0.85),
    "PERSONAL_CARE": ("Health", 0.7),
    "GENERAL_SERVICES": ("Other", 0.5),
    "GOVERNMENT_AND_NON_PROFIT": ("Other", 0.6),
    "TRANSPORTATION": ("Transportation", 0.85),
    "TRAVEL": ("Travel", 0.85),
    "RENT_AND_UTILITIES": ("Utilities", 0.75),
}


@dataclass(frozen=True)
class RuleMatch:
    category: str
    confidence: float
    source: str  # "rule" | "plaid"
    rule: str


def apply_rules(
    merchant: str, raw_name: str, amount: float, plaid_category: str | None, rules: list[Rule] | None = None
) -> RuleMatch | None:
    text = f"{merchant} {raw_name}"
    for rule in rules or DEFAULT_RULES:
        if rule.matches(text, amount):
            return RuleMatch(rule.category, rule.confidence, "rule", rule.name)
    if plaid_category and plaid_category in PLAID_CATEGORY_MAP:
        category, confidence = PLAID_CATEGORY_MAP[plaid_category]
        return RuleMatch(category, confidence, "plaid", f"plaid:{plaid_category}")
    return None

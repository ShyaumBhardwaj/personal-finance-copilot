"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional: load a local .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    return float(value) if value is not None else default


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///data/copilot.db"

    # Data source: "auto" uses Plaid Sandbox when credentials exist, otherwise fixtures.
    data_source: str = "auto"
    plaid_client_id: str | None = None
    plaid_secret: str | None = None
    plaid_env: str = "sandbox"
    plaid_institution_id: str = "ins_109508"  # "First Platypus Bank" in Plaid Sandbox

    # LLM providers, in fallback order. Providers without credentials are skipped.
    llm_providers: tuple[str, ...] = ("anthropic", "openai", "mock")
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    chat_models: dict[str, str] = field(default_factory=dict)
    categorize_models: dict[str, str] = field(default_factory=dict)

    # Gateway behaviour
    cache_ttl_seconds: int = 7 * 24 * 3600
    max_attempts: int = 3
    backoff_base_seconds: float = 0.5
    daily_budget_usd: float | None = None

    # Categorization
    llm_confidence_threshold: float = 0.75
    llm_batch_size: int = 25

    @property
    def plaid_enabled(self) -> bool:
        return bool(self.plaid_client_id and self.plaid_secret)

    @classmethod
    def from_env(cls) -> Settings:
        providers = tuple(
            p.strip().lower()
            for p in (_env("LLM_PROVIDERS", "anthropic,openai,mock") or "").split(",")
            if p.strip()
        )
        budget = _env("LLM_DAILY_BUDGET_USD")
        return cls(
            database_url=_env("DATABASE_URL", "sqlite:///data/copilot.db"),
            data_source=_env("DATA_SOURCE", "auto"),
            plaid_client_id=_env("PLAID_CLIENT_ID"),
            plaid_secret=_env("PLAID_SECRET"),
            plaid_env=_env("PLAID_ENV", "sandbox"),
            plaid_institution_id=_env("PLAID_INSTITUTION_ID", "ins_109508"),
            llm_providers=providers,
            anthropic_api_key=_env("ANTHROPIC_API_KEY"),
            openai_api_key=_env("OPENAI_API_KEY"),
            chat_models={
                "anthropic": _env("ANTHROPIC_CHAT_MODEL", "claude-opus-5-5"),
                "openai": _env("OPENAI_CHAT_MODEL", "gpt-4o"),
                "mock": "mock-copilot-1",
            },
            categorize_models={
                "anthropic": _env("ANTHROPIC_CATEGORIZE_MODEL", "claude-haiku-5-5"),
                "openai": _env("OPENAI_CATEGORIZE_MODEL", "gpt-4o-mini"),
                "mock": "mock-categorizer-1",
            },
            cache_ttl_seconds=int(_env_float("LLM_CACHE_TTL_SECONDS", 7 * 24 * 3600)),
            max_attempts=int(_env_float("LLM_MAX_ATTEMPTS", 3)),
            backoff_base_seconds=_env_float("LLM_BACKOFF_BASE_SECONDS", 0.5),
            daily_budget_usd=float(budget) if budget else None,
            llm_confidence_threshold=_env_float("LLM_CONFIDENCE_THRESHOLD", 0.75),
            llm_batch_size=int(_env_float("LLM_BATCH_SIZE", 25)),
        )

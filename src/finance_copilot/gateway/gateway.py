"""LLM gateway: one entry point for every model call in the app.

Responsibilities
* Routing: each request ``purpose`` maps to an ordered chain of (provider, model) pairs.
* Caching: deterministic requests are cached by a hash of their normalized content (SQL-backed with
  an in-process LRU in front), so re-running categorization costs nothing.
* Retries: transient errors (429, 5xx, timeouts) retry with exponential backoff and full jitter,
  honouring ``retry-after`` when the provider sends it.
* Fallback: non-retryable errors, exhausted retries, or an open circuit move to the next provider.
* Circuit breaking: a provider that keeps failing is skipped for a cooldown period.
* Cost tracking: every attempt is written to the ``llm_calls`` ledger with tokens, cost and latency,
  and an optional daily budget is enforced before calls go out.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Integer, cast, func, insert, select
from sqlalchemy.engine import Engine

from ..db import llm_cache, llm_calls, upsert, utcnow
from .pricing import cost_usd
from .providers.base import Provider
from .types import AllProvidersFailed, BudgetExceeded, LLMRequest, LLMResponse, ProviderError

log = logging.getLogger(__name__)


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    clock: Callable[[], float] = time.monotonic
    _failures: dict[str, int] = field(default_factory=dict)
    _opened_at: dict[str, float] = field(default_factory=dict)

    def allow(self, key: str) -> bool:
        opened = self._opened_at.get(key)
        if opened is None:
            return True
        if self.clock() - opened >= self.cooldown_seconds:
            # Half-open: let one request through; a failure re-opens immediately.
            del self._opened_at[key]
            self._failures[key] = self.failure_threshold - 1
            return True
        return False

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._opened_at.pop(key, None)

    def record_failure(self, key: str) -> None:
        self._failures[key] = self._failures.get(key, 0) + 1
        if self._failures[key] >= self.failure_threshold:
            self._opened_at[key] = self.clock()
            log.warning("Circuit opened for %s", key)

    def is_open(self, key: str) -> bool:
        return key in self._opened_at


class ResponseCache:
    def __init__(self, engine: Engine, ttl_seconds: int, lru_size: int = 512):
        self._engine = engine
        self._ttl = ttl_seconds
        self._lru: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lru_size = lru_size
        self._lock = threading.Lock()

    @staticmethod
    def key_for(request: LLMRequest, route: list[tuple[str, str]]) -> str:
        body = {
            "purpose": request.purpose,
            "route": route,
            "max_tokens": request.max_tokens,
            "messages": [{k: v for k, v in m.to_dict().items() if k != "native"} for m in request.messages],
            "tools": [
                {"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in request.tools
            ],
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                return LLMResponse.from_dict(self._lru[key])
        with self._engine.connect() as conn:
            row = conn.execute(
                select(llm_cache.c.response, llm_cache.c.expires_at).where(llm_cache.c.key == key)
            ).first()
        if row is None or row.expires_at < utcnow():
            return None
        self._remember(key, row.response)
        return LLMResponse.from_dict(row.response)

    def put(self, key: str, response: LLMResponse) -> None:
        data = response.to_dict()
        self._remember(key, data)
        now = utcnow()
        with self._engine.begin() as conn:
            upsert(
                conn,
                llm_cache,
                [
                    {
                        "key": key,
                        "response": data,
                        "created_at": now,
                        "expires_at": now + timedelta(seconds=self._ttl),
                    }
                ],
                ["key"],
            )

    def _remember(self, key: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._lru[key] = data
            self._lru.move_to_end(key)
            while len(self._lru) > self._lru_size:
                self._lru.popitem(last=False)


class LLMGateway:
    def __init__(
        self,
        engine: Engine,
        routes: dict[str, list[Provider]],
        *,
        cache_ttl_seconds: int = 7 * 24 * 3600,
        max_attempts: int = 3,
        backoff_base_seconds: float = 0.5,
        backoff_max_seconds: float = 8.0,
        daily_budget_usd: float | None = None,
        breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ):
        if not routes:
            raise ValueError("At least one route is required")
        self.engine = engine
        self.routes = routes
        self.cache = ResponseCache(engine, cache_ttl_seconds)
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base_seconds
        self.backoff_max = backoff_max_seconds
        self.daily_budget_usd = daily_budget_usd
        self.breaker = breaker or CircuitBreaker()
        self._sleep = sleep
        self._rng = rng or random.Random()

    # -- public API ----------------------------------------------------------------------------
    def complete(self, request: LLMRequest) -> LLMResponse:
        chain = self.routes.get(request.purpose) or self.routes.get("chat")
        if not chain:
            raise ValueError(f"No route for purpose {request.purpose!r}")
        route_sig = [(p.name, p.model) for p in chain]

        cache_key = ResponseCache.key_for(request, route_sig) if request.cacheable else None
        if cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                cached.cache_hit = True
                cached.cost_usd = 0.0
                self._record(request.purpose, cached.provider, cached.model, 1, True, cache_hit=True)
                return cached

        self._check_budget()
        errors: list[str] = []
        for provider in chain:
            key = f"{provider.name}:{provider.model}"
            if not self.breaker.allow(key):
                errors.append(f"{key}: circuit open")
                continue
            response = self._try_provider(provider, request, errors)
            if response is not None:
                if cache_key:
                    self.cache.put(cache_key, response)
                return response
        raise AllProvidersFailed(errors)

    def cost_report(self, since: datetime | None = None) -> dict[str, Any]:
        cond = llm_calls.c.created_at >= since if since else llm_calls.c.id.isnot(None)
        q = (
            select(
                llm_calls.c.provider,
                llm_calls.c.model,
                llm_calls.c.purpose,
                func.count().label("calls"),
                func.sum(cast(llm_calls.c.success, Integer)).label("successes"),
                func.sum(cast(llm_calls.c.cache_hit, Integer)).label("cache_hits"),
                func.coalesce(func.sum(llm_calls.c.input_tokens), 0).label("input_tokens"),
                func.coalesce(func.sum(llm_calls.c.output_tokens), 0).label("output_tokens"),
                func.coalesce(func.sum(llm_calls.c.cost_usd), 0.0).label("cost_usd"),
                func.coalesce(func.avg(llm_calls.c.latency_ms), 0.0).label("avg_latency_ms"),
            )
            .where(cond)
            .group_by(llm_calls.c.provider, llm_calls.c.model, llm_calls.c.purpose)
            .order_by(func.sum(llm_calls.c.cost_usd).desc())
        )
        with self.engine.connect() as conn:
            rows = [dict(r._mapping) for r in conn.execute(q)]
        total_calls = sum(r["calls"] for r in rows)
        return {
            "rows": rows,
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
            "total_calls": total_calls,
            "cache_hit_rate": round(sum(r["cache_hits"] or 0 for r in rows) / total_calls, 4)
            if total_calls
            else 0.0,
        }

    def spend_today(self) -> float:
        start = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        with self.engine.connect() as conn:
            return float(
                conn.execute(
                    select(func.coalesce(func.sum(llm_calls.c.cost_usd), 0.0)).where(
                        llm_calls.c.created_at >= start
                    )
                ).scalar()
                or 0.0
            )

    # -- internals -----------------------------------------------------------------------------
    def _check_budget(self) -> None:
        if self.daily_budget_usd is not None and self.spend_today() >= self.daily_budget_usd:
            raise BudgetExceeded(f"Daily LLM budget of ${self.daily_budget_usd:.2f} reached")

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.backoff_max)
        ceiling = min(self.backoff_max, self.backoff_base * (2 ** (attempt - 1)))
        return self._rng.uniform(0, ceiling)  # full jitter

    def _try_provider(self, provider: Provider, request: LLMRequest, errors: list[str]) -> LLMResponse | None:
        key = f"{provider.name}:{provider.model}"
        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                response = provider.complete(request)
            except ProviderError as exc:
                latency = (time.perf_counter() - started) * 1000
                self._record(
                    request.purpose,
                    provider.name,
                    provider.model,
                    attempt,
                    False,
                    latency=latency,
                    error=str(exc),
                )
                self.breaker.record_failure(key)
                errors.append(f"{key} attempt {attempt}: {exc}")
                if not exc.retryable or attempt == self.max_attempts or self.breaker.is_open(key):
                    return None
                self._sleep(self._backoff(attempt, exc.retry_after))
                continue
            response.cost_usd = cost_usd(response.model, response.usage)
            if not response.latency_ms:
                response.latency_ms = (time.perf_counter() - started) * 1000
            self.breaker.record_success(key)
            self._record(
                request.purpose,
                provider.name,
                provider.model,
                attempt,
                True,
                response=response,
            )
            return response
        return None

    def _record(
        self,
        purpose: str,
        provider: str,
        model: str,
        attempt: int,
        success: bool,
        *,
        response: LLMResponse | None = None,
        cache_hit: bool = False,
        latency: float = 0.0,
        error: str | None = None,
    ) -> None:
        row = {
            "created_at": utcnow(),
            "purpose": purpose,
            "provider": provider,
            "model": model,
            "attempt": attempt,
            "success": success,
            "cache_hit": cache_hit,
            "input_tokens": response.usage.input_tokens if response and not cache_hit else 0,
            "output_tokens": response.usage.output_tokens if response and not cache_hit else 0,
            "cached_input_tokens": response.usage.cached_input_tokens if response and not cache_hit else 0,
            "cost_usd": response.cost_usd if response and not cache_hit else 0.0,
            "latency_ms": response.latency_ms if response else latency,
            "error": (error or "")[:2000] or None,
        }
        with self.engine.begin() as conn:
            conn.execute(insert(llm_calls), [row])

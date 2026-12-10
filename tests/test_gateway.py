import pytest

from finance_copilot.gateway import (
    AllProvidersFailed,
    BudgetExceeded,
    CircuitBreaker,
    LLMGateway,
    LLMRequest,
    LLMResponse,
    Message,
    ProviderError,
    Usage,
)
from finance_copilot.gateway.pricing import cost_usd


class FakeProvider:
    def __init__(self, name, model="m", script=None, usage=Usage(1000, 500)):
        self.name = name
        self.model = model
        self.script = list(script or [])  # items: "ok" | ProviderError
        self.calls = 0
        self.usage = usage

    def complete(self, request):
        self.calls += 1
        step = self.script.pop(0) if self.script else "ok"
        if isinstance(step, Exception):
            raise step
        return LLMResponse(
            text=f"from {self.name}", tool_calls=[], usage=self.usage, provider=self.name, model=self.model
        )


def _req(cacheable=False, text="hi"):
    return LLMRequest(messages=[Message(role="user", content=text)], cacheable=cacheable)


def _gw(engine, chain, **kw):
    sleeps = []
    gw = LLMGateway(engine, {"chat": chain}, sleep=sleeps.append, **kw)
    return gw, sleeps


def test_retries_transient_errors_with_backoff(engine):
    p = FakeProvider(
        "a", script=[ProviderError("429", retryable=True), ProviderError("503", retryable=True), "ok"]
    )
    gw, sleeps = _gw(engine, [p], max_attempts=3)
    resp = gw.complete(_req())
    assert resp.provider == "a" and p.calls == 3
    assert len(sleeps) == 2 and all(0 <= s <= 8 for s in sleeps)


def test_honours_retry_after(engine):
    p = FakeProvider("a", script=[ProviderError("429", retryable=True, retry_after=2.5), "ok"])
    gw, sleeps = _gw(engine, [p])
    gw.complete(_req())
    assert sleeps == [2.5]


def test_falls_back_on_non_retryable_error(engine):
    a = FakeProvider("a", script=[ProviderError("401 bad key", retryable=False)])
    b = FakeProvider("b")
    gw, sleeps = _gw(engine, [a, b])
    resp = gw.complete(_req())
    assert resp.provider == "b" and a.calls == 1 and sleeps == []


def test_falls_back_after_exhausting_retries(engine):
    a = FakeProvider("a", script=[ProviderError("500", retryable=True)] * 5)
    b = FakeProvider("b")
    gw, _ = _gw(engine, [a, b], max_attempts=2, breaker=CircuitBreaker(failure_threshold=10))
    assert gw.complete(_req()).provider == "b"
    assert a.calls == 2


def test_all_providers_failed(engine):
    a = FakeProvider("a", script=[ProviderError("x", retryable=False)])
    b = FakeProvider("b", script=[ProviderError("y", retryable=False)])
    gw, _ = _gw(engine, [a, b])
    with pytest.raises(AllProvidersFailed) as exc:
        gw.complete(_req())
    assert len(exc.value.errors) == 2


def test_circuit_breaker_skips_failing_provider_then_half_opens(engine):
    now = [0.0]
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30, clock=lambda: now[0])
    a = FakeProvider("a", script=[ProviderError("down", retryable=False)] * 3)
    b = FakeProvider("b")
    gw, _ = _gw(engine, [a, b], breaker=breaker)
    gw.complete(_req(text="1"))
    gw.complete(_req(text="2"))  # second failure opens the circuit
    assert a.calls == 2
    gw.complete(_req(text="3"))
    assert a.calls == 2  # skipped while open
    now[0] = 31
    a.script = []  # provider recovered
    assert gw.complete(_req(text="4")).provider == "a"


def test_cache_hits_are_free_and_recorded(engine):
    a = FakeProvider("a", model="claude-haiku-5-5")
    gw, _ = _gw(engine, [a])
    r1 = gw.complete(_req(cacheable=True))
    r2 = gw.complete(_req(cacheable=True))
    assert a.calls == 1 and not r1.cache_hit and r2.cache_hit and r2.cost_usd == 0
    # Not cacheable -> always calls the provider
    gw.complete(_req(cacheable=False))
    assert a.calls == 2
    report = gw.cost_report()
    assert report["total_calls"] == 3
    assert report["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_cache_survives_restart(engine):
    a = FakeProvider("a")
    _gw(engine, [a])[0].complete(_req(cacheable=True))
    gw2, _ = _gw(engine, [a])
    assert gw2.complete(_req(cacheable=True)).cache_hit and a.calls == 1


def test_cost_tracking(engine):
    a = FakeProvider("a", model="claude-opus-5-5", usage=Usage(input_tokens=10_000, output_tokens=2_000))
    gw, _ = _gw(engine, [a])
    resp = gw.complete(_req())
    assert resp.cost_usd == pytest.approx(10_000 * 4 / 1e6 + 2_000 * 20 / 1e6)
    assert gw.cost_report()["total_cost_usd"] == pytest.approx(resp.cost_usd)


def test_cached_input_tokens_are_discounted():
    full = cost_usd("claude-opus-5-5", Usage(input_tokens=1_000_000, output_tokens=0))
    cached = cost_usd(
        "claude-opus-5-5", Usage(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=1_000_000)
    )
    assert full == pytest.approx(4.0) and cached == pytest.approx(0.2)
    assert cost_usd("unknown-model", Usage(100, 100)) == 0.0


def test_daily_budget_is_enforced(engine):
    a = FakeProvider("a", model="claude-opus-5-5", usage=Usage(1_000_000, 0))
    gw, _ = _gw(engine, [a], daily_budget_usd=5.0)
    gw.complete(_req(text="1"))  # $4
    gw.complete(_req(text="2"))  # $8 total (budget checked before the call)
    with pytest.raises(BudgetExceeded):
        gw.complete(_req(text="3"))

"""
Circuit Breaker State Machine Tests for LLMGateway.
Tests CLOSED -> OPEN -> HALF_OPEN -> CLOSED lifecycle and fail-fast timing.
"""
import asyncio
import httpx

from app.core.llm_client import CircuitBreaker, CircuitState, LLMGateway


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


def test_circuit_breaker_lifecycle_transitions():
    clock = FakeClock()
    cb = CircuitBreaker(fail_threshold=3, cooldown_sec=30.0, clock_fn=clock)

    assert cb.snapshot()["state"] == CircuitState.CLOSED.value

    # 3 consecutive failures trip breaker OPEN
    for _ in range(3):
        allowed, state = cb.allow_request()
        assert allowed is True
        assert state == CircuitState.CLOSED
        cb.record_failure("ConnectionError")

    assert cb.snapshot()["state"] == CircuitState.OPEN.value

    # Requests inside cooldown fail fast without permission
    allowed, state = cb.allow_request()
    assert allowed is False
    assert state == CircuitState.OPEN

    # Advancing past cooldown transitions to HALF_OPEN for exactly 1 probe
    clock.advance(31.0)
    allowed_probe, state_probe = cb.allow_request()
    assert allowed_probe is True
    assert state_probe == CircuitState.HALF_OPEN

    # Concurrent second request during probe is rejected while probe in flight
    allowed_second, _ = cb.allow_request()
    assert allowed_second is False

    # Probe success restores CLOSED state
    cb.record_success()
    assert cb.snapshot()["state"] == CircuitState.CLOSED.value
    assert cb.snapshot()["failure_count"] == 0


def test_llm_gateway_fails_fast_when_circuit_open(monkeypatch):
    clock = FakeClock()
    cb = CircuitBreaker(fail_threshold=2, cooldown_sec=60.0, clock_fn=clock)
    gateway = LLMGateway(provider="ollama", ollama_base_url="http://127.0.0.1:19999", breaker=cb)

    async def boom(*args, **kwargs):
        raise httpx.ConnectError("mock connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", boom)

    async def run():
        r1 = await gateway.generate(model="m", system_prompt="s", user_prompt="u", timeout_sec=0.2)
        r2 = await gateway.generate(model="m", system_prompt="s", user_prompt="u", timeout_sec=0.2)
        assert not r1.ok and not r2.ok
        assert cb.snapshot()["state"] == CircuitState.OPEN.value

        # 3rd call must short-circuit immediately (< 5 ms) without touching httpx
        r3 = await gateway.generate(model="m", system_prompt="s", user_prompt="u", timeout_sec=5.0)
        assert not r3.ok
        assert r3.fallback_reason == "circuit_open"
        assert r3.latency_ms < 10.0

    asyncio.run(run())


def test_auto_and_none_hybrid_provider_modes():
    gw_auto_with_key = LLMGateway(provider="auto", api_key="test-key-123")
    assert gw_auto_with_key.provider == "openai"

    gw_auto_no_key = LLMGateway(provider="auto", api_key="")
    assert gw_auto_no_key.provider == "ollama"

    gw_none = LLMGateway(provider="none", api_key="")
    res = asyncio.run(gw_none.generate(model="m", system_prompt="s", user_prompt="u"))
    assert not res.ok
    assert res.fallback_reason == "llm_disabled"

    gw_missing_key = LLMGateway(provider="openai", openai_base_url="https://api.groq.com/openai/v1", api_key="")
    res2 = asyncio.run(gw_missing_key.generate(model="m", system_prompt="s", user_prompt="u"))
    assert not res2.ok
    assert res2.fallback_reason == "missing_api_key"


def test_reasoning_model_sanitization_and_groq_gpt_oss_payload(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal chain of thought</think>\n{\"score\": 62}"
                        }
                    }
                ]
            }

    async def fake_post(self, url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json", {})
        return FakeResponse()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    gw = LLMGateway(
        provider="openai",
        openai_base_url="https://api.groq.com/openai/v1",
        api_key="test-key-123",
    )
    res = asyncio.run(
        gw.generate(
            model=' "openai/gpt-oss-20b" ',
            system_prompt="sys",
            user_prompt="usr",
            max_tokens=320,
        )
    )
    assert res.ok
    assert res.model == "openai/gpt-oss-20b"
    assert res.text == '{"score": 62}'
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["json"]["reasoning_effort"] == "low"
    assert captured["json"]["max_tokens"] == 1024



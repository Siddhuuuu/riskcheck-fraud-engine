"""
RiskCheck — Resilient LLM Gateway & 3-State Circuit Breaker
Supports local Ollama and OpenAI-compatible HTTP endpoints (Groq, OpenRouter, vLLM)
with CLOSED -> OPEN -> HALF_OPEN circuit-breaker protection and sub-millisecond fail-fast.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import httpx

from app.config import (
    CIRCUIT_BREAKER_COOLDOWN_SEC,
    CIRCUIT_BREAKER_FAIL_THRESHOLD,
    LLM_API_KEY,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OPENAI_BASE_URL,
)

logger = logging.getLogger(__name__)


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True)
class LLMCallResult:
    ok: bool
    text: str
    latency_ms: float
    model: str
    circuit_state: str
    fallback_reason: Optional[str] = None


class CircuitBreaker:
    """Thread-safe 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(
        self,
        fail_threshold: int = CIRCUIT_BREAKER_FAIL_THRESHOLD,
        cooldown_sec: float = CIRCUIT_BREAKER_COOLDOWN_SEC,
        clock_fn=time.monotonic,
    ) -> None:
        self.fail_threshold = max(1, int(fail_threshold))
        self.cooldown_sec = max(0.1, float(cooldown_sec))
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: Optional[float] = None
        self._half_open_in_flight = False
        self._total_requests = 0
        self._total_fallbacks = 0
        self._last_error: Optional[str] = None

    def allow_request(self) -> tuple[bool, CircuitState]:
        with self._lock:
            self._total_requests += 1
            if self._state == CircuitState.CLOSED:
                return True, self._state

            if self._state == CircuitState.OPEN:
                elapsed = self._clock() - (self._opened_at or 0.0)
                if elapsed >= self.cooldown_sec:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_in_flight = True
                    return True, self._state
                self._total_fallbacks += 1
                return False, self._state

            # HALF_OPEN: allow only one concurrent probe request
            if not self._half_open_in_flight:
                self._half_open_in_flight = True
                return True, self._state
            self._total_fallbacks += 1
            return False, self._state

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = False
            self._state = CircuitState.CLOSED
            self._last_error = None

    def record_failure(self, error_msg: str) -> None:
        with self._lock:
            self._last_error = error_msg[:200]
            self._total_fallbacks += 1
            self._half_open_in_flight = False
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                return

            self._failure_count += 1
            if self._failure_count >= self.fail_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = False
            self._last_error = None

    def snapshot(self) -> dict:
        with self._lock:
            # Reflect cooldown expiry lazily on read
            state = self._state
            if state == CircuitState.OPEN and self._opened_at is not None:
                if (self._clock() - self._opened_at) >= self.cooldown_sec:
                    state = CircuitState.HALF_OPEN
            return {
                "state": state.value,
                "failure_count": self._failure_count,
                "fail_threshold": self.fail_threshold,
                "cooldown_sec": self.cooldown_sec,
                "total_requests": self._total_requests,
                "total_fallbacks": self._total_fallbacks,
                "last_error": self._last_error,
            }


def _strip_reasoning_tags(text: Optional[str]) -> str:
    """Remove inline <think>...</think> blocks emitted by reasoning models."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    return cleaned.strip()


class LLMGateway:
    """Unified async LLM gateway with connection reuse & circuit-breaker protection."""

    def __init__(
        self,
        provider: str = LLM_PROVIDER,
        ollama_base_url: str = OLLAMA_BASE_URL,
        openai_base_url: str = OPENAI_BASE_URL,
        api_key: str = LLM_API_KEY,
        breaker: Optional[CircuitBreaker] = None,
    ) -> None:
        raw_provider = provider.strip().strip('"').strip("'").lower()
        clean_key = (api_key or "").strip().strip('"').strip("'")
        if raw_provider == "auto":
            self.provider = "openai" if clean_key else "ollama"
        else:
            self.provider = raw_provider
        self.ollama_base_url = ollama_base_url.strip().strip('"').strip("'").rstrip("/")
        self.openai_base_url = openai_base_url.strip().strip('"').strip("'").rstrip("/")
        self.api_key = clean_key
        self.breaker = breaker or CircuitBreaker()

    async def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
        timeout_sec: float = 5.0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        if self.provider == "none":
            return LLMCallResult(
                ok=False,
                text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=model,
                circuit_state=self.breaker.snapshot()["state"],
                fallback_reason="llm_disabled",
            )

        is_local_openai = ("127.0.0.1" in self.openai_base_url or "localhost" in self.openai_base_url)
        if self.provider == "openai" and not self.api_key and not is_local_openai:
            return LLMCallResult(
                ok=False,
                text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=model,
                circuit_state=self.breaker.snapshot()["state"],
                fallback_reason="missing_api_key",
            )

        allowed, state = self.breaker.allow_request()
        if not allowed:
            return LLMCallResult(
                ok=False,
                text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=model,
                circuit_state=state.value,
                fallback_reason="circuit_open",
            )

        clean_model = model.strip().strip('"').strip("'")
        try:
            use_env_proxy = not (
                self.provider != "openai"
                and ("127.0.0.1" in self.ollama_base_url or "localhost" in self.ollama_base_url)
            )
            async with httpx.AsyncClient(timeout=timeout_sec, trust_env=use_env_proxy) as client:
                if self.provider == "openai":
                    headers = {"Content-Type": "application/json"}
                    if self.api_key:
                        headers["Authorization"] = f"Bearer {self.api_key}"
                    is_groq_gpt_oss = (
                        "groq.com" in self.openai_base_url.lower()
                        and "gpt-oss" in clean_model.lower()
                    )
                    payload = {
                        "model": clean_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "max_tokens": max(max_tokens, 1024) if is_groq_gpt_oss else max_tokens,
                    }
                    if is_groq_gpt_oss:
                        # Keep Stage 2 / dispute latency bounded and prevent reasoning starvation
                        payload["reasoning_effort"] = "low"
                    resp = await client.post(
                        f"{self.openai_base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    raw_text = data["choices"][0]["message"].get("content")
                    text = _strip_reasoning_tags(raw_text)
                else:
                    resp = await client.post(
                        f"{self.ollama_base_url}/api/generate",
                        json={
                            "model": clean_model,
                            "system": system_prompt,
                            "prompt": user_prompt,
                            "stream": False,
                            "options": {"temperature": temperature, "num_predict": max_tokens},
                        },
                    )
                    resp.raise_for_status()
                    text = _strip_reasoning_tags(resp.json().get("response", ""))

            self.breaker.record_success()
            return LLMCallResult(
                ok=bool(text and text.strip()),
                text=text or "",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=clean_model,
                circuit_state=self.breaker.snapshot()["state"],
                fallback_reason=None if (text and text.strip()) else "empty_response",
            )
        except httpx.HTTPStatusError as exc:
            body = (exc.response.text or "")[:300]
            err = f"HTTP {exc.response.status_code}: {body}"
            logger.warning("LLMGateway HTTP error (%s, model=%s): %s", self.provider, clean_model, err)
            self.breaker.record_failure(err)
            return LLMCallResult(
                ok=False,
                text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=clean_model,
                circuit_state=self.breaker.snapshot()["state"],
                fallback_reason=err[:120],
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("LLMGateway call failed (%s, model=%s): %s", self.provider, clean_model, err)
            self.breaker.record_failure(err)
            return LLMCallResult(
                ok=False,
                text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=clean_model,
                circuit_state=self.breaker.snapshot()["state"],
                fallback_reason=err[:120],
            )

"""
A small wrapper around forecasting-tools' GeneralLlm that makes free-tier
models usable unattended:

- paces calls per model (a minimum gap between two calls to the same model),
- retries overloaded / per-minute rate-limited calls with exponential backoff,
  honouring the "retry in Ns" hint that the Gemini API sends back,
- marks a model as spent for the rest of the run when its daily quota is used
  up (or it is not offered on the free tier), and moves on to the next model,
- stops the whole run cleanly once every model is spent.
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)


class AllModelsExhausted(RuntimeError):
    """Every model in the chain is out of quota or unavailable for this run."""


class FatalLlmError(RuntimeError):
    """Configuration problem (bad key etc.) where retrying cannot help."""


# Error kinds
TRANSIENT = "transient"  # overloaded, per-minute limit, timeout, 5xx
SPENT = "spent"  # daily quota used up, or model not available to this key
FATAL = "fatal"  # bad key / permissions: stop everything
BAD_REQUEST = "bad_request"  # this prompt failed on this model; try another

_RETRY_IN = re.compile(r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", re.IGNORECASE)
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"([\d.]+)s"')


def parse_retry_after_seconds(message: str) -> float | None:
    match = _RETRY_IN.search(message)
    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2) or 0)
        seconds = float(match.group(3) or 0)
        return hours * 3600 + minutes * 60 + seconds
    match = _RETRY_DELAY.search(message)
    if match:
        return float(match.group(1))
    return None


def classify_error(error: BaseException) -> str:
    status = getattr(error, "status_code", None)
    message = str(error)
    lowered = message.lower()
    name = type(error).__name__.lower()

    if status in (401, 403) or "api key not valid" in lowered or "authentication" in name:
        return FATAL
    if status == 404 or "notfound" in name or "no longer available" in lowered:
        return SPENT
    if status == 429 or "ratelimit" in name or "resource_exhausted" in lowered:
        if "limit: 0" in lowered:
            return SPENT  # model not offered on this tier
        if "per day" in lowered or "perday" in lowered:
            return SPENT
        retry_after = parse_retry_after_seconds(message)
        if retry_after is not None and retry_after > 15 * 60:
            return SPENT
        return TRANSIENT
    if status is not None and 500 <= int(status) < 600:
        return TRANSIENT
    if any(
        word in name
        for word in ("timeout", "serviceunavailable", "internalserver", "apiconnection")
    ):
        return TRANSIENT
    if any(word in lowered for word in ("overloaded", "high demand", "unavailable", "timed out")):
        return TRANSIENT
    if status == 400 or "badrequest" in name:
        return BAD_REQUEST
    # Empty answers and other odd failures: worth another attempt.
    return TRANSIENT


@dataclass
class LlmResult:
    text: str
    model: str


@dataclass
class LlmPool:
    min_seconds_between_calls: float = 8.0
    temperature: float | None = 0.4
    timeout_seconds: int = 240
    max_retries_per_call: int = 5
    max_backoff_seconds: float = 90.0
    base_backoff_seconds: float = 8.0
    spent_models: set[str] = field(default_factory=set)
    calls_made: dict[str, int] = field(default_factory=dict)
    fatal_error: str | None = None
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    _last_call: dict[str, float] = field(default_factory=dict)
    _consecutive_failures: dict[str, int] = field(default_factory=dict)

    def is_spent(self, model: str) -> bool:
        return model in self.spent_models

    def all_spent(self, models: list[str]) -> bool:
        return all(m in self.spent_models for m in models)

    async def complete(
        self,
        prompt: str,
        models: list[str],
        system_prompt: str | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> LlmResult:
        """Try each model in order until one answers."""
        last_error: BaseException | None = None
        for model in models:
            if model in self.spent_models:
                continue
            try:
                text = await self._call_with_backoff(
                    model, prompt, system_prompt, extra_kwargs or {}
                )
                self._consecutive_failures[model] = 0
                return LlmResult(text=text, model=model)
            except FatalLlmError:
                raise
            except Exception as error:  # noqa: BLE001
                last_error = error
                failures = self._consecutive_failures.get(model, 0) + 1
                self._consecutive_failures[model] = failures
                if failures >= 2 and model not in self.spent_models:
                    logger.warning(f"{model} failed {failures} calls in a row; skipping it for this run")
                    self.spent_models.add(model)
                logger.warning(f"{model} gave up ({type(error).__name__}); trying next model")
        if self.all_spent(models):
            raise AllModelsExhausted(
                f"All models are out of quota or unavailable: {models}"
            )
        raise RuntimeError(f"No model in {models} answered. Last error: {last_error}")

    async def _pace(self, model: str) -> None:
        lock = self._locks.setdefault(model, asyncio.Lock())
        async with lock:
            last = self._last_call.get(model)
            if last is not None:
                wait = self.min_seconds_between_calls - (time.monotonic() - last)
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_call[model] = time.monotonic()

    async def _call_with_backoff(
        self,
        model: str,
        prompt: str,
        system_prompt: str | None,
        extra_kwargs: dict[str, Any],
    ) -> str:
        llm = GeneralLlm(
            model=model,
            temperature=self.temperature,
            timeout=self.timeout_seconds,
            allowed_tries=1,  # retries are handled here
            **extra_kwargs,
        )
        timeouts = 0
        for attempt in range(self.max_retries_per_call):
            await self._pace(model)
            self.calls_made[model] = self.calls_made.get(model, 0) + 1
            try:
                # Hard cap on wall time: a queued request can otherwise hang
                # well past the HTTP read timeout.
                return await asyncio.wait_for(
                    llm.invoke(prompt, system_prompt=system_prompt),
                    timeout=self.timeout_seconds + 15,
                )
            except Exception as error:  # noqa: BLE001
                kind = classify_error(error)
                short = str(error).replace("\n", " ")[:300]
                if "timeout" in type(error).__name__.lower() or "timed out" in short.lower():
                    timeouts += 1
                    if timeouts >= 2:
                        # A model that hangs twice is queued up; try another one.
                        raise
                if kind == FATAL:
                    self.fatal_error = f"{model}: {short}"
                    raise FatalLlmError(self.fatal_error) from error
                if kind == SPENT:
                    logger.warning(f"{model} is out of quota / unavailable for this run: {short}")
                    self.spent_models.add(model)
                    raise
                if kind == BAD_REQUEST:
                    logger.warning(f"{model} rejected the request: {short}")
                    raise
                if attempt == self.max_retries_per_call - 1:
                    raise
                hinted = parse_retry_after_seconds(str(error)) or 0.0
                backoff = min(
                    self.max_backoff_seconds,
                    max(hinted, self.base_backoff_seconds * (2**attempt)),
                )
                backoff += random.uniform(0, 3)
                logger.info(
                    f"{model} busy/rate-limited (attempt {attempt + 1}); waiting {backoff:.0f}s. {short[:120]}"
                )
                await asyncio.sleep(backoff)
        raise RuntimeError("unreachable")

    def usage_summary(self) -> str:
        parts = [f"{m}={n}" for m, n in sorted(self.calls_made.items())]
        spent = ", ".join(sorted(self.spent_models)) or "none"
        return f"LLM calls (incl. retries): {', '.join(parts) or 'none'}; spent this run: {spent}"

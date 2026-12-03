"""
All tunable settings in one place.

Every value can be overridden with an environment variable (locally via `.env`,
on GitHub via repository *variables* under Settings -> Secrets and variables ->
Actions -> Variables). Empty strings count as "not set".

The main switch is LLM_PROVIDER:
  - "gemini"     (default) free Google AI Studio tier, needs GEMINI_API_KEY
  - "openrouter" paid/credited models through OpenRouter, needs OPENROUTER_API_KEY
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = _env(name)
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Model presets. Strings are litellm model names.
# --------------------------------------------------------------------------- #

# Google AI Studio free tier (text models marked "Free of charge" on the
# Gemini pricing page, checked Dec 2026 against a fresh free-tier key).
# Each model has its own free quota per project, so the ensemble deliberately
# spreads calls across different models, and falls back down the list when a
# model is overloaded (HTTP 503) or out of daily quota (HTTP 429).
# Not usable on the free tier: Pro / gemini-4-neon / gemini-4-carbon (quota 0),
# gemini-2.5-* (closed to new keys), Google Search grounding (paid only).
# The newest Flash models (3.5-3.8) exist on the free tier but mostly answer
# "high demand" (503) to free keys, so they sit in the fallback list where they
# are tried only when a reliable model is out of quota.
GEMINI_PRESET = {
    # One ensemble member per entry, in this order.
    "forecasters": [
        "gemini/gemini-4-hydrogen",
        "gemini/gemini-3-flash-preview",
        "gemini/gemini-3.5-flash-lite",
    ],
    # Used when a forecaster model is out of quota or unavailable.
    "fallbacks": [
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.1-flash-lite",
        "gemini/gemini-3.7-flash",
        "gemini/gemini-3.6-flash",
        "gemini/gemini-3.5-flash",
        "gemini/gemma-4-31b-it",
    ],
    # Cheap model that re-formats an answer when the local parser fails.
    "parser": [
        "gemini/gemini-3.1-flash-lite",
        "gemini/gemini-3.5-flash-lite",
    ],
    # Optional LLM web-search brief. Off by default on the free tier because
    # Google Search grounding is not free; set RESEARCH_MODEL to enable.
    "research": "",
    "research_uses_google_search": True,
    # Free-tier limits are low; keep a gap between calls to the same model.
    "min_seconds_between_calls": 8.0,
    # Gemini 3+ models are tuned for their default sampling settings.
    "temperature": None,
}

# Switch to this with LLM_PROVIDER=openrouter once credits are available.
OPENROUTER_PRESET = {
    "forecasters": [
        "openrouter/openai/gpt-6.2-sol",
        "openrouter/google/gemini-4-hydrogen",
        "openrouter/deepseek/deepseek-v4-pro",
    ],
    "fallbacks": [
        "openrouter/deepseek/deepseek-v4-flash",
    ],
    "parser": [
        "openrouter/deepseek/deepseek-v4-flash",
    ],
    "research": "openrouter/perplexity/sonar-pro",
    "research_uses_google_search": False,
    "min_seconds_between_calls": 1.0,
    "temperature": 0.4,
}

PRESETS = {"gemini": GEMINI_PRESET, "openrouter": OPENROUTER_PRESET}


@dataclass
class BotConfig:
    provider: str
    forecaster_models: list[str]
    fallback_models: list[str]
    parser_models: list[str]
    research_model: str
    research_uses_google_search: bool
    min_seconds_between_calls: float
    temperature: float | None
    llm_timeout_seconds: int
    max_retries_per_call: int
    max_backoff_seconds: float
    # What to forecast on
    tournaments: list[str] = field(default_factory=list)
    max_questions_per_run: int = 12
    run_time_budget_minutes: int = 45
    test_max_questions: int = 4
    # Research switches
    use_asknews: bool = True
    use_google_news: bool = True
    use_manifold: bool = True
    news_items: int = 10

    @property
    def ensemble_size(self) -> int:
        return len(self.forecaster_models)


# Tournament ids/slugs forecast in "tournament" mode, highest priority first.
# "minibench" always points at the current MiniBench round. The seasonal
# FutureEval id comes from forecasting-tools; the extra slugs are guesses for
# the January 2027 season and are skipped quietly while they don't exist.
# Override with TOURNAMENTS="minibench,<slug-or-id>,..." if Metaculus uses a
# different slug. The quarterly Market Pulse round accepts bots too; it comes
# last so the benchmark questions get the free-tier budget first.
DEFAULT_EXTRA_SEASON_SLUGS = ["spring-futureeval-2027", "winter-futureeval-2027"]


def default_tournaments() -> list[str]:
    from forecasting_tools import MetaculusClient

    seasonal = str(MetaculusClient.CURRENT_AI_COMPETITION_ID)
    minibench = str(MetaculusClient.CURRENT_MINIBENCH_ID)
    market_pulse = str(MetaculusClient.CURRENT_MARKET_PULSE_ID)
    ordered = [minibench, seasonal, *DEFAULT_EXTRA_SEASON_SLUGS, market_pulse]
    seen: list[str] = []
    for item in ordered:
        if item not in seen:
            seen.append(item)
    return seen


def load_config() -> BotConfig:
    provider = _env("LLM_PROVIDER", "gemini").lower()
    if provider not in PRESETS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {sorted(PRESETS)}, got {provider!r}"
        )
    preset = PRESETS[provider]
    tournaments_env = _env_list("TOURNAMENTS", [])
    return BotConfig(
        provider=provider,
        forecaster_models=_env_list("FORECASTER_MODELS", preset["forecasters"]),
        fallback_models=_env_list("FALLBACK_MODELS", preset["fallbacks"]),
        parser_models=_env_list("PARSER_MODELS", preset["parser"]),
        research_model=_env("RESEARCH_MODEL", preset["research"]),
        research_uses_google_search=_env_bool(
            "RESEARCH_GOOGLE_SEARCH", preset["research_uses_google_search"]
        ),
        min_seconds_between_calls=_env_float(
            "MIN_SECONDS_BETWEEN_CALLS", preset["min_seconds_between_calls"]
        ),
        temperature=(
            _env_float("LLM_TEMPERATURE", 0.4) if _env("LLM_TEMPERATURE") else preset["temperature"]
        ),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 150),
        max_retries_per_call=_env_int("MAX_RETRIES_PER_CALL", 3),
        max_backoff_seconds=_env_float("MAX_BACKOFF_SECONDS", 60.0),
        tournaments=tournaments_env or default_tournaments(),
        max_questions_per_run=_env_int("MAX_QUESTIONS_PER_RUN", 12),
        run_time_budget_minutes=_env_int("RUN_TIME_BUDGET_MINUTES", 45),
        test_max_questions=_env_int("TEST_MAX_QUESTIONS", 4),
        use_asknews=_env_bool("USE_ASKNEWS", True),
        use_google_news=_env_bool("USE_GOOGLE_NEWS", True),
        use_manifold=_env_bool("USE_MANIFOLD", True),
        news_items=_env_int("NEWS_ITEMS", 10),
    )


def provider_key_name(provider: str) -> str:
    return {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}[provider]

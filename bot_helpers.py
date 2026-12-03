"""
Runtime helpers: environment checks, start/end banners, GitHub job summary,
and quieting of noisy dependency warnings. Adapted from the official
Metaculus bot template.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Sequence

_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


SECRET_ENV_NAMES = (
    "METACULUS_TOKEN",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "ASKNEWS_CLIENT_ID",
    "ASKNEWS_SECRET",
    "ASKNEWS_API_KEY",
)


def clean_secret_env() -> None:
    """Strip whitespace and stray byte-order marks from pasted keys."""
    for name in SECRET_ENV_NAMES:
        value = os.environ.get(name)
        if value is None:
            continue
        cleaned = value.replace("﻿", "").strip().strip('"').strip("'")
        if cleaned != value:
            os.environ[name] = cleaned


def silence_noisy_dependencies() -> None:
    """Call before importing forecasting_tools."""
    warnings.filterwarnings("ignore", message=r".*does not support cost tracking.*")
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False
    logging.getLogger("httpx").setLevel(logging.WARNING)


def check_environment(config: Any, strict: bool = True) -> None:
    """Verify METACULUS_TOKEN and the key for the chosen LLM provider."""
    from config import provider_key_name

    problems: list[str] = []
    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing. Create a bot account token at "
            "https://www.metaculus.com/futureeval/participate/"
        )
    key_name = provider_key_name(config.provider)
    if not _is_real_env(key_name):
        problems.append(
            f"LLM_PROVIDER={config.provider} needs {key_name}, which is not set."
        )
    if problems:
        print("Setup problems:")
        for problem in problems:
            print(f"  - {problem}")
        if strict:
            sys.exit(1)


def print_startup_banner(run_mode: str, will_publish: bool, config: Any) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"Running mode={run_mode}, {publish}, provider={config.provider}")
    print(f"  forecasters: {', '.join(config.forecaster_models)}")
    print(f"  fallbacks:   {', '.join(config.fallback_models)}")
    if run_mode == "tournament":
        print(f"  tournaments: {', '.join(config.tournaments)}")
    print()


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80
    print()
    print(banner)
    if not forecast_reports:
        print("No new questions to forecast on this run.")
        print(banner)
        return
    verb = "submitted" if will_publish else "produced (dry run)"
    print(f"{len(valid)} forecast(s) {verb}, {len(exceptions)} failed.")
    for report in valid:
        note = f"  ({len(report.errors)} minor error(s))" if report.errors else ""
        print(f"  OK   {report.question.page_url}{note}")
    if will_publish and valid and tournament_url:
        print(f"\n  Tournament: {tournament_url}")
    for exc in exceptions:
        message = str(exc).replace("\n", " ")
        if len(message) > 300:
            message = message[:300] + "..."
        print(f"  FAIL {type(exc).__name__}: {message}")
    print(banner)


def write_github_step_summary(
    run_mode: str,
    questions: Sequence[Any],
    results: Sequence[Any],
    stop_reason: str | None,
    usage: str,
) -> None:
    """Add a short Markdown summary to the GitHub Actions run page."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    from forecasting_tools import ForecastReport

    valid = [r for r in results if isinstance(r, ForecastReport)]
    lines = [
        f"### Forecast bot ({run_mode})",
        f"- Questions selected: {len(questions)}",
        f"- Forecasts posted: {len(valid)}",
        f"- Failures: {len(results) - len(valid)}",
    ]
    if stop_reason:
        lines.append(f"- Stopped early: {stop_reason}")
    lines.append(f"- {usage}")
    for report in valid:
        lines.append(f"  - {report.question.page_url}")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

import parsing  # noqa: E402
from llm_pool import (  # noqa: E402
    BAD_REQUEST,
    FATAL,
    SPENT,
    TRANSIENT,
    AllModelsExhausted,
    LlmPool,
    classify_error,
    parse_retry_after_seconds,
)


# ----------------------------------------------------------------- parsing ---

def test_binary_takes_last_probability():
    text = "Draft: Probability: 80%\n...\n**Probability: 35%**"
    assert parsing.parse_binary(text) == pytest.approx(0.35)


def test_binary_decimal_and_missing():
    assert parsing.parse_binary("Probability: 0.2") == pytest.approx(0.2)
    assert parsing.parse_binary("I think it's likely") is None


def test_multiple_choice_basic():
    text = "reasoning...\nOption_A: 10%\nRed: 20%\nBlue: 30%\nGreen: 50%"
    probs = parsing.parse_multiple_choice(text, ["Red", "Blue", "Green"])
    assert probs == pytest.approx([0.2, 0.3, 0.5], abs=1e-6)
    assert sum(probs) == pytest.approx(1.0)


def test_multiple_choice_labels_with_dashes_and_markdown():
    options = ["2027-2028", "After 2028", "Never"]
    text = "- **2027-2028**: 45%\n- After 2028: 35%\n- Never: 20%"
    probs = parsing.parse_multiple_choice(text, options)
    assert probs == pytest.approx([0.45, 0.35, 0.20], abs=1e-6)


def test_multiple_choice_missing_option_returns_none():
    assert parsing.parse_multiple_choice("Red: 50%\nBlue: 50%", ["Red", "Blue", "Green"]) is None


def test_multiple_choice_floor_and_sum():
    probs = parsing.parse_multiple_choice("A: 100%\nB: 0%", ["A", "B"])
    assert probs[1] > 0
    assert sum(probs) == pytest.approx(1.0)


def test_numeric_percentiles():
    text = (
        "Percentile 10: 1,000\nPercentile 20: 1,200\nPercentile 40: 1,500 (median-ish)\n"
        "Percentile 60: 1,700\nPercentile 80: 2,000\nPercentile 90: 2,400 (highest number value)"
    )
    pairs = parsing.parse_numeric_percentiles(text)
    assert [p for p, _ in pairs] == pytest.approx([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    assert pairs[0][1] == 1000 and pairs[-1][1] == 2400


def test_numeric_negative_and_equal_values():
    text = "\n".join(
        f"Percentile {p}: {v}" for p, v in zip(parsing.PERCENTILES, [-5, -2, 0, 0, 3, 7])
    )
    pairs = parsing.parse_numeric_percentiles(text)
    values = [v for _, v in pairs]
    assert values[0] == -5
    assert all(b > a for a, b in zip(values, values[1:]))


def test_numeric_rejects_scale_words():
    text = "\n".join(f"Percentile {p}: {p} million" for p in parsing.PERCENTILES)
    assert parsing.parse_numeric_percentiles(text) is None


def test_numeric_rejects_decreasing():
    text = "\n".join(
        f"Percentile {p}: {v}" for p, v in zip(parsing.PERCENTILES, [6, 5, 4, 3, 2, 1])
    )
    assert parsing.parse_numeric_percentiles(text) is None


def test_date_percentiles():
    dates = ["2027-01-01", "2027-02-01", "2027-03-01", "2027-04-01", "2027-05-01", "2027-06-01"]
    text = "\n".join(f"Percentile {p}: {d}" for p, d in zip(parsing.PERCENTILES, dates))
    pairs = parsing.parse_date_percentiles(text)
    assert pairs[0][1].year == 2027 and pairs[-1][1].month == 6


# ------------------------------------------------------- error handling ---

class FakeError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def test_classify_errors():
    assert classify_error(FakeError("high demand", 503)) == TRANSIENT
    assert classify_error(FakeError("Quota exceeded ... requests per day limit exceeded", 429)) == SPENT
    assert classify_error(FakeError("Quota exceeded, limit: 0, model: x", 429)) == SPENT
    assert classify_error(FakeError("per minute limit. Please retry in 37.5s", 429)) == TRANSIENT
    assert classify_error(FakeError("Please retry in 6h58m54.1s", 429)) == SPENT
    assert classify_error(FakeError("API key not valid", 400)) == FATAL
    assert classify_error(FakeError("models/x is no longer available", 404)) == SPENT
    assert classify_error(FakeError("bad schema", 400)) == BAD_REQUEST


def test_parse_retry_after():
    assert parse_retry_after_seconds("Please retry in 37.5s") == pytest.approx(37.5)
    assert parse_retry_after_seconds("retry in 1h2m3s") == pytest.approx(3723)
    assert parse_retry_after_seconds('"retryDelay": "12s"') == pytest.approx(12)
    assert parse_retry_after_seconds("nothing") is None


def test_pool_falls_back_and_marks_spent(monkeypatch):
    pool = LlmPool(min_seconds_between_calls=0, base_backoff_seconds=0, max_backoff_seconds=0)
    calls = []

    async def fake_call(self, model, prompt, system_prompt, extra_kwargs):
        calls.append(model)
        if model == "m1":
            self.spent_models.add("m1")
            raise FakeError("requests per day limit exceeded", 429)
        return f"answer from {model}"

    monkeypatch.setattr(LlmPool, "_call_with_backoff", fake_call)
    result = asyncio.run(pool.complete("hi", ["m1", "m2"]))
    assert result.model == "m2" and result.text == "answer from m2"
    assert pool.is_spent("m1")
    # A spent model is not tried again.
    calls.clear()
    asyncio.run(pool.complete("hi", ["m1", "m2"]))
    assert calls == ["m2"]


def test_pool_raises_when_everything_spent(monkeypatch):
    pool = LlmPool(min_seconds_between_calls=0)
    pool.spent_models.update({"a", "b"})
    with pytest.raises(AllModelsExhausted):
        asyncio.run(pool.complete("hi", ["a", "b"]))


def test_clean_secret_env(monkeypatch):
    from bot_helpers import clean_secret_env

    monkeypatch.setenv("METACULUS_TOKEN", "\ufeffabc123 \r\n")
    clean_secret_env()
    assert os.environ["METACULUS_TOKEN"] == "abc123"

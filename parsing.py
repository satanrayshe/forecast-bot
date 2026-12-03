"""
Local (no-LLM) parsers for the final answer lines the prompts ask for.

Parsing locally saves one or two model calls per forecast, which matters on a
free tier. When a parser returns None the bot asks a small model to restate
the answer in the strict format and parses again.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone

PERCENTILES = (10, 20, 40, 60, 80, 90)

_NUMBER = r"[-−]?\s*\d[\d,]*(?:\.\d+)?"


def _strip_markdown(text: str) -> str:
    return text.replace("**", "").replace("__", "").replace("`", "")


def parse_binary(text: str) -> float | None:
    """Return the last 'Probability: ZZ%' as a decimal in [0, 1]."""
    text = _strip_markdown(text)
    matches = re.findall(
        r"probability\s*[:=]\s*(" + _NUMBER + r")\s*(%?)", text, flags=re.IGNORECASE
    )
    if not matches:
        return None
    raw, percent_sign = matches[-1]
    value = _to_float(raw)
    if value is None:
        return None
    if percent_sign or value > 1:
        value = value / 100
    if not 0 <= value <= 1:
        return None
    return value


def _normalise_label(label: str) -> str:
    label = unicodedata.normalize("NFKC", label)
    label = _strip_markdown(label).strip().strip("\"'").strip()
    label = re.sub(r"^[-*•\s]+", "", label)
    label = re.sub(r"^option[\s_]*([a-z0-9]{1,2}\b)?\s*[:.)-]?\s*", "", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+", " ", label)
    return label.strip().strip("\"'").lower()


def parse_multiple_choice(text: str, options: list[str]) -> list[float] | None:
    """Return probabilities aligned with `options`, or None if any is missing."""
    text = _strip_markdown(text)
    wanted = {_normalise_label(o): i for i, o in enumerate(options)}
    found: dict[int, float] = {}
    line_pattern = re.compile(r"^(.*?)\s*[:=–—-]\s*(" + _NUMBER + r")\s*%?\s*$")
    for line in reversed(text.splitlines()):
        match = line_pattern.match(line.strip())
        if not match:
            continue
        label = _normalise_label(match.group(1))
        index = wanted.get(label)
        if index is None:
            # Accept a unique containment match (e.g. 'Option A: Yes, before 2027').
            candidates = [i for name, i in wanted.items() if name and (name == label or name in label)]
            if len(candidates) == 1:
                index = candidates[0]
        if index is None or index in found:
            continue
        value = _to_float(match.group(2))
        if value is None:
            continue
        found[index] = value
        if len(found) == len(options):
            break
    if len(found) != len(options):
        return None
    values = [found[i] for i in range(len(options))]
    total = sum(values)
    if total <= 0:
        return None
    if total > 1.5:  # given as percentages
        values = [v / 100 for v in values]
    return normalise_probabilities(values)


def normalise_probabilities(values: list[float], floor: float = 0.005) -> list[float]:
    values = [max(0.0, v) for v in values]
    total = sum(values)
    if total <= 0:
        return [1 / len(values)] * len(values)
    values = [v / total for v in values]
    values = [max(floor, v) for v in values]
    total = sum(values)
    values = [v / total for v in values]
    # Make the sum exactly 1 by absorbing rounding error in the largest entry.
    rounded = [round(v, 6) for v in values]
    largest = max(range(len(rounded)), key=lambda i: rounded[i])
    rounded[largest] = round(rounded[largest] + (1 - sum(rounded)), 6)
    return rounded


def parse_numeric_percentiles(text: str) -> list[tuple[float, float]] | None:
    """Return [(0.1, v10), (0.2, v20), ...] from 'Percentile NN: value' lines."""
    text = _strip_markdown(text)
    values: dict[int, float] = {}
    for p in PERCENTILES:
        matches = re.findall(
            rf"percentile\s*{p}\s*[:=]\s*([^\n]*)", text, flags=re.IGNORECASE
        )
        if not matches:
            return None
        value = _parse_plain_number(matches[-1])
        if value is None:
            return None
        values[p] = value
    ordered = [values[p] for p in PERCENTILES]
    if any(b < a for a, b in zip(ordered, ordered[1:])):
        return None
    ordered = _make_strictly_increasing(ordered)
    return [(p / 100, v) for p, v in zip(PERCENTILES, ordered)]


def parse_date_percentiles(text: str) -> list[tuple[float, datetime]] | None:
    text = _strip_markdown(text)
    values: dict[int, datetime] = {}
    for p in PERCENTILES:
        matches = re.findall(
            rf"percentile\s*{p}\s*[:=]\s*(\d{{4}}-\d{{2}}-\d{{2}}(?:[T ]\d{{2}}:\d{{2}}(?::\d{{2}})?Z?)?)",
            text,
            flags=re.IGNORECASE,
        )
        if not matches:
            return None
        parsed = _parse_date(matches[-1])
        if parsed is None:
            return None
        values[p] = parsed
    ordered = [values[p] for p in PERCENTILES]
    if any(b < a for a, b in zip(ordered, ordered[1:])):
        return None
    return [(p / 100, d) for p, d in zip(PERCENTILES, ordered)]


def _parse_date(raw: str) -> datetime | None:
    raw = raw.strip().replace(" ", "T").rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _to_float(raw: str) -> float | None:
    cleaned = raw.replace("−", "-").replace(",", "").replace(" ", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_plain_number(raw: str) -> float | None:
    """Parse '1,234.5', '$1,234', '-3.2 %', '12 units'. Refuse scale words."""
    raw = raw.strip()
    raw = re.sub(r"\(.*?\)", "", raw)  # '(lowest number value)'
    if re.search(r"\b(thousand|million|billion|trillion|bn|mn)\b", raw, re.IGNORECASE):
        return None
    if re.search(r"\d\s*[kKmMbBtT]\b", raw):
        return None
    if re.search(r"\d[eE][+-]?\d", raw):
        return None
    match = re.search(_NUMBER, raw)
    if not match:
        return None
    return _to_float(match.group(0))


def _make_strictly_increasing(values: list[float]) -> list[float]:
    result = list(values)
    span = abs(result[-1] - result[0]) or max(1.0, abs(result[0]))
    epsilon = span * 1e-6
    for i in range(1, len(result)):
        if result[i] <= result[i - 1]:
            result[i] = result[i - 1] + epsilon
    return result

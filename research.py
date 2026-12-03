"""
Research step: collect fresh evidence for a question without paid APIs.

Sources, each optional and failure-tolerant:
1. Google News RSS search (free, no key): recent headlines with dates.
2. AskNews (if ASKNEWS_CLIENT_ID + ASKNEWS_SECRET are set; free tier is
   about 1,000 calls a month, two calls per question).
3. Manifold Markets search (free, no key): related crowd forecasts, shown to
   the forecasters as weak evidence because the match may be loose.
4. Optional LLM web-search brief (RESEARCH_MODEL), off on the free tier.

The output is plain text that is pasted into every forecaster prompt.
"""
from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests
from forecasting_tools import MetaculusQuestion

logger = logging.getLogger(__name__)

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; forecast-bot/1.0)"}

_STOPWORDS = {
    "will", "the", "a", "an", "of", "in", "on", "by", "for", "to", "be", "is",
    "are", "at", "or", "and", "before", "after", "than", "more", "less", "what",
    "which", "who", "how", "many", "much", "between", "with", "from", "as",
    "this", "that", "its", "it", "does", "do", "did", "has", "have", "any",
    "least", "most", "end", "next", "per", "according",
}


def search_query_for(question: MetaculusQuestion, max_words: int = 9) -> str:
    """Turn a question title into a short keyword query."""
    title = question.question_text
    title = re.sub(r"\[.*?\]|\(.*?\)", " ", title)
    words = re.findall(r"[A-Za-z0-9$%.\-']+", title)
    keywords = [w.strip(".'") for w in words if w.lower().strip(".'") not in _STOPWORDS]
    keywords = [w for w in keywords if w]
    return " ".join(keywords[:max_words]) or title[:120]


def google_news(query: str, limit: int = 10, timeout: int = 15) -> list[dict]:
    url = (
        "https://news.google.com/rss/search?q="
        + quote_plus(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    response = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    items = []
    for item in root.iter("item"):
        title = html.unescape(item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        link = (item.findtext("link") or "").strip()
        published = item.findtext("pubDate") or ""
        try:
            when = parsedate_to_datetime(published)
        except (TypeError, ValueError):
            when = None
        if source and title.endswith(f" - {source}"):
            title = title[: -len(f" - {source}")].strip()
        items.append({"title": title, "source": source, "link": link, "date": when})
    items.sort(
        key=lambda x: x["date"] or datetime(1970, 1, 1, tzinfo=timezone.utc),
        reverse=True,
    )
    return items[:limit]


def format_news(items: list[dict]) -> str:
    if not items:
        return "No recent headlines found."
    lines = []
    for item in items:
        date = item["date"].strftime("%Y-%m-%d") if item["date"] else "unknown date"
        source = f" ({item['source']})" if item["source"] else ""
        lines.append(f"- {date}: {item['title']}{source}")
    return "\n".join(lines)


def manifold_markets(query: str, limit: int = 4, timeout: int = 15) -> list[dict]:
    response = requests.get(
        "https://api.manifold.markets/v0/search-markets",
        params={
            "term": query,
            "limit": limit,
            "filter": "open",
            "contractType": "BINARY",
            "sort": "liquidity",
        },
        headers=HTTP_HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    markets = []
    for market in response.json()[:limit]:
        probability = market.get("probability")
        if probability is None:
            continue
        markets.append(
            {
                "question": market.get("question", ""),
                "probability": float(probability),
                "url": market.get("url", ""),
                "traders": market.get("uniqueBettorCount", 0),
            }
        )
    return markets


def format_markets(markets: list[dict]) -> str:
    if not markets:
        return "No related prediction markets found."
    return "\n".join(
        f"- \"{m['question']}\": {m['probability'] * 100:.0f}% ({m['traders']} traders) {m['url']}"
        for m in markets
    )


async def asknews_digest(question: MetaculusQuestion) -> str:
    from forecasting_tools import AskNewsSearcher

    return await AskNewsSearcher().get_formatted_news_async(question.question_text)


def asknews_available() -> bool:
    has_oauth = bool(os.getenv("ASKNEWS_CLIENT_ID")) and bool(os.getenv("ASKNEWS_SECRET"))
    return has_oauth or bool(os.getenv("ASKNEWS_API_KEY"))


class Researcher:
    def __init__(self, config, pool) -> None:
        self.config = config
        self.pool = pool
        self._asknews_disabled = not (config.use_asknews and asknews_available())
        self._llm_research_disabled = not config.research_model
        self._lock = asyncio.Lock()

    async def research(self, question: MetaculusQuestion) -> str:
        query = search_query_for(question)
        sections: list[str] = []

        if self.config.use_google_news:
            try:
                items = await asyncio.to_thread(google_news, query, self.config.news_items)
                sections.append(
                    f"## Recent headlines (Google News search: \"{query}\")\n{format_news(items)}"
                )
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Google News search failed: {error}")

        if not self._asknews_disabled:
            try:
                async with self._lock:  # AskNews free tier: about 1 call / 10 s
                    digest = await asknews_digest(question)
                sections.append(f"## News articles (AskNews)\n{digest}")
            except Exception as error:  # noqa: BLE001
                logger.warning(f"AskNews failed, continuing without it: {error}")
                if "429" in str(error) or "quota" in str(error).lower():
                    self._asknews_disabled = True

        if not self._llm_research_disabled:
            brief = await self._llm_brief(question)
            if brief:
                sections.append(f"## Web search brief\n{brief}")

        if self.config.use_manifold:
            try:
                short_query = search_query_for(question, max_words=5)
                markets = await asyncio.to_thread(manifold_markets, short_query)
                sections.append(
                    "## Possibly related prediction markets (Manifold; may be a different question, use with care)\n"
                    + format_markets(markets)
                )
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Manifold search failed: {error}")

        if not sections:
            return "No external research was available. Rely on background knowledge and base rates."
        return "\n\n".join(sections)

    async def _llm_brief(self, question: MetaculusQuestion) -> str:
        prompt = (
            "You are a researcher helping a superforecaster. Search the web and write a "
            "concise rundown of the most relevant recent news and data for the question below, "
            "including whether it already looks resolved. Do not give a forecast.\n\n"
            f"Question: {question.question_text}\n\n"
            f"Resolution criteria: {question.resolution_criteria}\n\n{question.fine_print or ''}"
        )
        extra = {}
        if self.config.research_uses_google_search and self.config.research_model.startswith("gemini/"):
            extra["tools"] = [{"googleSearch": {}}]
        try:
            result = await self.pool.complete(
                prompt, [self.config.research_model], extra_kwargs=extra
            )
            return result.text
        except Exception as error:  # noqa: BLE001
            logger.warning(f"LLM research disabled for this run: {error}")
            self._llm_research_disabled = True
            return ""

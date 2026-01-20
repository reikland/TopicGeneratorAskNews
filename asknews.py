import re
import time
from typing import Any, Dict, List

import requests

from utils import dedupe_key, normalize_space


def topic_from_title(title: str) -> str:
    cleaned = normalize_space(title)
    cleaned = re.sub(r"\s+\|\s+.*$", "", cleaned)
    cleaned = re.sub(r"^[A-Z0-9 .,'-]{3,}:\s+", "", cleaned)
    return cleaned


def classify_forecast_category(title: str, classification: str = "") -> str:
    topic = (title or "").lower()
    cls = (classification or "").lower()

    if any(
        key in topic
        for key in [
            "rate",
            "rates",
            "interest",
            "policy rate",
            "central bank",
            "mpc",
            "basis point",
            "bps",
            "cut",
            "hike",
        ]
    ) or "monetary" in topic:
        return "Macro/Monetary policy"
    if any(key in topic for key in ["inflation", "cpi", "prices", "disinflation"]):
        return "Macro/Inflation"
    if any(
        key in topic
        for key in [
            "fx",
            "currency",
            "devaluation",
            "dirham",
            "peso",
            "lira",
            "rand",
            "exchange rate",
        ]
    ):
        return "Macro/FX"
    if any(
        key in topic
        for key in ["gdp", "growth", "recession", "unemployment", "jobs", "activity", "output"]
    ):
        return "Macro/Growth & activity"
    if any(
        key in topic for key in ["budget", "tax", "tariff", "subsidy", "fiscal", "deficit", "debt", "treasury"]
    ):
        return "Macro/Fiscal & public finance"
    if any(key in topic for key in ["bank", "credit", "loan", "npl", "capital adequacy", "liquidity"]):
        return "Finance/Banking & credit"
    if any(
        key in topic
        for key in ["stocks", "equities", "index", "bonds", "yields", "spreads", "commodities", "oil", "gas", "gold"]
    ):
        return "Markets/Assets & commodities"

    if cls:
        if cls in ["finance", "business"]:
            return "Macro/Monetary policy" if "rate" in topic else "Markets/Assets & commodities"
        return f"Other/{classification}"
    return "Other/General"


def asknews_fetch_articles(
    asknews_api_key: str,
    query: str,
    n_articles: int,
    categories: List[str],
    languages: List[str],
    method: str = "kw",
    strategy: str = "latest news",
    historical: bool = False,
    days_back: int = 7,
) -> List[Dict[str, Any]]:
    url = "https://api.asknews.app/v1/news/search"
    headers = {"Authorization": f"Bearer {asknews_api_key}"}
    params: Dict[str, Any] = {
        "query": query,
        "n_articles": int(n_articles),
        "categories": categories,
        "languages": languages,
        "method": method,
        "return_type": "dicts",
        "strategy": strategy,
    }
    if historical:
        now = int(time.time())
        params.update(
            {
                "historical": True,
                "start_timestamp": now - int(days_back) * 24 * 3600,
                "end_timestamp": now,
            }
        )

    response = requests.get(url, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    return data.get("as_dicts") or []


def build_seed_topics(articles: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    seen = set()
    rows: List[Dict[str, Any]] = []
    for article in articles:
        title = article.get("eng_title") or article.get("title") or ""
        if not title:
            continue
        seed = topic_from_title(title)
        key = dedupe_key(seed)
        if not key or key in seen:
            continue
        seen.add(key)

        rows.append(
            {
                "topic": seed,
                "forecast_category": classify_forecast_category(seed, article.get("classification") or ""),
                "source_title": normalize_space(title),
                "source_url": article.get("article_url") or "",
                "source_domain": article.get("domain_url") or "",
                "country": article.get("country") or "",
                "asknews_classification": article.get("classification") or "",
                "asknews_article_id": article.get("article_id") or "",
                "asknews_page_rank": article.get("page_rank") if article.get("page_rank") is not None else "",
            }
        )
        if len(rows) >= k:
            break
    return rows

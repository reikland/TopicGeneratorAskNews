import json
import re
from datetime import date
from typing import Any, Dict, List, Optional

import requests

from utils import format_forecast_window, normalize_space

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _extract_json(text: str) -> Optional[Any]:
    if not text:
        return None
    cleaned = text.strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    match = re.search(r"(\[\s*\{.*\}\s*\]|\{.*\})", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except Exception:
        return None


def openrouter_generate_topics(
    openrouter_key: str,
    model: str,
    seed_topics: List[Dict[str, Any]],
    per_seed: int,
    temperature: float,
    max_tokens: int,
    start_date: date,
    resolve_by: date,
    previous_topics: List[str],
    timeout_s: int = 60,
) -> List[Dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {openrouter_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "AskNewsTopicLab",
    }

    prev_snip = previous_topics[:200]
    prev_block = "\n".join([f"- {topic}" for topic in prev_snip])
    prev_tail = "" if len(previous_topics) <= 200 else f"\n(Plus {len(previous_topics) - 200} more omitted.)"

    window = format_forecast_window(start_date, resolve_by)

    output: List[Dict[str, Any]] = []
    for item in seed_topics:
        seed = item["topic"]

        prompt = f"""
You are generating FORECASTABLE TOPICS for a forecasting platform.

Forecast window:
- Start date: {start_date.isoformat()}
- Resolve-by date: {resolve_by.isoformat()}

Seed topic (from recent news):
"{seed}"

Your job:
Generate {per_seed} DISTINCT topic candidates (NOT questions yet), that can be turned into a forecast question resolving by {resolve_by.isoformat()}.

Hard constraints (resolvability emphasis):
- Each topic must be objectively resolvable by the resolve-by date (not vague).
- Resolution must be checkable in under 15 minutes using stable public sources (official announcements, central bank releases, statistics agencies, reputable wire services).
- Avoid topics that are already resolved before the start date ({start_date.isoformat()}), or that depend on obscure indicators with long publication delays.
- Avoid overly niche topics; prefer broad, well-covered events with clear verification.
- Prefer “Goldilocks” uncertainty: not near-certain and not near-impossible within the window.

Avoid being too close to previous topics (do NOT paraphrase them):
{prev_block}{prev_tail}

Output format:
Return ONLY valid JSON, exactly:
[
  {{"topic":"...","forecast_category":"...","resolvability_hint":"..."}},
  ...
]

forecast_category must be one of:
- Macro/Monetary policy
- Macro/Inflation
- Macro/FX
- Macro/Growth & activity
- Macro/Fiscal & public finance
- Finance/Banking & credit
- Markets/Assets & commodities
- Other/General

resolvability_hint: a short note (one sentence) indicating what kind of public source would resolve it.
No extra keys, no commentary.
""".strip()

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You output strict JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout_s)
        response.raise_for_status()
        data = response.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""

        parsed = _extract_json(content)
        if not isinstance(parsed, list):
            continue

        for obj in parsed:
            if not isinstance(obj, dict):
                continue
            topic = normalize_space(obj.get("topic", ""))
            if not topic:
                continue
            output.append(
                {
                    "topic": topic,
                    "forecast_category": normalize_space(obj.get("forecast_category", "")) or "Other/General",
                    "resolvability_hint": normalize_space(obj.get("resolvability_hint", "")),
                    "llm_model": model,
                    "seed_topic": seed,
                    "forecast_window": window,
                }
            )
    return output

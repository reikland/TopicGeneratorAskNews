import csv
import io
import re
from datetime import date
from typing import Dict, Iterable, List


def normalize_space(text: str) -> str:
    cleaned = (text or "").strip()
    return re.sub(r"\s+", " ", cleaned)


def dedupe_key(text: str) -> str:
    cleaned = normalize_space(text).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def dedupe_list(items: Iterable[str]) -> List[str]:
    output: List[str] = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def parse_models(text: str) -> List[str]:
    lines = [normalize_space(line) for line in (text or "").splitlines()]
    models = [line for line in lines if line and not line.startswith("#")]
    return dedupe_list(models)


def format_forecast_window(start_date: date, resolve_by: date) -> str:
    return f"{start_date.isoformat()} to {resolve_by.isoformat()}"


CSV_COLUMNS = [
    "topic",
    "forecast_category",
    "resolvability_hint",
    "forecast_window",
    "prev_sim_max",
    "cluster_id",
    "llm_model",
    "seed_topic",
    "source_title",
    "source_url",
    "source_domain",
    "country",
    "asknews_classification",
    "asknews_article_id",
    "asknews_page_rank",
    "rand_id",
    "review_bucket",
    "run_seed",
    "generated_at_utc",
]


def to_csv_bytes(rows: List[Dict[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})
    return buffer.getvalue().encode("utf-8")

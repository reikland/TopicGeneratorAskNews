from datetime import datetime, timezone
from typing import Dict, List, Tuple

from clustering import apply_faker_randomization
from previous_topics import max_similarity_to_previous, parse_previous_topics, parse_previous_topics_csv
from utils import CSV_COLUMNS, dedupe_key


def load_previous_topics(prev_upload, prev_text: str) -> List[str]:
    prev_list: List[str] = []
    prev_list.extend(parse_previous_topics_csv(prev_upload))
    prev_list.extend(parse_previous_topics(prev_text))

    output = []
    seen = set()
    for item in prev_list:
        key = dedupe_key(item)
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def attach_seed_provenance(merged: List[Dict[str, object]], seed_topics: List[Dict[str, object]]) -> None:
    seed_map = {item["topic"]: item for item in seed_topics}
    for item in merged:
        seed_topic = seed_map.get(item.get("seed_topic", ""))
        if seed_topic:
            item.update(
                {
                    "source_title": seed_topic.get("source_title", ""),
                    "source_url": seed_topic.get("source_url", ""),
                    "source_domain": seed_topic.get("source_domain", ""),
                    "country": seed_topic.get("country", ""),
                    "asknews_classification": seed_topic.get("asknews_classification", ""),
                    "asknews_article_id": seed_topic.get("asknews_article_id", ""),
                    "asknews_page_rank": seed_topic.get("asknews_page_rank", ""),
                }
            )
        else:
            item.update(
                {
                    "source_title": "",
                    "source_url": "",
                    "source_domain": "",
                    "country": "",
                    "asknews_classification": "",
                    "asknews_article_id": "",
                    "asknews_page_rank": "",
                }
            )


def filter_vs_previous(
    merged: List[Dict[str, object]], previous_topics: List[str], threshold: float
) -> Tuple[List[Dict[str, object]], int]:
    if not previous_topics:
        for item in merged:
            item["prev_sim_max"] = 0.0
        return merged, 0

    candidate_texts = [item["topic"] for item in merged]
    sims = max_similarity_to_previous(candidate_texts, previous_topics)
    for item, sim in zip(merged, sims):
        item["prev_sim_max"] = float(sim)
    before = len(merged)
    merged = [item for item in merged if float(item.get("prev_sim_max", 0.0)) < threshold]
    return merged, before - len(merged)


def apply_randomization(
    selected: List[Dict[str, object]], seed: int, use_faker: bool, bucket_str: str
) -> List[Dict[str, object]]:
    if use_faker:
        buckets = [part.strip() for part in (bucket_str or "").split(",") if part.strip()]
        return apply_faker_randomization(selected, seed=seed, buckets=buckets)

    for item in selected:
        item.setdefault("run_seed", int(seed))
        item.setdefault("review_bucket", "")
        item.setdefault("rand_id", "")
    return selected


def finalize_export(selected: List[Dict[str, object]]) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for item in selected:
        item["generated_at_utc"] = ts
        for col in CSV_COLUMNS:
            item.setdefault(col, "")
    return ts

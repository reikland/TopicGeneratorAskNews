import random
from typing import Dict, List, Tuple

from faker import Faker
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def cluster_topics(items: List[Dict[str, str]], n_clusters: int, seed: int) -> List[int]:
    if not items:
        return []

    texts = [
        f'{item.get("forecast_category", "")} :: {item.get("topic", "")} :: '
        f'{item.get("resolvability_hint", "")}'
        for item in items
    ]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.98)
    matrix = vec.fit_transform(texts)

    k = max(1, min(int(n_clusters), len(items)))
    if k == 1:
        return [0] * len(items)

    km = KMeans(n_clusters=k, random_state=int(seed), n_init="auto")
    labels = km.fit_predict(matrix)
    return list(map(int, labels))


def diversify_select(
    items: List[Dict[str, str]],
    labels: List[int],
    k_total: int,
    seed: int,
    top_m_per_cluster: int = 12,
) -> List[Dict[str, str]]:
    if not items:
        return []

    rng = random.Random(int(seed))
    by_cluster: Dict[int, List[Dict[str, str]]] = {}
    for item, lab in zip(items, labels):
        item_copy = dict(item)
        item_copy["cluster_id"] = int(lab)
        by_cluster.setdefault(int(lab), []).append(item_copy)

    def score_key(candidate: Dict[str, str]) -> Tuple:
        page_rank = candidate.get("asknews_page_rank")
        try:
            pr_val = float(page_rank) if page_rank != "" else 1e18
        except Exception:
            pr_val = 1e18
        prev_sim = float(candidate.get("prev_sim_max", 0.0) or 0.0)
        return (pr_val, prev_sim, len(candidate.get("topic", "")))

    clusters = list(by_cluster.keys())
    rng.shuffle(clusters)
    for cluster_id in clusters:
        by_cluster[cluster_id].sort(key=score_key)

    selected: List[Dict[str, str]] = []
    i = 0
    while len(selected) < k_total and clusters:
        cluster_id = clusters[i % len(clusters)]
        pool = by_cluster[cluster_id][: max(1, int(top_m_per_cluster))]
        if not pool:
            clusters.remove(cluster_id)
            continue
        pick = pool[rng.randrange(len(pool))]
        selected.append(pick)
        by_cluster[cluster_id].remove(pick)
        i += 1

    rng.shuffle(selected)
    return selected


def apply_faker_randomization(
    items: List[Dict[str, str]], seed: int, buckets: List[str]
) -> List[Dict[str, str]]:
    rng = random.Random(int(seed))
    faker = Faker()
    faker.seed_instance(int(seed))

    for item in items:
        item["run_seed"] = int(seed)
        item["review_bucket"] = rng.choice(buckets) if buckets else "A"
        item["rand_id"] = faker.uuid4()
    return items

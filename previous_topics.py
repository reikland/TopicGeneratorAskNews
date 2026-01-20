import re
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import dedupe_key, normalize_space


def parse_previous_topics(text: str) -> List[str]:
    lines = []
    for raw in (text or "").splitlines():
        cleaned = normalize_space(raw)
        if not cleaned:
            continue
        cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned).strip()
        if cleaned:
            lines.append(cleaned)

    output, seen = [], set()
    for item in lines:
        key = dedupe_key(item)
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def parse_previous_topics_csv(uploaded) -> List[str]:
    if uploaded is None:
        return []
    try:
        df = pd.read_csv(uploaded)
    except Exception:
        try:
            uploaded.seek(0)
            df = pd.read_excel(uploaded)
        except Exception:
            return []

    col = "topic" if "topic" in df.columns else (df.columns[0] if len(df.columns) else None)
    if col is None:
        return []
    vals = [normalize_space(str(value)) for value in df[col].tolist()]
    vals = [value for value in vals if value]

    output, seen = [], set()
    for item in vals:
        key = dedupe_key(item)
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def max_similarity_to_previous(candidates: List[str], previous: List[str]) -> List[float]:
    if not candidates:
        return []
    if not previous:
        return [0.0] * len(candidates)

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.98)
    matrix = vec.fit_transform(previous + candidates)
    prev_matrix = matrix[: len(previous)]
    cand_matrix = matrix[len(previous) :]
    sims = cosine_similarity(cand_matrix, prev_matrix)
    return [float(sims[i].max()) if sims.shape[1] else 0.0 for i in range(sims.shape[0])]

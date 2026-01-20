from typing import Dict, List

import pandas as pd
import streamlit as st

from asknews import asknews_fetch_articles, build_seed_topics
from clustering import cluster_topics, diversify_select
from openrouter_client import openrouter_generate_topics
from pipeline_helpers import (
    apply_randomization,
    attach_seed_provenance,
    filter_vs_previous,
    finalize_export,
    load_previous_topics,
)
from utils import CSV_COLUMNS, dedupe_key, parse_models, to_csv_bytes


def _err(msg: str) -> None:
    st.error(msg)
    st.stop()


def run_pipeline(config: Dict[str, object]) -> None:
    asknews_key = str(config["asknews_key"] or "").strip()
    openrouter_key = str(config["openrouter_key"] or "").strip()
    start_date = config["start_date"]
    resolve_by = config["resolve_by"]

    if not asknews_key:
        _err("Missing AskNews API key.")
    if not openrouter_key:
        _err("Missing OpenRouter API key.")
    if resolve_by <= start_date:
        _err("Resolve-by date must be after start date.")

    models = parse_models(str(config["models_text"] or ""))
    if not models:
        _err("Provide at least one OpenRouter model (one per line).")

    previous_topics = load_previous_topics(config["prev_upload"], str(config["prev_text"] or ""))

    st.subheader("0) Previous topics")
    st.write(f"Loaded previous topics: **{len(previous_topics)}**")
    if previous_topics:
        st.dataframe(pd.DataFrame({"topic": previous_topics[:300]}), use_container_width=True)

    with st.status("Fetching AskNews articles…", expanded=False) as status:
        try:
            articles = asknews_fetch_articles(
                asknews_api_key=asknews_key,
                query=str(config["query"]).strip(),
                n_articles=int(config["n_articles"]),
                categories=list(config["categories"]),
                languages=list(config["languages"]),
                method=str(config["method"]),
                strategy=str(config["strategy"]),
                historical=bool(config["historical"]),
                days_back=int(config["days_back"]),
            )
            status.update(label=f"Fetched {len(articles)} articles.", state="complete")
        except Exception as exc:
            status.update(label="AskNews fetch failed.", state="error")
            _err(f"AskNews error: {exc}")

    seed_topics = build_seed_topics(articles, k=int(config["seed_k"]))
    st.subheader("1) Seed topics (AskNews → minimum topics)")
    st.write(f"Deduped seed topics: **{len(seed_topics)}**")
    st.dataframe(pd.DataFrame(seed_topics), use_container_width=True)

    st.subheader("2) LLM topic generation (OpenRouter)")
    generated: List[Dict[str, object]] = []
    progress = st.progress(0)
    for i, model in enumerate(models, 1):
        with st.expander(f"Model: {model}", expanded=False):
            try:
                outputs = openrouter_generate_topics(
                    openrouter_key=openrouter_key,
                    model=model,
                    seed_topics=seed_topics,
                    per_seed=int(config["per_seed"]),
                    temperature=float(config["temperature"]),
                    max_tokens=int(config["max_tokens"]),
                    start_date=start_date,
                    resolve_by=resolve_by,
                    previous_topics=previous_topics,
                )
            except Exception as exc:
                st.warning(f"LLM call failed for {model}: {exc}")
                outputs = []

            st.write(f"Generated: **{len(outputs)}** topics")
            if outputs:
                st.dataframe(pd.DataFrame(outputs)[:200], use_container_width=True)
            generated.extend(outputs)
        progress.progress(i / len(models))

    st.subheader("3) Merge & dedupe generated topics")
    merged: List[Dict[str, object]] = []
    seen = set()
    for item in generated:
        key = dedupe_key(str(item.get("topic", "")))
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)
    st.write(f"After dedupe: **{len(merged)}** topics")
    if not merged:
        _err("No topics generated (after dedupe). Try fewer seeds, different model, or higher max_tokens.")

    attach_seed_provenance(merged, seed_topics)

    threshold = float(config["sim_threshold"])
    merged, removed = filter_vs_previous(merged, previous_topics, threshold)
    if previous_topics:
        st.subheader("4) Filter vs previous topics")
        st.write(
            f"Filtered out **{removed}** topics with similarity ≥ {threshold:.2f}. "
            f"Remaining: **{len(merged)}**"
        )
        if not merged:
            _err(
                "All topics were filtered as too close to previous topics. "
                "Lower the threshold, reduce previous topics, or broaden your query."
            )

    st.dataframe(pd.DataFrame(merged)[:300], use_container_width=True)

    st.subheader("5) Clustering")
    labels = cluster_topics(merged, n_clusters=int(config["n_clusters"]), seed=int(config["seed"]))
    for item, lab in zip(merged, labels):
        item["cluster_id"] = int(lab)

    df_all = pd.DataFrame(merged)
    cluster_df = (
        df_all["cluster_id"]
        .value_counts()
        .rename_axis("cluster_id")
        .reset_index(name="count")
        .sort_values("cluster_id")
    )
    st.write("Cluster distribution:")
    st.dataframe(cluster_df, use_container_width=True)

    st.subheader("6) Selection (diversified)")
    selected = diversify_select(
        merged,
        labels,
        k_total=int(config["k_total"]),
        seed=int(config["seed"]),
        top_m_per_cluster=int(config["top_m"]),
    )
    st.write(f"Selected: **{len(selected)}** topics")

    selected = apply_randomization(
        selected,
        seed=int(config["seed"]),
        use_faker=bool(config["use_faker"]),
        bucket_str=str(config["bucket_str"] or ""),
    )

    ts = finalize_export(selected)

    df_sel = pd.DataFrame(selected)[CSV_COLUMNS]
    st.dataframe(df_sel, use_container_width=True)

    st.subheader("7) Export CSV")
    csv_bytes = to_csv_bytes(selected)
    fname = f"topics_{ts.replace(':', '').replace('-', '')}_k{len(selected)}.csv"
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name=fname,
        mime="text/csv",
        use_container_width=True,
    )

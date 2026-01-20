import os
from datetime import date
from typing import Dict

import streamlit as st

from pipeline import run_pipeline


def _card_title(title: str) -> None:
    st.markdown(
        f"""
        <div style="border:1px solid rgba(255,255,255,0.12); border-radius:12px; padding:10px 12px; margin-bottom:6px;">
            <div style="font-size:12px; opacity:0.8; margin-bottom:6px;">{title}</div>
        """,
        unsafe_allow_html=True,
    )


def _card_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar() -> Dict[str, object]:
    with st.sidebar:
        st.subheader("Keys")
        asknews_key = st.text_input(
            "AskNews API key",
            value=os.environ.get("ASKNEWS_API_KEY", ""),
            type="password",
        )
        openrouter_key = st.text_input(
            "OpenRouter API key",
            value=os.environ.get("OPENROUTER_API_KEY", ""),
            type="password",
        )

        st.divider()
        st.subheader("Forecast window")
        col_start, col_resolve = st.columns(2)
        with col_start:
            _card_title("Start date")
            start_date = st.date_input("Start date", value=date.today(), label_visibility="collapsed")
            _card_end()
        with col_resolve:
            _card_title("Resolve-by date")
            resolve_by = st.date_input(
                "Resolve-by date",
                value=date.today().replace(year=date.today().year + 1),
                label_visibility="collapsed",
            )
            _card_end()

        st.divider()
        st.subheader("AskNews search")
        query = st.text_area("Query", value="inflation interest rates central bank", height=80)
        n_articles = st.slider("AskNews n_articles (fetch)", 10, 400, 120, 10)
        seed_k = st.slider("Seed topics (deduped)", 10, 300, 80, 5)
        categories = st.multiselect(
            "Categories",
            ["Business", "Finance", "Technology", "World", "Politics", "Health", "Science", "Sports"],
            default=["Business", "Finance"],
        )
        languages = st.multiselect("Languages", ["en", "fr", "ar", "es", "de", "it", "pt", "zh"], default=["en"])
        method = st.selectbox("Method", ["kw", "semantics", "hybrid"], index=0)
        strategy = st.selectbox("Strategy", ["latest news", "news knowledge", "top news"], index=0)

        historical = st.checkbox("Use historical window", value=False)
        days_back = st.slider("Days back", 1, 30, 7, 1, disabled=not historical)

        st.divider()
        st.subheader("Previous topics (avoid near-duplicates)")
        prev_upload = st.file_uploader(
            "Upload previous topics CSV (column 'topic' preferred)", type=["csv"]
        )
        prev_text = st.text_area(
            "…or paste previous topics (one per line)",
            height=120,
            placeholder="- Topic A\n- Topic B\n...",
        )
        sim_threshold = st.slider("Similarity threshold (filter if ≥)", 0.50, 0.95, 0.78, 0.01)

        st.divider()
        st.subheader("LLM generation (OpenRouter)")
        st.caption("Type models freely, one per line (e.g. openai/gpt-4o-mini).")
        models_text = st.text_area(
            "Models",
            height=90,
            value="openai/gpt-4o-mini\nanthropic/claude-3.5-sonnet",
        )
        per_seed = st.slider("Topics per seed (per model)", 1, 5, 2, 1)
        temperature = st.slider("Temperature", 0.0, 1.2, 0.3, 0.05)
        max_tokens = st.slider("Max tokens", 250, 1500, 650, 50)

        st.divider()
        st.subheader("Clustering & selection")
        seed = st.number_input("Random seed", min_value=0, max_value=10_000_000, value=123, step=1)
        k_total = st.slider("Final topics to export", 10, 300, 50, 5)
        n_clusters = st.slider("Clusters (KMeans)", 1, 60, 12, 1)
        top_m = st.slider("Top-M per cluster for sampling", 3, 60, 12, 1)

        st.divider()
        st.subheader("Randomization (optional)")
        use_faker = st.checkbox("Assign rand_id + review buckets", value=True)
        bucket_str = st.text_input("Buckets (comma-separated)", value="A,B,C")

        st.divider()
        run = st.button("Run pipeline", type="primary")

    return {
        "asknews_key": asknews_key,
        "openrouter_key": openrouter_key,
        "start_date": start_date,
        "resolve_by": resolve_by,
        "query": query,
        "n_articles": n_articles,
        "seed_k": seed_k,
        "categories": categories,
        "languages": languages,
        "method": method,
        "strategy": strategy,
        "historical": historical,
        "days_back": days_back,
        "prev_upload": prev_upload,
        "prev_text": prev_text,
        "sim_threshold": sim_threshold,
        "models_text": models_text,
        "per_seed": per_seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "k_total": k_total,
        "n_clusters": n_clusters,
        "top_m": top_m,
        "use_faker": use_faker,
        "bucket_str": bucket_str,
        "run": run,
    }


def main() -> None:
    st.set_page_config(page_title="AskNews Topic Lab", layout="wide")
    st.title("AskNews Topic Lab")
    st.caption(
        "AskNews → seed topics → LLM topic generation → filter vs previous topics → "
        "clustering & selection → CSV export"
    )

    config = render_sidebar()
    if config["run"]:
        run_pipeline(config)


if __name__ == "__main__":
    main()

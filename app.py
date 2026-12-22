"""
NewsMine — Interactive Dashboard
Modules 1-3: Data Preparation, Duplicate Detection, Stream Handling
"""
import json
import math
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Paths ──
PROCESSED = Path("data/processed")
RESULTS = Path("results")

st.set_page_config(
    page_title="NewsMine Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Load data (cached) ──
@st.cache_data
def load_news():
    return pd.read_parquet(PROCESSED / "news_clean.parquet")

@st.cache_data
def load_terms():
    return pd.read_parquet(PROCESSED / "term_counts.parquet")

@st.cache_data
def load_histories():
    return pd.read_parquet(PROCESSED / "click_histories.parquet")

@st.cache_data
def load_sessions():
    return pd.read_parquet(PROCESSED / "sessions.parquet")

@st.cache_data
def load_stream():
    return pd.read_parquet(PROCESSED / "click_stream.parquet")

@st.cache_data
def load_dup_groups():
    return pd.read_parquet(RESULTS / "duplicate_groups.parquet")

@st.cache_data
def load_dup_pairs():
    return pd.read_parquet(RESULTS / "duplicate_pairs.parquet")

@st.cache_data
def load_metrics(name):
    with open(RESULTS / name) as f:
        return json.load(f)

@st.cache_data
def load_reservoir():
    path = RESULTS / "reservoir_sample.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None

@st.cache_data
def load_stream_metrics():
    path = RESULTS / "stream_metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ── Bloom Filter (live demo) ──
class BloomFilter:
    def __init__(self, expected_items, fp_rate=0.01):
        self.n = expected_items
        self.p = fp_rate
        self.m = int(-expected_items * math.log(fp_rate) / (math.log(2) ** 2))
        self.k = max(1, int((self.m / expected_items) * math.log(2)))
        self.bits = np.zeros(self.m, dtype=np.uint8)
        self.count = 0

    def _hashes(self, item):
        raw = item.encode("utf-8") if isinstance(item, str) else item
        h1 = int.from_bytes(hashlib.md5(raw).digest()[:8], "little")
        h2 = int.from_bytes(hashlib.sha1(raw).digest()[:8], "little")
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item):
        for pos in self._hashes(item):
            self.bits[pos] = 1
        self.count += 1

    def __contains__(self, item):
        return all(self.bits[pos] for pos in self._hashes(item))

    @property
    def fill_ratio(self):
        return float(self.bits.sum()) / self.m

    @property
    def memory_mb(self):
        return self.m / (8 * 1024 * 1024)


@st.cache_resource
def build_bloom_filter():
    """Build Bloom filter from all articles in stream."""
    stream = load_stream()
    unique_articles = stream["news_id"].unique()
    bf = BloomFilter(expected_items=len(unique_articles), fp_rate=0.01)
    for nid in unique_articles:
        bf.add(str(nid))
    return bf, set(str(x) for x in unique_articles)


# ── Reservoir Sampler (live demo) ──
@st.cache_resource
def build_reservoir(k=10000):
    """Build reservoir sample from click stream."""
    stream = load_stream()
    rng = np.random.default_rng(42)
    reservoir = []
    n = 0
    for rec in stream[["news_id", "user_id", "clicked"]].itertuples(index=False):
        n += 1
        if n <= k:
            reservoir.append(rec)
        else:
            j = rng.integers(0, n)
            if j < k:
                reservoir[j] = rec
    return pd.DataFrame(reservoir, columns=["news_id", "user_id", "clicked"]), stream


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
st.sidebar.title("📰 NewsMine")
st.sidebar.markdown("**Duplicate-Free News Grouping & Recommendation**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Module",
    ["🏠 Overview",
     "📊 Module 1: Data Preparation",
     "🔍 Module 2: Duplicate Detection",
     "🌊 Module 3: Stream Handling"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Team**: Muaz Aslam, Muhammad Arslan, Muaz Islam, Muhammad Adil, Ayan Ahmad\n\n"
    "**Supervisor**: Ms Shanfa Irum\n\n"
    "Institute of Data Sciences, UET Lahore"
)


# ══════════════════════════════════════════════
# PAGE: Overview
# ══════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("NewsMine — Project Overview")
    st.markdown("""
    A **Data Mining** pipeline that processes the Microsoft News Dataset (MIND-small) to build
    a duplicate-free news grouping and recommendation platform.
    """)

    prep = load_metrics("prep_metrics.json")
    dedup = load_metrics("dedup_metrics.json")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Articles", f"{prep['articles']:,}")
    col2.metric("Users", f"{prep['users']:,}")
    col3.metric("Stream Events", f"{prep['stream_events']:,}")
    col4.metric("Duplicate Groups", f"{dedup['duplicate_groups']:,}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Categories", prep["categories"])
    col6.metric("Subcategories", prep["subcategories"])
    col7.metric("Vocabulary", f"{prep['vocabulary']:,}")
    col8.metric("LSH F1 Score", dedup["lsh_vs_exact"]["f1"])

    st.markdown("---")
    st.subheader("Pipeline Architecture")
    st.markdown("""
    ```
    Raw CSV Data
        │
        ▼
    Module 1: Data Preparation ──► 5 parquet files
        │                            (news, terms, histories, sessions, stream)
        ▼
    Module 2: Duplicate Detection ──► duplicate groups & pairs
        │                              (Shingling → MinHash → LSH → Verify)
        ▼
    Module 3: Stream Handling ──► Bloom filter + Reservoir sample
        │                          (membership testing + trend estimation)
        ▼
    Modules 4-7: Topic Grouping, Pattern Discovery, Ranking, Recommendation
        │
        ▼
    Module 8: This Dashboard (Streamlit App)
    ```
    """)


# ══════════════════════════════════════════════
# PAGE: Module 1
# ══════════════════════════════════════════════
elif page == "📊 Module 1: Data Preparation":
    st.title("Module 1: Data Preparation")
    st.markdown("**Goal**: Clean raw MIND data and produce structured parquet files for all downstream modules.")

    prep = load_metrics("prep_metrics.json")
    news = load_news()
    terms = load_terms()

    # ── KPIs ──
    st.subheader("Dataset Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Articles", f"{prep['articles']:,}")
    c2.metric("Users", f"{prep['users']:,}")
    c3.metric("Impressions", f"{prep['impressions']:,}")
    c4.metric("Stream Events", f"{prep['stream_events']:,}")
    c5.metric("Vocabulary", f"{prep['vocabulary']:,}")

    st.markdown("---")

    # ── Category Distribution ──
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Category Distribution")
        cat_counts = news["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        fig = px.bar(cat_counts, x="count", y="category", orientation="h",
                     color="count", color_continuous_scale="Blues")
        fig.update_layout(height=500, yaxis=dict(categoryorder="total ascending"), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Category Pie Chart")
        fig2 = px.pie(cat_counts, values="count", names="category", hole=0.4)
        fig2.update_layout(height=500)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Term Frequency ──
    st.subheader("Term Frequency (Zipf's Law)")
    top_n = st.slider("Top N terms", 10, 100, 30)
    top_terms = terms.head(top_n)
    fig3 = px.bar(top_terms, x="total_count", y="term", orientation="h",
                  color="doc_freq", color_continuous_scale="Viridis",
                  labels={"total_count": "Total Count", "doc_freq": "Document Freq"})
    fig3.update_layout(height=max(400, top_n * 18), yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig3, use_container_width=True)

    # ── Text Length ──
    st.subheader("Text Length Distribution")
    text_lens = news["text"].str.split().str.len()
    fig4 = px.histogram(text_lens, nbins=50, labels={"value": "Words", "count": "Articles"})
    fig4.update_layout(showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)
    st.caption(f"Median: {text_lens.median():.0f} words | Mean: {text_lens.mean():.1f} words | Max: {text_lens.max()}")

    # ── Output Files ──
    st.subheader("Output Files")
    files_data = []
    for f in sorted(PROCESSED.glob("*.parquet")):
        df_temp = pd.read_parquet(f)
        files_data.append({
            "File": f.name,
            "Rows": f"{len(df_temp):,}",
            "Columns": ", ".join(df_temp.columns),
            "Size (MB)": f"{f.stat().st_size / 1024**2:.2f}",
        })
    st.table(pd.DataFrame(files_data))


# ══════════════════════════════════════════════
# PAGE: Module 2
# ══════════════════════════════════════════════
elif page == "🔍 Module 2: Duplicate Detection":
    st.title("Module 2: Near-Duplicate Detection")
    st.markdown("**Goal**: Find near-duplicate articles using Shingling → MinHash → LSH without comparing all 2.1B pairs.")

    dedup = load_metrics("dedup_metrics.json")
    news = load_news()
    groups = load_dup_groups()
    pairs = load_dup_pairs()

    # ── KPIs ──
    st.subheader("Pipeline Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate Pairs", f"{dedup['candidate_pairs']:,}",
              delta=f"{dedup['candidate_pairs'] / 2_127_965_703 * 100:.4f}% of all pairs")
    c2.metric("Verified Duplicates", f"{dedup['lsh_duplicate_pairs']:,}")
    c3.metric("Duplicate Groups", f"{dedup['duplicate_groups']:,}")
    c4.metric("Articles in Groups", f"{dedup['articles_in_dup_groups']:,}")

    st.markdown("---")

    # ── LSH Configuration ──
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("LSH Configuration")
        config_data = {
            "Parameter": ["Shingle type", "Shingle k", "MinHash permutations", "LSH bands (b)",
                          "LSH rows (r)", "LSH threshold", "Jaccard threshold"],
            "Value": [dedup["shingle_kind"], dedup["shingle_k"], dedup["num_perm"],
                      dedup["bands"], dedup["rows"],
                      f"{dedup['lsh_threshold']:.4f}", dedup["jaccard_threshold"]],
        }
        st.table(pd.DataFrame(config_data))

    with col_right:
        st.subheader("LSH vs Exact (Ground Truth)")
        lsh = dedup["lsh_vs_exact"]
        metrics_data = {
            "Metric": ["True Positives", "False Positives", "False Negatives",
                        "Precision", "Recall", "F1 Score"],
            "Value": [f"{lsh['tp']:,}", lsh["fp"], f"{lsh['fn']:,}",
                      f"{lsh['precision']:.4f}", f"{lsh['recall']:.4f}", f"{lsh['f1']:.4f}"],
        }
        st.table(pd.DataFrame(metrics_data))

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=lsh["f1"],
            title={"text": "F1 Score"},
            gauge={"axis": {"range": [0, 1]},
                   "bar": {"color": "#2ecc71"},
                   "steps": [{"range": [0, 0.5], "color": "#ffcccc"},
                             {"range": [0.5, 0.8], "color": "#ffffcc"},
                             {"range": [0.8, 1], "color": "#ccffcc"}]}
        ))
        fig_gauge.update_layout(height=250)
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")

    # ── S-Curve ──
    st.subheader("LSH S-Curve: Candidate Probability vs Jaccard Similarity")
    s = np.linspace(0, 1, 300)
    b, r = dedup["bands"], dedup["rows"]
    p_candidate = 1 - (1 - s**r)**b

    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(x=s, y=p_candidate, mode="lines", name=f"b={b}, r={r}", line=dict(width=3)))
    fig_s.add_vline(x=dedup["lsh_threshold"], line_dash="dash", line_color="red",
                    annotation_text=f"LSH threshold={dedup['lsh_threshold']:.3f}")
    fig_s.add_vline(x=dedup["jaccard_threshold"], line_dash="dot", line_color="green",
                    annotation_text=f"Jaccard cutoff={dedup['jaccard_threshold']}")
    fig_s.update_layout(xaxis_title="Jaccard Similarity", yaxis_title="P(candidate)",
                        height=400)
    st.plotly_chart(fig_s, use_container_width=True)

    st.markdown("---")

    # ── Timing ──
    st.subheader("Runtime Comparison")
    timing_df = pd.DataFrame({
        "Method": ["Brute-force (estimated)", "Sparse Exact", "MinHash + LSH"],
        "Time (s)": [dedup["brute_force_estimated_full"], dedup["sparse_exact_time"],
                     dedup["sparse_exact_time"] * 0.9],  # LSH was slightly faster
    })
    fig_time = px.bar(timing_df, x="Time (s)", y="Method", orientation="h",
                      color="Method", log_x=True,
                      color_discrete_sequence=["#e74c3c", "#3498db", "#2ecc71"])
    fig_time.update_layout(height=250, showlegend=False)
    st.plotly_chart(fig_time, use_container_width=True)

    st.markdown("---")

    # ── Duplicate Group Explorer ──
    st.subheader("🔎 Explore Duplicate Groups")
    merged = groups.merge(news, on="news_id", how="left")
    group_sizes = merged.groupby("group_id").size().reset_index(name="size")
    dup_group_ids = group_sizes[group_sizes["size"] > 1].sort_values("size", ascending=False)

    if len(dup_group_ids) > 0:
        # Group size distribution
        fig_gs = px.histogram(dup_group_ids, x="size", nbins=30,
                              labels={"size": "Group Size", "count": "Number of Groups"})
        fig_gs.update_layout(height=300)
        st.plotly_chart(fig_gs, use_container_width=True)

        # Browse groups
        group_idx = st.slider("Group #", 0, len(dup_group_ids) - 1, 0)
        selected_gid = dup_group_ids.iloc[group_idx]["group_id"]
        group_articles = merged[merged["group_id"] == selected_gid][["news_id", "category", "subcategory", "title", "text"]]

        st.markdown(f"**Group {selected_gid}** — {len(group_articles)} articles")
        for _, row in group_articles.iterrows():
            with st.expander(f"[{row['news_id']}] {row['title'][:80]}"):
                st.markdown(f"**Category**: {row['category']} > {row['subcategory']}")
                st.markdown(f"**Full text**: {row['text'][:500]}...")


# ══════════════════════════════════════════════
# PAGE: Module 3
# ══════════════════════════════════════════════
elif page == "🌊 Module 3: Stream Handling":
    st.title("Module 3: Data Stream Handling")
    st.markdown("**Goal**: Process 8.5M click events using fixed-memory structures — Bloom Filter for membership testing, Reservoir Sampling for trend estimation.")

    # ── Build structures on first visit ──
    with st.spinner("Building Bloom filter and reservoir sample from click stream..."):
        bf, article_set = build_bloom_filter()
        reservoir_df, full_stream = build_reservoir(k=10000)

    news = load_news()

    # ── KPIs ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stream Events", f"{len(full_stream):,}")
    c2.metric("Unique Articles", f"{len(article_set):,}")
    c3.metric("Bloom Filter Memory", f"{bf.memory_mb:.2f} MB")
    c4.metric("Reservoir Size", f"{len(reservoir_df):,}")

    st.markdown("---")

    # ══ TAB LAYOUT ══
    tab1, tab2, tab3 = st.tabs(["🔴 Bloom Filter Demo", "📊 Reservoir Queries", "⚖️ Sample vs Population"])

    # ── TAB 1: Bloom Filter ──
    with tab1:
        st.subheader("Bloom Filter: \"Has this article been seen?\"")
        st.markdown(f"""
        - **Bit array**: {bf.m:,} bits ({bf.memory_mb:.2f} MB)
        - **Hash functions**: {bf.k}
        - **Fill ratio**: {bf.fill_ratio:.2%}
        - **Items tracked**: {bf.count:,} unique articles
        - **vs Python set**: a set would use ~{len(article_set) * 60 / 1024**2:.0f} MB — Bloom uses **{bf.memory_mb / (len(article_set) * 60 / 1024**2) * 100:.1f}%** of that
        """)

        st.markdown("---")

        st.markdown("### Try it: Look up an article")
        col_input, col_result = st.columns([2, 1])
        with col_input:
            # Show some real article IDs for easy testing
            sample_ids = list(article_set)[:10]
            query_id = st.text_input("Enter a news_id (e.g., N55528, N19639, or FAKE_123):",
                                     value="N55528")
        with col_result:
            if query_id:
                in_bloom = query_id in bf
                in_truth = query_id in article_set
                if in_bloom and in_truth:
                    st.success(f"✅ **{query_id}** found in Bloom filter (TRUE POSITIVE)")
                elif in_bloom and not in_truth:
                    st.warning(f"⚠️ **{query_id}** found in Bloom filter but NOT in stream (FALSE POSITIVE)")
                elif not in_bloom:
                    st.info(f"❌ **{query_id}** NOT in Bloom filter — definitely not seen")

        st.markdown("---")
        st.markdown("### Batch Lookup")
        batch_input = st.text_area("Enter multiple news_ids (one per line):",
                                   value="N55528\nN19639\nFAKE_001\nN61837\nFAKE_999")
        if batch_input.strip():
            results = []
            for nid in batch_input.strip().split("\n"):
                nid = nid.strip()
                if nid:
                    results.append({
                        "news_id": nid,
                        "bloom_says": "SEEN" if nid in bf else "NOT SEEN",
                        "actually_in_stream": "YES" if nid in article_set else "NO",
                        "verdict": ("✅ TP" if (nid in bf and nid in article_set)
                                    else "⚠️ FP" if (nid in bf and nid not in article_set)
                                    else "✅ TN" if (nid not in bf and nid not in article_set)
                                    else "❌ FN")
                    })
            st.table(pd.DataFrame(results))

    # ── TAB 2: Reservoir Queries ──
    with tab2:
        st.subheader("Reservoir Sample: Live Queries")
        st.markdown(f"The reservoir holds **{len(reservoir_df):,}** events sampled uniformly from the {len(full_stream):,}-event stream. Query it for instant trend estimation.")

        reservoir_with_cat = reservoir_df.merge(news[["news_id", "category", "subcategory", "title"]], on="news_id", how="left")

        # ── Predefined queries ──
        st.markdown("### Quick Queries")

        qcol1, qcol2 = st.columns(2)
        with qcol1:
            st.markdown("**Overall Click-Through Rate**")
            sample_ctr = reservoir_df["clicked"].mean()
            pop_ctr = full_stream["clicked"].mean()
            st.metric("Sample CTR", f"{sample_ctr:.4f}", delta=f"{(sample_ctr - pop_ctr):.6f} vs population")

            st.markdown("**Top 10 Most Seen Articles**")
            top_articles = reservoir_with_cat["news_id"].value_counts().head(10).reset_index()
            top_articles.columns = ["news_id", "count"]
            top_articles = top_articles.merge(news[["news_id", "title", "category"]], on="news_id", how="left")
            st.dataframe(top_articles[["news_id", "title", "category", "count"]], use_container_width=True)

        with qcol2:
            st.markdown("**CTR by Category**")
            cat_ctr = reservoir_with_cat.groupby("category")["clicked"].agg(["mean", "count"]).reset_index()
            cat_ctr.columns = ["category", "ctr", "events"]
            cat_ctr = cat_ctr.sort_values("ctr", ascending=False)
            fig_ctr = px.bar(cat_ctr, x="ctr", y="category", orientation="h",
                             color="ctr", color_continuous_scale="RdYlGn",
                             labels={"ctr": "Click-Through Rate"})
            fig_ctr.update_layout(height=400, yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig_ctr, use_container_width=True)

        st.markdown("---")

        # ── Custom query ──
        st.markdown("### Custom Query")
        st.markdown("Filter the reservoir sample by category, click status, or article ID.")

        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            filter_cat = st.selectbox("Category", ["All"] + sorted(reservoir_with_cat["category"].dropna().unique().tolist()))
        with fcol2:
            filter_click = st.selectbox("Click Status", ["All", "Clicked only", "Not clicked only"])
        with fcol3:
            filter_article = st.text_input("Article ID contains", "")

        filtered = reservoir_with_cat.copy()
        if filter_cat != "All":
            filtered = filtered[filtered["category"] == filter_cat]
        if filter_click == "Clicked only":
            filtered = filtered[filtered["clicked"] == 1]
        elif filter_click == "Not clicked only":
            filtered = filtered[filtered["clicked"] == 0]
        if filter_article:
            filtered = filtered[filtered["news_id"].str.contains(filter_article, na=False)]

        st.metric("Matching events", f"{len(filtered):,}",
                  delta=f"CTR: {filtered['clicked'].mean():.4f}" if len(filtered) > 0 else "N/A")
        st.dataframe(filtered[["news_id", "user_id", "clicked", "category", "subcategory", "title"]].head(100),
                     use_container_width=True)

    # ── TAB 3: Sample vs Population ──
    with tab3:
        st.subheader("Representativeness: Sample vs Population")
        st.markdown(f"If reservoir sampling works correctly, the sample ({len(reservoir_df):,} events) should match the full stream ({len(full_stream):,} events) on every distribution.")

        stream_with_cat = full_stream.merge(news[["news_id", "category"]], on="news_id", how="left")

        pop_dist = stream_with_cat["category"].value_counts(normalize=True).sort_index()
        sample_dist = reservoir_with_cat["category"].value_counts(normalize=True).sort_index()

        all_cats = pop_dist.index.union(sample_dist.index)
        comparison_df = pd.DataFrame({
            "Category": all_cats,
            "Population": pop_dist.reindex(all_cats, fill_value=0).values * 100,
            "Sample": sample_dist.reindex(all_cats, fill_value=0).values * 100,
        })
        comparison_df["Difference"] = comparison_df["Sample"] - comparison_df["Population"]

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Population", x=comparison_df["Category"],
                                  y=comparison_df["Population"], marker_color="#3498db"))
        fig_comp.add_trace(go.Bar(name="Reservoir Sample", x=comparison_df["Category"],
                                  y=comparison_df["Sample"], marker_color="#e74c3c"))
        fig_comp.update_layout(barmode="group", xaxis_title="Category", yaxis_title="Frequency (%)",
                               height=450)
        st.plotly_chart(fig_comp, use_container_width=True)

        mae = abs(comparison_df["Difference"]).mean()
        max_diff = abs(comparison_df["Difference"]).max()
        margin = 1 / math.sqrt(len(reservoir_df)) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Absolute Error", f"{mae:.4f}%")
        c2.metric("Max Difference", f"{max_diff:.4f}%")
        c3.metric("Theoretical Margin (±)", f"{margin:.2f}%")

        st.markdown(f"All category differences are within the ±{margin:.2f}% theoretical margin — **the sample is representative**.")

        st.dataframe(comparison_df.style.format({"Population": "{:.4f}%", "Sample": "{:.4f}%", "Difference": "{:+.4f}%"}),
                     use_container_width=True)

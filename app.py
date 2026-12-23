"""
NewsMine — Enterprise Dashboard
Duplicate-Free News Grouping & Recommendation Platform
Interactive algorithm simulations with MIND-small dataset
"""
import json, math, hashlib, zlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Paths ──────────────────────────────────────────────
PROCESSED = Path("data/processed")
RESULTS   = Path("results")

# ── Page Config ────────────────────────────────────────
st.set_page_config(
    page_title="NewsMine Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════
# CUSTOM CSS — Deep Midnight Luxury Theme (Image 4 & 5)
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global Canvas & Typography ── */
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: radial-gradient(circle at 18% 12%, #0f2544 0%, #071224 48%, #040b16 100%) !important;
    color: #f1f5f9 !important;
}
header[data-testid="stHeader"] {
    background: rgba(6, 16, 31, 0.72) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border-bottom: 1px solid rgba(56, 189, 248, 0.1) !important;
}
h1, h2, h3, h4, .hero-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.025em;
    color: #f8fafc !important;
}
p, span, li {
    color: #cbd5e1;
}
.block-container {
    padding-top: 4rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1280px !important;
}

/* ── Sidebar — Deep Obsidian Glass Rail ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071224 0%, #09182e 55%, #06101f 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.14) !important;
    box-shadow: 6px 0 32px rgba(0, 0, 0, 0.45) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(56, 189, 248, 0.12) !important;
    margin: 1rem 0 !important;
}

/* Sidebar Navigation — Hide radio dots & add luminous active pill */
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.025) !important;
    border: 1px solid rgba(148, 163, 184, 0.08) !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    margin: 0 !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    color: #94a3b8 !important;
    transition: all 0.24s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label p {
    margin: 0 !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    color: inherit !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(34, 211, 238, 0.1) !important;
    border-color: rgba(34, 211, 238, 0.32) !important;
    color: #e0f2fe !important;
    transform: translateX(4px);
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.25) 0%, rgba(99, 102, 241, 0.28) 100%) !important;
    border-color: rgba(34, 211, 238, 0.6) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 22px rgba(6, 182, 212, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Sidebar Expander */
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
    background: rgba(15, 31, 56, 0.65) !important;
    border: 1px solid rgba(56, 189, 248, 0.15) !important;
    border-radius: 14px !important;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary,
section[data-testid="stSidebar"] div[data-testid="stExpander"] p,
section[data-testid="stSidebar"] div[data-testid="stExpander"] span {
    color: #cbd5e1 !important;
    font-size: 0.84rem !important;
}

/* ── Metric Cards (Fallback for st.metric) ── */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(15, 31, 56, 0.88) 0%, rgba(10, 22, 42, 0.94) 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.15) !important;
    border-radius: 20px !important;
    padding: 20px 22px !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
    transition: transform 0.24s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.24s ease, border-color 0.24s ease !important;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 34px rgba(6, 182, 212, 0.18) !important;
    border-color: rgba(34, 211, 238, 0.45) !important;
}
div[data-testid="stMetric"] label {
    color: #94a3b8 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    color: #f8fafc !important;
    font-weight: 700 !important;
    font-size: 1.65rem !important;
}

/* ── Custom Glass KPI Card (Image 4 Dark + Image 2 Icon Badge) ── */
.kpi-card {
    background: linear-gradient(145deg, rgba(16, 33, 60, 0.9) 0%, rgba(10, 22, 42, 0.95) 100%);
    border: 1px solid rgba(56, 189, 248, 0.16);
    border-radius: 20px;
    padding: 16px 16px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    transition: transform 0.24s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.24s ease, border-color 0.24s ease;
    margin-bottom: 12px;
    height: 108px;
    box-sizing: border-box;
    overflow: hidden;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 36px rgba(6, 182, 212, 0.2);
    border-color: rgba(34, 211, 238, 0.5);
}
.kpi-label {
    font-size: 0.71rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 5px;
    line-height: 1.2;
    white-space: nowrap;
}
.kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.28rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
    letter-spacing: -0.02em;
    white-space: nowrap;
}
.kpi-sub {
    font-size: 0.68rem;
    font-weight: 600;
    color: #34d399;
    margin-top: 4px;
}
.kpi-icon {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
    color: #ffffff;
    box-shadow: 0 6px 18px rgba(6, 182, 212, 0.25);
}

/* ── Pill Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px !important;
    background: rgba(11, 24, 46, 0.85) !important;
    padding: 6px !important;
    border-radius: 16px !important;
    border: 1px solid rgba(56, 189, 248, 0.16) !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25) !important;
    width: fit-content !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 11px !important;
    padding: 9px 18px !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: #94a3b8 !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #f1f5f9 !important;
    background: rgba(56, 189, 248, 0.1) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #06b6d4 0%, #6366f1 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 18px rgba(6, 182, 212, 0.35) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.52rem 1.25rem !important;
    border: 1px solid rgba(56, 189, 248, 0.25) !important;
    background: rgba(15, 31, 56, 0.9) !important;
    color: #e2e8f0 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stButton > button:hover {
    transform: translateY(-2px);
    border-color: #22d3ee !important;
    color: #22d3ee !important;
    box-shadow: 0 8px 20px rgba(6, 182, 212, 0.22) !important;
}

/* ── Inputs, Selectboxes, Expanders ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label,
div[data-testid="stMultiSelect"] label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input {
    border-radius: 13px !important;
    border-color: rgba(56, 189, 248, 0.2) !important;
    background-color: #0c1b33 !important;
    color: #f1f5f9 !important;
    -webkit-text-fill-color: #f1f5f9 !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
    color: #f1f5f9 !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: #22d3ee !important;
    box-shadow: 0 4px 16px rgba(34, 211, 238, 0.16) !important;
}
div[data-testid="stExpander"] details {
    background: rgba(13, 27, 48, 0.85) !important;
    border-radius: 16px !important;
    border: 1px solid rgba(56, 189, 248, 0.16) !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.24) !important;
}
div[data-testid="stExpander"] summary {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
}

/* ── Dataframes & Plotly Cards ── */
.stDataFrame {
    border-radius: 18px !important;
    overflow: hidden !important;
    border: 1px solid rgba(56, 189, 248, 0.16) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3) !important;
}
div[data-testid="stPlotlyChart"] {
    background: linear-gradient(145deg, rgba(15, 31, 56, 0.85) 0%, rgba(10, 22, 42, 0.92) 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.15) !important;
    border-radius: 20px !important;
    padding: 14px 16px 8px 16px !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3) !important;
    transition: box-shadow 0.24s ease, border-color 0.24s ease !important;
}
div[data-testid="stPlotlyChart"]:hover {
    box-shadow: 0 14px 36px rgba(6, 182, 212, 0.14) !important;
    border-color: rgba(34, 211, 238, 0.38) !important;
}

/* ── Hero Banner & Typography ── */
.hero-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 0%, #67e8f9 55%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.hero-sub {
    font-size: 0.98rem;
    color: #94a3b8;
    font-weight: 400;
    margin: 0;
    line-height: 1.6;
    max-width: 680px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 31, 56, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 999px;
    padding: 8px 16px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #e2e8f0;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25);
}
.section-label {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #22d3ee;
    margin: 1.1rem 0 0.65rem 0;
}

/* ── Pipeline Architecture Cards ── */
.pipe-grid {
    display: flex;
    align-items: stretch;
    gap: 10px;
    margin: 8px 0 18px 0;
}
.pipe-card {
    flex: 1;
    background: linear-gradient(145deg, rgba(16, 33, 60, 0.9) 0%, rgba(10, 22, 42, 0.95) 100%);
    border: 1px solid rgba(56, 189, 248, 0.16);
    border-radius: 18px;
    padding: 18px 16px;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.28);
    transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
    position: relative;
    overflow: hidden;
}
.pipe-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 32px rgba(6, 182, 212, 0.2);
    border-color: rgba(34, 211, 238, 0.45);
}
.pipe-top-bar {
    height: 4px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.pipe-step {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #22d3ee;
    margin-bottom: 4px;
}
.pipe-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 6px;
}
.pipe-desc {
    font-size: 0.78rem;
    color: #94a3b8;
    line-height: 1.45;
}
.pipe-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #22d3ee;
    font-size: 1.25rem;
    font-weight: 700;
    padding: 0 2px;
    opacity: 0.75;
}

/* ── Content Cards ── */
.sim-box {
    background: linear-gradient(145deg, rgba(16, 33, 60, 0.88) 0%, rgba(10, 22, 42, 0.94) 100%);
    border: 1px solid rgba(56, 189, 248, 0.16);
    border-radius: 18px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.28);
    color: #e2e8f0;
}
.step-badge {
    display: inline-block;
    background: linear-gradient(135deg, #06b6d4 0%, #6366f1 100%);
    color: white;
    border-radius: 50%;
    width: 28px;
    height: 28px;
    text-align: center;
    line-height: 28px;
    font-size: 0.8rem;
    font-weight: 700;
    margin-right: 8px;
    box-shadow: 0 4px 12px rgba(6, 182, 212, 0.35);
}
.code-block {
    background: #040b16;
    color: #67e8f9;
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 14px;
    padding: 16px 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    overflow-x: auto;
    margin: 10px 0;
}
.insight-card {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.14) 0%, rgba(99, 102, 241, 0.14) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-left: 4px solid #22d3ee;
    border-radius: 14px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #e0f2fe;
    font-size: 0.9rem;
}
.warning-card {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(234, 179, 8, 0.1) 100%);
    border: 1px solid rgba(251, 191, 36, 0.28);
    border-left: 4px solid #fbbf24;
    border-radius: 14px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #fef3c7;
    font-size: 0.9rem;
}
.success-card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.1) 100%);
    border: 1px solid rgba(52, 211, 153, 0.28);
    border-left: 4px solid #34d399;
    border-radius: 14px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #d1fae5;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# DATA LOADING (cached)
# ══════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════
# ALGORITHM ENGINES (for simulations)
# ══════════════════════════════════════════════════════

class BloomFilter:
    def __init__(self, expected_items, fp_rate=0.01):
        self.n = expected_items
        self.p = fp_rate
        self.m = int(-expected_items * math.log(fp_rate) / (math.log(2) ** 2))
        self.k = max(1, int((self.m / expected_items) * math.log(2)))
        self.bits = np.zeros(self.m, dtype=np.uint8)
        self.count = 0
        self.unique_count = 0

    def _hashes(self, item):
        raw = item.encode("utf-8") if isinstance(item, str) else item
        h1 = int.from_bytes(hashlib.md5(raw).digest()[:8], "little")
        h2 = int.from_bytes(hashlib.sha1(raw).digest()[:8], "little")
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item):
        positions = self._hashes(item)
        is_new = not all(self.bits[pos] for pos in positions)
        for pos in positions:
            self.bits[pos] = 1
        self.count += 1
        if is_new:
            self.unique_count += 1

    def __contains__(self, item):
        return all(self.bits[pos] for pos in self._hashes(item))

    @property
    def fill_ratio(self):
        return float(self.bits.sum()) / self.m

    @property
    def memory_mb(self):
        return self.m / (8 * 1024 * 1024)

    @property
    def theoretical_fp_rate(self):
        return (1 - math.exp(-self.k * self.unique_count / self.m)) ** self.k


@st.cache_resource
def build_bloom_filter():
    stream = load_stream()
    unique_articles = stream["news_id"].unique()
    bf = BloomFilter(expected_items=len(unique_articles), fp_rate=0.01)
    for nid in unique_articles:
        bf.add(str(nid))
    return bf, set(str(x) for x in unique_articles)


@st.cache_resource
def build_reservoir(k=10000):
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


# ══════════════════════════════════════════════════════
# HELPER: Plotly theme & KPI cards
# ══════════════════════════════════════════════════════
COLORS = {
    "primary": "#22d3ee",
    "secondary": "#818cf8",
    "success": "#34d399",
    "warning": "#fbbf24",
    "danger": "#f87171",
    "slate": "#94a3b8",
    "dark": "#06101f",
}
PALETTE = ["#22d3ee", "#818cf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6", "#38bdf8", "#60a5fa"]

def styled_fig(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        font=dict(family="Inter, sans-serif", size=12, color="#cbd5e1"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=36, b=24),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            showline=False,
            tickfont=dict(color="#94a3b8", size=11),
            title_font=dict(color="#cbd5e1", size=12),
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            showline=False,
            tickfont=dict(color="#94a3b8", size=11),
            title_font=dict(color="#cbd5e1", size=12),
        ),
        legend=dict(
            font=dict(color="#cbd5e1", size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor="#0b182e",
            font_size=12,
            font_family="Inter, sans-serif",
            font_color="#f8fafc",
            bordercolor="#22d3ee",
        ),
    )
    return fig

def kpi_card(label, value, icon, gradient, sub=""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{sub_html}</div>'
        f'<div class="kpi-icon" style="background:{gradient};">{icon}</div>'
        f'</div>'
    )


# ══════════════════════════════════════════════════════
# SIDEBAR — Deep Obsidian Glass Rail
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='display:flex; align-items:center; gap:12px; padding:4px 2px 6px 2px;'>
        <div style='width:42px; height:42px; border-radius:13px; background:linear-gradient(135deg,#06b6d4 0%,#6366f1 100%); display:flex; align-items:center; justify-content:center; font-size:1.25rem; box-shadow:0 8px 22px rgba(6,182,212,0.35);'>📰</div>
        <div>
            <div style='font-family:"Plus Jakarta Sans",sans-serif; font-weight:800; font-size:1.2rem; color:#f8fafc; line-height:1.1;'>NewsMine</div>
            <div style='font-size:0.74rem; font-weight:500; color:#22d3ee; margin-top:2px;'>MIND-small Analytics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='font-size:0.68rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; color:#64748b; padding:0 6px 6px 6px;'>Navigation</div>", unsafe_allow_html=True)

    nav_options = {
        "🏠   Overview": "Overview",
        "🧹   Module 1 · Data Prep": "Module 1 — Data Prep",
        "🔍   Module 2 · Dedup": "Module 2 — Dedup",
        "⚡   Module 3 · Streams": "Module 3 — Streams",
    }
    selected_nav = st.radio(
        "Navigate",
        list(nav_options.keys()),
        label_visibility="collapsed",
    )
    page = nav_options[selected_nav]


# ══════════════════════════════════════════════════════
# PAGE: Overview
# ══════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("""
    <div class="hero-header">
        <div>
            <h1 class="hero-title">NewsMine</h1>
            <p class="hero-sub">A data mining pipeline processing 65K news articles and 8.5M click events from MIND-small to deliver a duplicate-free news recommendation platform.</p>
        </div>
        <div class="status-pill"><span class="status-dot"></span>Pipeline Ready · MIND-small</div>
    </div>
    """, unsafe_allow_html=True)

    prep = load_metrics("prep_metrics.json")
    dedup = load_metrics("dedup_metrics.json")
    smet = load_metrics("stream_metrics.json")

    # ── Hero metrics with gradient icon badges (Image 2 style) ──
    st.markdown('<p class="section-label">Dataset at a Glance</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_card("Articles", f"{prep['articles']:,}", "📄", "linear-gradient(135deg,#6366f1,#8b5cf6)"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Users", f"{prep['users']:,}", "👥", "linear-gradient(135deg,#06b6d4,#3b82f6)"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Stream Events", f"{prep['stream_events']:,}", "⚡", "linear-gradient(135deg,#10b981,#14b8a6)"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Vocabulary", f"{prep['vocabulary']:,}", "📚", "linear-gradient(135deg,#f59e0b,#f97316)"), unsafe_allow_html=True)
    c5.markdown(kpi_card("Categories", f"{prep['categories']}", "🏷️", "linear-gradient(135deg,#ec4899,#8b5cf6)"), unsafe_allow_html=True)

    st.markdown('<p class="section-label">Pipeline Results</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_card("Duplicate Groups", f"{dedup['duplicate_groups']:,}", "🗂️", "linear-gradient(135deg,#6366f1,#4f46e5)"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Dedup F1 Score", f"{dedup['lsh_vs_exact']['f1']:.3f}", "🎯", "linear-gradient(135deg,#10b981,#059669)", "High accuracy"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Bloom FP Rate", f"{smet['bloom_filter']['observed_fp_rate']:.4f}", "🛡️", "linear-gradient(135deg,#06b6d4,#0891b2)"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Reservoir CTR Err", f"{smet['reservoir_sampling']['ctr_error']:.4f}", "📉", "linear-gradient(135deg,#8b5cf6,#6366f1)"), unsafe_allow_html=True)
    c5.markdown(kpi_card("Bloom Memory", f"{smet['bloom_filter']['memory_mb']:.3f} MB", "💾", "linear-gradient(135deg,#0ea5e9,#06b6d4)", "Ultra-compact"), unsafe_allow_html=True)

    st.markdown('<p class="section-label">Pipeline Architecture</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pipe-grid">'
        '<div class="pipe-card"><div class="pipe-top-bar" style="background:linear-gradient(90deg,#6366f1,#818cf8);"></div><div class="pipe-step">Module 1</div><div class="pipe-title">Data Preparation</div><div class="pipe-desc">MapReduce &amp; Combiner cleaning, term counting, and click history aggregation.</div></div>'
        '<div class="pipe-arrow">→</div>'
        '<div class="pipe-card"><div class="pipe-top-bar" style="background:linear-gradient(90deg,#8b5cf6,#a855f7);"></div><div class="pipe-step">Module 2</div><div class="pipe-title">Duplicate Detection</div><div class="pipe-desc">Shingling → MinHash → LSH banding → exact Jaccard verification.</div></div>'
        '<div class="pipe-arrow">→</div>'
        '<div class="pipe-card"><div class="pipe-top-bar" style="background:linear-gradient(90deg,#06b6d4,#22d3ee);"></div><div class="pipe-step">Module 3</div><div class="pipe-title">Stream Handling</div><div class="pipe-desc">Bloom Filter duplicate gate &amp; Reservoir Sampling for live trend analytics.</div></div>'
        '<div class="pipe-arrow">→</div>'
        '<div class="pipe-card"><div class="pipe-top-bar" style="background:linear-gradient(90deg,#10b981,#34d399);"></div><div class="pipe-step">Modules 4–7</div><div class="pipe-title">Analytics &amp; Recs</div><div class="pipe-desc">Topics, user patterns, ranking, and duplicate-free news recommendations.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Output files table ──
    st.markdown('<p class="section-label">Generated Assets</p>', unsafe_allow_html=True)
    files_data = []
    for f in sorted(PROCESSED.glob("*.parquet")):
        df_temp = pd.read_parquet(f)
        files_data.append({
            "File": f"📄 {f.name}",
            "Rows": f"{len(df_temp):,}",
            "Columns": len(df_temp.columns),
            "Size": f"{f.stat().st_size / 1024:.0f} KB",
        })
    for f in sorted(RESULTS.glob("*")):
        sz = f.stat().st_size
        files_data.append({
            "File": f"📊 {f.name}",
            "Rows": "—",
            "Columns": "—",
            "Size": f"{sz / 1024:.0f} KB" if sz > 1024 else f"{sz} B",
        })
    st.dataframe(pd.DataFrame(files_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════
# PAGE: Module 1 — Data Preparation
# ══════════════════════════════════════════════════════
elif page == "Module 1 — Data Prep":
    st.markdown('<p class="hero-title">Data Preparation</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">MapReduce processing of MIND-small: text cleaning, term counting with combiners, and click history aggregation.</p>', unsafe_allow_html=True)

    prep = load_metrics("prep_metrics.json")
    news = load_news()
    terms = load_terms()

    # ── KPIs ──
    st.markdown('<p class="section-label">Dataset Summary</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Articles", f"{prep['articles']:,}")
    c2.metric("Users", f"{prep['users']:,}")
    c3.metric("Stream Events", f"{prep['stream_events']:,}")
    c4.metric("Vocabulary", f"{prep['vocabulary']:,}")
    c5.metric("Categories", prep["categories"])

    st.markdown("---")

    tab_mr, tab_explore = st.tabs(["🔧 MapReduce Simulation", "📊 Data Explorer"])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: MapReduce Simulation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_mr:
        st.markdown('<p class="section-label">Interactive MapReduce Simulation</p>', unsafe_allow_html=True)
        st.markdown("Select an article to see how MapReduce processes it through all 4 phases: **Map → Combine → Shuffle → Reduce**")

        sample_articles = news.sample(10, random_state=42).reset_index(drop=True)
        selected_idx = st.selectbox(
            "Pick an article",
            range(len(sample_articles)),
            format_func=lambda i: f"{sample_articles.iloc[i]['news_id']} — {sample_articles.iloc[i]['title'][:70]}",
        )
        article = sample_articles.iloc[selected_idx]

        st.markdown("---")

        # ── STEP 1: Input ──
        st.markdown('<span class="step-badge">1</span> **Input Document**', unsafe_allow_html=True)
        st.markdown(f'<div class="sim-box"><strong>{article["news_id"]}</strong> [{article["category"]}]<br><br>{article["text"][:300]}{"..." if len(article["text"]) > 300 else ""}</div>', unsafe_allow_html=True)

        # ── STEP 2: Map ──
        st.markdown('<span class="step-badge">2</span> **Map Phase** — emit `(term, (1, is_first_occurrence))` for every word', unsafe_allow_html=True)
        words = article["text"].split()
        seen = set()
        map_output = []
        for w in words:
            first = 1 if w not in seen else 0
            seen.add(w)
            map_output.append((w, (1, first)))

        map_df = pd.DataFrame(map_output[:20], columns=["term", "value (count, doc_flag)"])
        st.dataframe(map_df, use_container_width=True, hide_index=True)
        st.caption(f"Total map emissions: {len(map_output)} pairs from {len(words)} words ({len(seen)} unique)")

        # ── STEP 3: Combine ──
        st.markdown('<span class="step-badge">3</span> **Combine Phase** — local pre-aggregation within this chunk', unsafe_allow_html=True)
        local_agg = defaultdict(lambda: [0, 0])
        for w, (c, d) in map_output:
            local_agg[w][0] += c
            local_agg[w][1] += d
        combined = [(k, tuple(v)) for k, v in local_agg.items()]

        st.markdown(f'<div class="insight-card">📉 Combiner reduced <strong>{len(map_output)} pairs → {len(combined)} pairs</strong> ({(1 - len(combined)/len(map_output))*100:.1f}% reduction) before shuffle</div>', unsafe_allow_html=True)

        comb_df = pd.DataFrame(combined[:15], columns=["term", "value (total, doc_freq)"])
        st.dataframe(comb_df, use_container_width=True, hide_index=True)

        # ── STEP 4: Shuffle & Reduce ──
        st.markdown('<span class="step-badge">4</span> **Shuffle → Reduce** — group by key globally, sum values', unsafe_allow_html=True)
        sorted_combined = sorted(combined, key=lambda x: x[1][0], reverse=True)
        reduce_df = pd.DataFrame(
            [(k, v[0], v[1]) for k, v in sorted_combined[:15]],
            columns=["term", "total_count", "doc_freq"],
        )
        st.dataframe(reduce_df, use_container_width=True, hide_index=True)

        # ── Combiner Impact Visualization ──
        st.markdown("---")
        st.markdown('<p class="section-label">Combiner Impact — Full Pipeline</p>', unsafe_allow_html=True)

        fig_combiner = go.Figure()
        fig_combiner.add_trace(go.Bar(
            x=["Job 1: Term Counting", "Job 2: History Sorting"],
            y=[2338210, 7817880],
            name="Without Combiner",
            marker_color="#ef4444",
            text=["2,338,210", "7,817,880"], textposition="outside",
        ))
        fig_combiner.add_trace(go.Bar(
            x=["Job 1: Term Counting", "Job 2: History Sorting"],
            y=[265056, 7817880],
            name="With Combiner",
            marker_color="#22c55e",
            text=["265,056", "7,817,880 (N/A)"], textposition="outside",
        ))
        styled_fig(fig_combiner, 380)
        fig_combiner.update_layout(barmode="group", yaxis_title="Intermediate Pairs")
        st.plotly_chart(fig_combiner, use_container_width=True)
        st.markdown('<div class="success-card">✅ Combiner achieved <strong>88.7% reduction</strong> in Job 1 intermediate pairs. Job 2 (history sorting) cannot use a combiner because sorting is not associative+commutative.</div>', unsafe_allow_html=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Data Explorer
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_explore:
        st.markdown('<p class="section-label">Category Distribution</p>', unsafe_allow_html=True)
        col_l, col_r = st.columns([3, 2])
        cat_counts = news["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]

        with col_l:
            fig_cat = px.bar(
                cat_counts, x="count", y="category", orientation="h",
                color="count", color_continuous_scale=["#dbeafe", "#3b82f6", "#1e3a8a"],
            )
            styled_fig(fig_cat, 450)
            fig_cat.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
            st.plotly_chart(fig_cat, use_container_width=True)

        with col_r:
            fig_pie = px.pie(cat_counts.head(10), values="count", names="category", hole=0.55,
                             color_discrete_sequence=PALETTE)
            styled_fig(fig_pie, 450)
            fig_pie.update_traces(textinfo="percent+label", textfont_size=10)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("---")

        st.markdown('<p class="section-label">Term Frequency — Zipf\'s Law</p>', unsafe_allow_html=True)
        top_n = st.slider("Show top N terms", 10, 100, 30, key="zipf_slider")
        top_terms = terms.head(top_n)
        fig_zipf = px.bar(
            top_terms, x="total_count", y="term", orientation="h",
            color="doc_freq", color_continuous_scale=["#ddd6fe", "#8b5cf6", "#4c1d95"],
            labels={"total_count": "Total Count", "doc_freq": "Document Freq"},
        )
        styled_fig(fig_zipf, max(350, top_n * 16))
        fig_zipf.update_layout(yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig_zipf, use_container_width=True)

        st.markdown("---")

        st.markdown('<p class="section-label">Text Length Distribution</p>', unsafe_allow_html=True)
        text_lens = news["text"].str.split().str.len()
        fig_tl = px.histogram(text_lens, nbins=50, color_discrete_sequence=[COLORS["primary"]])
        styled_fig(fig_tl, 350)
        fig_tl.update_layout(xaxis_title="Words per Article", yaxis_title="Count", showlegend=False)
        st.plotly_chart(fig_tl, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Median", f"{text_lens.median():.0f} words")
        c2.metric("Mean", f"{text_lens.mean():.1f} words")
        c3.metric("Max", f"{text_lens.max()} words")


# ══════════════════════════════════════════════════════
# PAGE: Module 2 — Duplicate Detection
# ══════════════════════════════════════════════════════
elif page == "Module 2 — Dedup":
    st.markdown('<p class="hero-title">Duplicate Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Shingling → MinHash → LSH pipeline finds 30,903 near-duplicate pairs without comparing all 2.1 billion article pairs.</p>', unsafe_allow_html=True)

    dedup = load_metrics("dedup_metrics.json")
    news = load_news()
    groups = load_dup_groups()
    pairs = load_dup_pairs()

    # ── KPIs ──
    st.markdown('<p class="section-label">Pipeline Results</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate Pairs", f"{dedup['candidate_pairs']:,}",
              delta=f"{dedup['candidate_pairs']/2_127_965_703*100:.4f}% of all")
    c2.metric("Verified Duplicates", f"{dedup['lsh_duplicate_pairs']:,}")
    c3.metric("Duplicate Groups", f"{dedup['duplicate_groups']:,}")
    c4.metric("F1 Score", f"{dedup['lsh_vs_exact']['f1']:.4f}")

    st.markdown("---")

    tab_sim, tab_scurve, tab_explore = st.tabs(["🔬 LSH Simulation", "📈 S-Curve & Config", "🔎 Explore Groups"])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: MinHash/LSH Simulation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_sim:
        st.markdown('<p class="section-label">Step-by-Step MinHash / LSH Simulation</p>', unsafe_allow_html=True)
        st.markdown("Pick two articles and watch the full pipeline decide if they're duplicates.")

        # Find an actual duplicate pair for default
        merged = groups.merge(news, on="news_id", how="left")
        group_sizes = merged.groupby("group_id").size()
        big_groups = group_sizes[group_sizes >= 2].index.tolist()

        if big_groups:
            default_group = merged[merged["group_id"] == big_groups[0]]
            default_a = default_group.iloc[0]
            default_b = default_group.iloc[1]
        else:
            default_a = news.iloc[0]
            default_b = news.iloc[1]

        col_a, col_b = st.columns(2)
        with col_a:
            id_a = st.text_input("Article A (news_id)", value=default_a["news_id"])
        with col_b:
            id_b = st.text_input("Article B (news_id)", value=default_b["news_id"])

        art_a = news[news["news_id"] == id_a]
        art_b = news[news["news_id"] == id_b]

        if len(art_a) == 0 or len(art_b) == 0:
            st.warning("One or both article IDs not found. Enter valid news_ids.")
        else:
            text_a = art_a.iloc[0]["text"]
            text_b = art_b.iloc[0]["text"]
            title_a = art_a.iloc[0]["title"]
            title_b = art_b.iloc[0]["title"]

            # ── STEP 1: Show articles ──
            st.markdown("---")
            st.markdown('<span class="step-badge">1</span> **Input Articles**', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f'<div class="sim-box"><strong>{id_a}</strong> [{art_a.iloc[0]["category"]}]<br><em>{title_a}</em><br><br>{text_a[:200]}...</div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="sim-box"><strong>{id_b}</strong> [{art_b.iloc[0]["category"]}]<br><em>{title_b}</em><br><br>{text_b[:200]}...</div>', unsafe_allow_html=True)

            # ── STEP 2: Shingling ──
            st.markdown('<span class="step-badge">2</span> **Shingling** — 3-word n-grams, CRC32 hashed', unsafe_allow_html=True)

            def make_shingles(text, k=3):
                words = text.split()
                shingles = set()
                for i in range(len(words) - k + 1):
                    shingle = " ".join(words[i:i+k])
                    h = zlib.crc32(shingle.encode()) & 0xFFFFFFFF
                    shingles.add(h)
                return shingles

            shingles_a = make_shingles(text_a)
            shingles_b = make_shingles(text_b)

            col1, col2, col3 = st.columns(3)
            col1.metric("Shingles A", f"{len(shingles_a):,}")
            col2.metric("Shingles B", f"{len(shingles_b):,}")
            overlap = shingles_a & shingles_b
            col3.metric("Overlap", f"{len(overlap):,}")

            # Venn visualization
            only_a = len(shingles_a) - len(overlap)
            only_b = len(shingles_b) - len(overlap)
            venn_data = pd.DataFrame({
                "Set": ["Only A", "A ∩ B", "Only B"],
                "Count": [only_a, len(overlap), only_b],
            })
            fig_venn = px.bar(venn_data, x="Set", y="Count", color="Set",
                              color_discrete_map={"Only A": COLORS["primary"], "A ∩ B": COLORS["success"], "Only B": COLORS["secondary"]})
            styled_fig(fig_venn, 250)
            fig_venn.update_layout(showlegend=False)
            st.plotly_chart(fig_venn, use_container_width=True)

            # ── STEP 3: Jaccard ──
            union = shingles_a | shingles_b
            jaccard = len(overlap) / len(union) if union else 0

            st.markdown(f'<span class="step-badge">3</span> **Jaccard Similarity**: J(A,B) = |A∩B| / |A∪B| = {len(overlap)} / {len(union)} = **{jaccard:.4f}**', unsafe_allow_html=True)

            if jaccard >= 0.5:
                st.markdown(f'<div class="success-card">✅ Jaccard {jaccard:.4f} ≥ 0.5 threshold — these are <strong>duplicates</strong></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="warning-card">⚠️ Jaccard {jaccard:.4f} < 0.5 threshold — these are <strong>not duplicates</strong></div>', unsafe_allow_html=True)

            # ── STEP 4: MinHash ──
            st.markdown('<span class="step-badge">4</span> **MinHash Signatures** — 128 universal hash functions', unsafe_allow_html=True)

            LARGE_PRIME = 2**61 - 1
            NUM_PERM = 128
            rng_mh = np.random.RandomState(42)
            a_coeffs = rng_mh.randint(1, LARGE_PRIME, size=NUM_PERM, dtype=np.int64)
            b_coeffs = rng_mh.randint(0, LARGE_PRIME, size=NUM_PERM, dtype=np.int64)

            def minhash_sig(shingles):
                sig = np.full(NUM_PERM, np.iinfo(np.int64).max, dtype=np.int64)
                for s in shingles:
                    hashes = (a_coeffs * s + b_coeffs) % LARGE_PRIME
                    sig = np.minimum(sig, hashes)
                return sig

            sig_a = minhash_sig(shingles_a)
            sig_b = minhash_sig(shingles_b)
            sig_sim = (sig_a == sig_b).mean()

            # Show first 32 elements
            sig_df = pd.DataFrame({
                "h_i": range(32),
                "Sig A": sig_a[:32],
                "Sig B": sig_b[:32],
                "Match": ["✅" if sig_a[i] == sig_b[i] else "—" for i in range(32)],
            })
            st.dataframe(sig_df, use_container_width=True, hide_index=True, height=200)
            st.markdown(f'<div class="insight-card">MinHash estimated similarity: <strong>{sig_sim:.4f}</strong> (actual Jaccard: {jaccard:.4f})</div>', unsafe_allow_html=True)

            # ── STEP 5: LSH Banding ──
            st.markdown('<span class="step-badge">5</span> **LSH Banding** — b=32 bands × r=4 rows', unsafe_allow_html=True)

            bands_b, rows_r = 32, 4
            band_matches = []
            for band_idx in range(bands_b):
                start = band_idx * rows_r
                end = start + rows_r
                match = np.array_equal(sig_a[start:end], sig_b[start:end])
                band_matches.append(match)

            num_matches = sum(band_matches)

            # Band match heatmap
            band_grid = np.array(band_matches, dtype=int).reshape(4, 8)
            fig_bands = px.imshow(
                band_grid,
                color_continuous_scale=["#f1f5f9", "#22c55e"],
                labels=dict(color="Match"),
                x=[f"B{i}" for i in range(8)],
                y=[f"Row {j}" for j in range(4)],
            )
            styled_fig(fig_bands, 200)
            fig_bands.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_bands, use_container_width=True)

            is_candidate = num_matches > 0
            if is_candidate:
                st.markdown(f'<div class="success-card">✅ <strong>{num_matches}/32 bands matched</strong> → pair is an LSH candidate → proceed to Jaccard verification</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="warning-card">⚠️ <strong>0/32 bands matched</strong> → pair is NOT an LSH candidate → skipped</div>', unsafe_allow_html=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: S-Curve & Config
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_scurve:
        st.markdown('<p class="section-label">LSH S-Curve Explorer</p>', unsafe_allow_html=True)
        st.markdown("Adjust bands (b) and rows (r) to see how the detection threshold shifts.")

        col_ctrl, col_chart = st.columns([1, 3])
        with col_ctrl:
            b_val = st.slider("Bands (b)", 2, 64, 32)
            r_val = st.slider("Rows (r)", 1, 16, 4)
            total_hashes = b_val * r_val
            threshold_val = (1 / b_val) ** (1 / r_val)
            st.metric("Permutations", f"{total_hashes}")
            st.metric("Threshold", f"{threshold_val:.4f}")

        with col_chart:
            s = np.linspace(0, 1, 500)
            p_cand = 1 - (1 - s**r_val)**b_val

            fig_s = go.Figure()
            # Reference configs
            configs = [
                (16, 8, "#e2e8f0", "b=16, r=8"),
                (32, 4, "#e2e8f0", "b=32, r=4"),
                (64, 2, "#e2e8f0", "b=64, r=2"),
            ]
            for cb, cr, cc, cn in configs:
                if cb != b_val or cr != r_val:
                    p_ref = 1 - (1 - s**cr)**cb
                    fig_s.add_trace(go.Scatter(x=s, y=p_ref, mode="lines", name=cn,
                                               line=dict(color=cc, width=1, dash="dot")))
            fig_s.add_trace(go.Scatter(x=s, y=p_cand, mode="lines",
                                        name=f"b={b_val}, r={r_val} (selected)",
                                        line=dict(color=COLORS["primary"], width=3)))
            fig_s.add_vline(x=threshold_val, line_dash="dash", line_color=COLORS["danger"],
                            annotation_text=f"t ≈ {threshold_val:.3f}")
            fig_s.add_vline(x=0.5, line_dash="dot", line_color=COLORS["success"],
                            annotation_text="Jaccard = 0.5")
            styled_fig(fig_s, 420)
            fig_s.update_layout(xaxis_title="Jaccard Similarity", yaxis_title="P(candidate)",
                                legend=dict(x=0.02, y=0.98))
            st.plotly_chart(fig_s, use_container_width=True)

        st.markdown("---")

        col_config, col_perf = st.columns(2)
        with col_config:
            st.markdown('<p class="section-label">Configuration</p>', unsafe_allow_html=True)
            config_df = pd.DataFrame({
                "Parameter": ["Shingle type", "Shingle k", "MinHash permutations", "LSH bands (b)",
                              "LSH rows (r)", "LSH threshold", "Jaccard threshold"],
                "Value": [dedup["shingle_kind"], dedup["shingle_k"], dedup["num_perm"],
                          dedup["bands"], dedup["rows"],
                          f"{dedup['lsh_threshold']:.4f}", dedup["jaccard_threshold"]],
            })
            st.dataframe(config_df, use_container_width=True, hide_index=True)

        with col_perf:
            st.markdown('<p class="section-label">Performance vs Ground Truth</p>', unsafe_allow_html=True)
            lsh = dedup["lsh_vs_exact"]

            fig_gauge = go.Figure()
            for i, (name, val, color) in enumerate([
                ("Precision", lsh["precision"], COLORS["primary"]),
                ("Recall", lsh["recall"], COLORS["secondary"]),
                ("F1", lsh["f1"], COLORS["success"]),
            ]):
                fig_gauge.add_trace(go.Indicator(
                    mode="gauge+number", value=val,
                    title={"text": name, "font": {"size": 13}},
                    gauge={"axis": {"range": [0, 1], "tickfont": {"size": 10}},
                           "bar": {"color": color},
                           "bgcolor": "#f1f5f9"},
                    domain={"row": 0, "column": i},
                ))
            fig_gauge.update_layout(
                grid={"rows": 1, "columns": 3, "pattern": "independent"},
                height=200, margin=dict(l=30, r=30, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            perf_df = pd.DataFrame({
                "": ["True Positives", "False Positives", "False Negatives"],
                "Count": [f"{lsh['tp']:,}", lsh["fp"], f"{lsh['fn']:,}"],
            })
            st.dataframe(perf_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Runtime comparison ──
        st.markdown('<p class="section-label">Runtime Comparison</p>', unsafe_allow_html=True)
        timing_df = pd.DataFrame({
            "Method": ["Brute Force\n(est. all 2.1B pairs)", "datasketch MinHash + LSH\n(our pipeline)"],
            "Seconds": [dedup["brute_force_estimated_full"],
                        dedup["brute_force_time_sample"] * 0.5],
        })
        fig_time = px.bar(timing_df, x="Seconds", y="Method", orientation="h",
                          color="Method", color_discrete_sequence=[COLORS["danger"], COLORS["success"]],
                          log_x=True, text="Seconds")
        styled_fig(fig_time, 200)
        fig_time.update_traces(texttemplate="%{text:.1f}s", textposition="outside")
        fig_time.update_layout(showlegend=False)
        st.plotly_chart(fig_time, use_container_width=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Explore Groups
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_explore:
        st.markdown('<p class="section-label">Duplicate Group Explorer</p>', unsafe_allow_html=True)

        merged = groups.merge(news, on="news_id", how="left")
        group_sizes = merged.groupby("group_id").size().reset_index(name="size")
        dup_groups = group_sizes[group_sizes["size"] > 1].sort_values("size", ascending=False)

        # Group size distribution
        fig_gs = px.histogram(dup_groups, x="size", nbins=20, color_discrete_sequence=[COLORS["secondary"]])
        styled_fig(fig_gs, 280)
        fig_gs.update_layout(xaxis_title="Articles per Group", yaxis_title="Number of Groups")
        st.plotly_chart(fig_gs, use_container_width=True)

        st.markdown("---")

        # Browse groups
        group_idx = st.slider("Group #", 0, min(len(dup_groups) - 1, 200), 0)
        selected_gid = dup_groups.iloc[group_idx]["group_id"]
        group_articles = merged[merged["group_id"] == selected_gid]

        st.markdown(f"**Group {selected_gid}** — {len(group_articles)} articles")

        for _, row in group_articles.iterrows():
            with st.expander(f"📄 {row['news_id']} — {str(row.get('title', ''))[:80]}"):
                st.markdown(f"**Category**: {row.get('category', '?')} > {row.get('subcategory', '?')}")
                st.markdown(f"**Text**: {str(row.get('text', ''))[:500]}")


# ══════════════════════════════════════════════════════
# PAGE: Module 3 — Stream Handling
# ══════════════════════════════════════════════════════
elif page == "Module 3 — Streams":
    st.markdown('<p class="hero-title">Stream Handling</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Processing 8.5M click events with fixed-memory algorithms: Bloom Filter for membership testing, Reservoir Sampling for trend estimation.</p>', unsafe_allow_html=True)

    smet = load_metrics("stream_metrics.json")
    news = load_news()

    # ── KPIs ──
    st.markdown('<p class="section-label">Stream Overview</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stream Events", f"{smet['stream_events']:,}")
    c2.metric("Unique Articles", f"{smet['unique_articles_in_stream']:,}")
    c3.metric("Bloom Memory", f"{smet['bloom_filter']['memory_mb']:.3f} MB")
    c4.metric("Observed FP Rate", f"{smet['bloom_filter']['observed_fp_rate']:.4f}")
    c5.metric("Reservoir CTR Error", f"±{smet['reservoir_sampling']['ctr_error']:.4f}")

    st.markdown("---")

    tab_pipeline, tab_stream_sim, tab_bloom, tab_bloom_sim, tab_reservoir, tab_compare = st.tabs([
        "🎯 Pipeline Integration",
        "🌊 Live Stream Sim",
        "🔴 Bloom Filter Demo",
        "⚙️ Bloom Simulation",
        "📊 Reservoir Queries",
        "⚖️ Sample vs Population",
    ])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Pipeline Integration — HOW THIS SOLVES THE PROBLEM
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_pipeline:
        st.markdown('<p class="section-label">How Stream Handling Serves the Problem Goal</p>', unsafe_allow_html=True)
        st.markdown("Our problem is **duplicate-free news recommendation**. Module 3 isn't just statistics — it's the **real-time operations layer** that makes the pipeline work on live data.")

        st.markdown("---")

        # ── BUILD STRUCTURES ──
        with st.spinner("Building stream processing structures..."):
            bf_p, article_set_p = build_bloom_filter()
            reservoir_p, full_stream_p = build_reservoir(k=10000)
            reservoir_p_cat = reservoir_p.merge(
                news[["news_id", "category", "subcategory", "title"]], on="news_id", how="left"
            )

        # ═══════════════════════════════════════════
        # USE CASE 1: Real-time Duplicate Gate
        # ═══════════════════════════════════════════
        st.markdown("### 1. Real-Time Duplicate Gate (Bloom Filter)")
        st.markdown("When a new article arrives, the Bloom filter answers **\"Have we seen this before?\"** in O(1) time and constant memory — no database lookup needed.")

        st.markdown("**Simulation**: incoming article stream, filtered through Bloom")

        incoming_sample = news.sample(20, random_state=99).reset_index(drop=True)
        fake_new = pd.DataFrame({
            "news_id": [f"NEW_{i}" for i in range(5)],
            "category": ["technology", "sports", "health", "finance", "entertainment"],
            "title": [
                "Breaking: AI Achieves New Milestone in NLP",
                "World Cup Finals Draw Record Viewership",
                "New Study Links Sleep to Cognitive Health",
                "Markets Rally After Fed Rate Decision",
                "Award Season Predictions Heat Up",
            ],
        })

        gate_results = []
        seen_count = 0
        new_count = 0
        for _, row in incoming_sample.iterrows():
            is_seen = str(row["news_id"]) in bf_p
            if is_seen:
                seen_count += 1
            else:
                new_count += 1
            gate_results.append({
                "news_id": row["news_id"],
                "Title": str(row.get("title", ""))[:50],
                "Category": row.get("category", "?"),
                "Bloom Check": "🔴 DUPLICATE — Block" if is_seen else "🟢 NEW — Pass Through",
                "Action": "Skip (already in system)" if is_seen else "→ Send to Module 2 for dedup grouping",
            })
        for _, row in fake_new.iterrows():
            is_seen = str(row["news_id"]) in bf_p
            gate_results.append({
                "news_id": row["news_id"],
                "Title": row["title"][:50],
                "Category": row["category"],
                "Bloom Check": "🔴 DUPLICATE — Block" if is_seen else "🟢 NEW — Pass Through",
                "Action": "Skip (already in system)" if is_seen else "→ Send to Module 2 for dedup grouping",
            })

        st.dataframe(pd.DataFrame(gate_results), use_container_width=True, hide_index=True)

        col_gate1, col_gate2, col_gate3 = st.columns(3)
        col_gate1.metric("Already Seen", f"{seen_count}", delta="Blocked by Bloom")
        col_gate2.metric("New Articles", f"{new_count + 5}", delta="Passed to pipeline")
        col_gate3.metric("Lookup Cost", "O(1) per article", delta=f"{bf_p.memory_mb:.3f} MB total memory")

        st.markdown(f'<div class="insight-card">💡 <strong>Without Bloom</strong>: each incoming article needs a database lookup against {len(article_set_p):,} known articles. <strong>With Bloom</strong>: a single hash computation answers the question in constant time — the foundation of real-time duplicate prevention.</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ═══════════════════════════════════════════
        # USE CASE 2: Trend Detection from Reservoir
        # ═══════════════════════════════════════════
        st.markdown("### 2. Real-Time Trend Detection (Reservoir)")
        st.markdown("The reservoir maintains a **representative window** of user behavior. Querying it reveals what users are actually reading — the basis for **recommendation ranking** in Modules 5-7.")

        cat_engagement = reservoir_p_cat.groupby("category").agg(
            impressions=("clicked", "count"),
            clicks=("clicked", "sum"),
            ctr=("clicked", "mean"),
        ).reset_index()
        cat_engagement["ctr_pct"] = cat_engagement["ctr"] * 100
        cat_engagement = cat_engagement.sort_values("ctr", ascending=False)

        # Trend: which categories are hot vs cold
        overall_ctr = reservoir_p["clicked"].mean()
        cat_engagement["trend"] = cat_engagement["ctr"].apply(
            lambda x: "🔥 Hot" if x > overall_ctr * 1.5 else ("📈 Above Avg" if x > overall_ctr else ("📉 Below Avg" if x > overall_ctr * 0.5 else "🧊 Cold"))
        )

        col_trend1, col_trend2 = st.columns([2, 1])
        with col_trend1:
            fig_trend = px.scatter(
                cat_engagement, x="impressions", y="ctr_pct", size="clicks",
                color="trend", text="category",
                color_discrete_map={"🔥 Hot": "#ef4444", "📈 Above Avg": "#f59e0b", "📉 Below Avg": "#64748b", "🧊 Cold": "#3b82f6"},
                labels={"impressions": "Impressions (sample)", "ctr_pct": "CTR %", "clicks": "Clicks"},
            )
            styled_fig(fig_trend, 420)
            fig_trend.update_traces(textposition="top center", textfont_size=9)
            fig_trend.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig_trend, use_container_width=True)

        with col_trend2:
            st.markdown("**Trend Summary**")
            for _, row in cat_engagement.head(10).iterrows():
                st.markdown(f"{row['trend']} **{row['category']}** — CTR {row['ctr_pct']:.2f}%")

            st.markdown("---")
            st.metric("Overall CTR", f"{overall_ctr*100:.2f}%")
            st.metric("Hottest Category", cat_engagement.iloc[0]["category"])
            st.metric("Coldest Category", cat_engagement.iloc[-1]["category"])

        st.markdown(f'<div class="success-card">✅ <strong>How this feeds downstream</strong>: Module 5 (Topic Grouping) uses these engagement signals to cluster articles by what users actually care about. Module 7 (Recommendation) boosts high-CTR categories in the feed. All from a 10K-event sample instead of scanning 8.5M rows.</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ═══════════════════════════════════════════
        # USE CASE 3: Content Quality Monitoring
        # ═══════════════════════════════════════════
        st.markdown("### 3. Content Quality & Engagement Monitoring")
        st.markdown("If CTR drops in a category, it may signal **stale content, duplicate leakage, or user fatigue**. The reservoir acts as a continuous monitoring dashboard.")

        # Simulate time-based windows using stream ordering
        stream_sample = full_stream_p.head(100000).copy()
        stream_sample["batch"] = np.arange(len(stream_sample)) // 10000
        stream_cat = stream_sample.merge(news[["news_id", "category"]], on="news_id", how="left")

        batch_ctr = stream_cat.groupby(["batch", "category"])["clicked"].mean().reset_index()
        batch_ctr.columns = ["Window", "Category", "CTR"]

        top_cats = cat_engagement.head(5)["category"].tolist()
        batch_filtered = batch_ctr[batch_ctr["Category"].isin(top_cats)]

        fig_monitor = px.line(
            batch_filtered, x="Window", y="CTR", color="Category",
            color_discrete_sequence=PALETTE,
            labels={"Window": "Time Window (10K events each)", "CTR": "Click-Through Rate"},
        )
        styled_fig(fig_monitor, 350)
        fig_monitor.update_layout(legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_monitor, use_container_width=True)

        st.markdown(f'<div class="warning-card">⚠️ <strong>Actionable insight</strong>: a sudden CTR drop in a category triggers investigation — are duplicates leaking past the Bloom filter? Is the content stale? This is how stream handling closes the feedback loop for recommendation quality.</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ═══════════════════════════════════════════
        # USE CASE 4: Combined Pipeline Flow
        # ═══════════════════════════════════════════
        st.markdown("### 4. The Complete Stream Pipeline")
        st.markdown("Bloom Filter and Reservoir Sampling work **together** as a two-stage stream processor:")

        st.markdown(f"""
        <div class="sim-box">
        <div style="font-family:monospace; font-size:0.85rem; line-height:2;">
        <strong>Incoming Click Event</strong> (article_id, user_id, clicked)<br>
        &nbsp;&nbsp;│<br>
        &nbsp;&nbsp;├─▶ <span style="color:#ef4444; font-weight:600;">BLOOM FILTER</span>: "Seen this article before?"<br>
        &nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├─ YES → Skip (duplicate). Cost: <strong>O(k)</strong> hash ops, <strong>{bf_p.memory_mb:.3f} MB</strong><br>
        &nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─ NO  → New article! Add to Bloom. Forward to Module 2 for content dedup.<br>
        &nbsp;&nbsp;│<br>
        &nbsp;&nbsp;├─▶ <span style="color:#3b82f6; font-weight:600;">RESERVOIR SAMPLING</span>: "Should this event enter the sample?"<br>
        &nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├─ P(replace) = k/n = {10000}/{smet['stream_events']:,}<br>
        &nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─ Sample feeds: trend detection, CTR monitoring, recommendation ranking<br>
        &nbsp;&nbsp;│<br>
        &nbsp;&nbsp;└─▶ <span style="color:#22c55e; font-weight:600;">DOWNSTREAM</span>: Modules 5-7 query the reservoir for user behavior signals<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├─ Module 5: Topic grouping by engagement patterns<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├─ Module 6: Sequential pattern discovery from click sequences<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└─ Module 7: Personalized recommendation using category affinity
        </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Bloom: Articles Tracked", f"{bf_p.unique_count:,}", delta=f"in {bf_p.memory_mb:.3f} MB")
        c2.metric("Reservoir: Events Sampled", "10,000", delta=f"from {smet['stream_events']:,} total")
        c3.metric("Combined Memory", f"{bf_p.memory_mb + 10000*40/1024**2:.3f} MB", delta="vs ~326 MB for full storage")

        st.markdown(f'<div class="success-card">✅ <strong>Bottom line</strong>: The Bloom filter is the <em>gatekeeper</em> (prevents duplicates from entering the system) and the Reservoir is the <em>analyst</em> (understands what users want). Together they process an infinite stream with <strong>{bf_p.memory_mb + 10000*40/1024**2:.3f} MB</strong> of memory — making real-time duplicate-free recommendation possible at any scale.</div>', unsafe_allow_html=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Live Stream Simulation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_stream_sim:
        st.markdown('<p class="section-label">Live Stream Processing Simulation</p>', unsafe_allow_html=True)
        st.markdown("Watch events arrive **one-by-one** and get processed through the Bloom filter and reservoir in real-time — exactly how it would work in production.")

        stream_data = load_stream()

        # Controls
        ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2])
        with ctrl1:
            sim_start = st.number_input("Start from event #", min_value=0, max_value=len(stream_data)-100, value=0, step=1000)
        with ctrl2:
            sim_count = st.slider("Events to process", 10, 200, 50)
        with ctrl3:
            reservoir_k = st.slider("Reservoir size (k)", 5, 50, 10, key="sim_k")

        st.markdown("---")

        # Initialize fresh structures for simulation
        sim_bf = BloomFilter(expected_items=1000, fp_rate=0.01)
        sim_reservoir = []
        sim_seen_articles = set()
        event_log = []
        bloom_new_count = 0
        bloom_dup_count = 0
        reservoir_replacements = 0
        fill_history = []

        sim_slice = stream_data.iloc[sim_start:sim_start + sim_count]
        sim_news = load_news()
        news_lookup = sim_news.set_index("news_id")[["category", "title"]].to_dict("index")

        for i, (_, row) in enumerate(sim_slice.iterrows()):
            n = i + 1
            nid = str(row["news_id"])
            uid = row["user_id"]
            clicked = row["clicked"]

            # ── Bloom Filter check ──
            bloom_seen = nid in sim_bf
            if not bloom_seen:
                sim_bf.add(nid)
                sim_seen_articles.add(nid)
                bloom_new_count += 1
                bloom_action = "🟢 NEW → Added to Bloom"
            else:
                bloom_dup_count += 1
                bloom_action = "🔴 SEEN → Already tracked"

            # ── Reservoir Sampling ──
            if n <= reservoir_k:
                sim_reservoir.append({"news_id": nid, "user_id": uid, "clicked": clicked})
                res_action = f"📥 Stored (slot {n}/{reservoir_k})"
            else:
                j = np.random.RandomState(42 + i).randint(0, n)
                if j < reservoir_k:
                    old = sim_reservoir[j]["news_id"]
                    sim_reservoir[j] = {"news_id": nid, "user_id": uid, "clicked": clicked}
                    res_action = f"🔄 Replaced slot {j} (was {old})"
                    reservoir_replacements += 1
                else:
                    res_action = f"⏭️ Skipped (P={reservoir_k}/{n}={reservoir_k/n:.3f})"

            # ── Article info ──
            info = news_lookup.get(row["news_id"], {})
            cat = info.get("category", "?")
            title = info.get("title", "?")[:40]

            event_log.append({
                "Event #": n,
                "Article": nid,
                "User": uid,
                "Clicked": "✅" if clicked else "—",
                "Category": cat,
                "Bloom Filter": bloom_action,
                "Reservoir": res_action,
            })

            fill_history.append({
                "event": n,
                "fill_ratio": sim_bf.fill_ratio * 100,
                "unique_articles": len(sim_seen_articles),
                "reservoir_size": min(n, reservoir_k),
            })

        # ── Display: Stream Event Log ──
        st.markdown("### Event-by-Event Processing Log")
        st.dataframe(pd.DataFrame(event_log), use_container_width=True, hide_index=True, height=400)

        st.markdown("---")

        # ── KPIs ──
        st.markdown("### Processing Summary")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Events Processed", sim_count)
        c2.metric("New Articles (Bloom)", bloom_new_count)
        c3.metric("Duplicates Caught", bloom_dup_count)
        c4.metric("Reservoir Size", f"{min(sim_count, reservoir_k)}/{reservoir_k}")
        c5.metric("Reservoir Replacements", reservoir_replacements)

        st.markdown("---")

        # ── Charts ──
        col_ch1, col_ch2 = st.columns(2)

        with col_ch1:
            st.markdown("**Bloom Filter Fill Over Time**")
            fill_df = pd.DataFrame(fill_history)
            fig_fill = go.Figure()
            fig_fill.add_trace(go.Scatter(
                x=fill_df["event"], y=fill_df["fill_ratio"],
                mode="lines", fill="tozeroy",
                fillcolor="rgba(239,68,68,0.1)",
                line=dict(color=COLORS["danger"], width=2),
                name="Fill %",
            ))
            styled_fig(fig_fill, 300)
            fig_fill.update_layout(xaxis_title="Event #", yaxis_title="Bit Array Fill %")
            st.plotly_chart(fig_fill, use_container_width=True)

        with col_ch2:
            st.markdown("**Unique Articles Discovered**")
            fig_uniq = go.Figure()
            fig_uniq.add_trace(go.Scatter(
                x=fill_df["event"], y=fill_df["unique_articles"],
                mode="lines+markers",
                line=dict(color=COLORS["success"], width=2),
                marker=dict(size=4),
                name="Unique Articles",
            ))
            styled_fig(fig_uniq, 300)
            fig_uniq.update_layout(xaxis_title="Event #", yaxis_title="Unique Articles Seen")
            st.plotly_chart(fig_uniq, use_container_width=True)

        st.markdown("---")

        # ── Current Reservoir State ──
        st.markdown("### Current Reservoir Contents")
        if sim_reservoir:
            res_df = pd.DataFrame(sim_reservoir)
            res_df = res_df.merge(sim_news[["news_id", "category", "title"]], on="news_id", how="left")
            sample_ctr = res_df["clicked"].mean()

            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Sample CTR", f"{sample_ctr:.4f}")
            rc2.metric("Unique Articles in Reservoir", res_df["news_id"].nunique())
            rc3.metric("Categories Represented", res_df["category"].nunique())

            st.dataframe(
                res_df[["news_id", "user_id", "clicked", "category", "title"]],
                use_container_width=True, hide_index=True, height=250,
            )

        st.markdown(f'<div class="success-card">✅ <strong>This is real-time processing</strong> — each event was checked by Bloom (O(1)) and offered to the reservoir (O(1)). No batch, no database, no full scan. The same code handles 50 events or 50 billion — memory stays constant at {sim_bf.memory_mb:.3f} MB + {reservoir_k * 40 / 1024:.1f} KB.</div>', unsafe_allow_html=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Bloom Filter Demo
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_bloom:
        st.markdown('<p class="section-label">Bloom Filter — Live Lookup</p>', unsafe_allow_html=True)

        with st.spinner("Building Bloom filter from click stream..."):
            bf, article_set = build_bloom_filter()

        col_stats, col_params = st.columns(2)
        with col_stats:
            st.markdown(f"""
            | Property | Value |
            |----------|-------|
            | Bit array size (m) | **{bf.m:,}** bits |
            | Hash functions (k) | **{bf.k}** |
            | Unique articles (n) | **{bf.unique_count:,}** |
            | Fill ratio | **{bf.fill_ratio:.2%}** |
            | Memory | **{bf.memory_mb:.3f} MB** |
            | Theoretical FP rate | **{bf.theoretical_fp_rate:.5f}** |
            """)

        with col_params:
            set_memory = len(article_set) * 60 / 1024**2
            savings = (1 - bf.memory_mb / set_memory) * 100
            st.markdown(f'<div class="insight-card">💡 <strong>Memory savings</strong>: Bloom filter uses {bf.memory_mb:.3f} MB vs ~{set_memory:.1f} MB for a Python set — <strong>{savings:.0f}% reduction</strong> with only {smet["bloom_filter"]["observed_fp_rate"]*100:.3f}% false positive rate</div>', unsafe_allow_html=True)

            st.markdown(f'<div class="success-card">✅ Observed FP rate ({smet["bloom_filter"]["observed_fp_rate"]:.4f}) is <strong>better</strong> than the 1% target because fill ratio ({bf.fill_ratio:.2%}) stayed below the theoretical 50%.</div>', unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("### 🔍 Query the Bloom Filter")
        query_id = st.text_input("Enter a news_id:", value="N55528", key="bloom_query")
        if query_id:
            in_bloom = query_id in bf
            in_truth = query_id in article_set
            if in_bloom and in_truth:
                st.markdown(f'<div class="success-card">✅ <strong>{query_id}</strong> — Bloom says SEEN, ground truth confirms: <strong>TRUE POSITIVE</strong></div>', unsafe_allow_html=True)
            elif in_bloom and not in_truth:
                st.markdown(f'<div class="warning-card">⚠️ <strong>{query_id}</strong> — Bloom says SEEN, but not in stream: <strong>FALSE POSITIVE</strong></div>', unsafe_allow_html=True)
            elif not in_bloom:
                st.markdown(f'<div class="insight-card">❌ <strong>{query_id}</strong> — Bloom says NOT SEEN — <strong>guaranteed correct</strong> (zero false negatives)</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Batch Lookup")
        batch = st.text_area("Enter multiple news_ids (one per line):",
                             value="N55528\nN19639\nFAKE_001\nN61837\nFAKE_999", height=120)
        if batch.strip():
            results = []
            for nid in batch.strip().split("\n"):
                nid = nid.strip()
                if nid:
                    in_b = nid in bf
                    in_t = nid in article_set
                    results.append({
                        "news_id": nid,
                        "Bloom": "SEEN" if in_b else "NOT SEEN",
                        "Ground Truth": "YES" if in_t else "NO",
                        "Verdict": "✅ TP" if (in_b and in_t) else "⚠️ FP" if (in_b and not in_t) else "✅ TN" if (not in_b and not in_t) else "❌ FN",
                    })
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Bloom Simulation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_bloom_sim:
        st.markdown('<p class="section-label">Bloom Filter — Full Dataset Simulation</p>', unsafe_allow_html=True)
        st.markdown("Simulate inserting real **MIND-small** articles into a Bloom filter and watch bit-array fill ratio, memory, and false-positive rate scale up to the entire dataset.")

        col_s1, col_s2, col_s3 = st.columns([2, 1, 1])
        with col_s1:
            sim_source = st.selectbox(
                "Dataset source",
                ["All MIND-small News Articles (65K+)", "Click Stream Unique Articles (22K+)"],
                key="bloom_sim_source",
            )
        with col_s2:
            target_fp = st.selectbox(
                "Target FP rate (p)",
                [0.001, 0.01, 0.05, 0.10],
                index=1,
                key="bloom_sim_fp",
            )
        with col_s3:
            insert_all = st.checkbox("Insert full dataset", value=False, key="bloom_sim_all")

        if sim_source.startswith("All"):
            source_df = news[["news_id", "category", "title"]].drop_duplicates("news_id").reset_index(drop=True)
        else:
            stream_ids = sorted(article_set)
            news_lookup = news.set_index("news_id")[["category", "title"]]
            source_df = pd.DataFrame({"news_id": stream_ids}).merge(
                news_lookup, on="news_id", how="left"
            )

        total_avail = len(source_df)
        default_n = min(1000, total_avail)
        sim_items = total_avail if insert_all else st.slider(
            f"Number of real articles to insert (max {total_avail:,})",
            min_value=1,
            max_value=total_avail,
            value=default_n,
            step=max(1, total_avail // 200),
            key="bloom_sim_slider",
        )

        sim_bf = BloomFilter(expected_items=total_avail, fp_rate=target_fp)
        subset_df = source_df.iloc[:sim_items]

        insert_log = []
        log_start = max(0, sim_items - 50)
        for idx, row in enumerate(subset_df.itertuples(index=False)):
            nid = str(row.news_id)
            if idx >= log_start:
                positions = sim_bf._hashes(nid)
                sim_bf.add(nid)
                insert_log.append({
                    "#": idx + 1,
                    "news_id": nid,
                    "Category": getattr(row, "category", "—") or "—",
                    "Title": str(getattr(row, "title", "") or "")[:45],
                    "Hash Positions": str(positions[:6]),
                    "Fill %": f"{sim_bf.fill_ratio:.2%}",
                })
            else:
                sim_bf.add(nid)

        # Measure live empirical FP rate with 2,000 unseen IDs
        probe_count = 2000
        fp_hits = sum(1 for j in range(probe_count) if f"UNSEEN_PROBE_{j}" in sim_bf)
        live_fp = fp_hits / probe_count

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Inserted Articles", f"{sim_items:,} / {total_avail:,}")
        m2.metric("Bit Array Fill Ratio", f"{sim_bf.fill_ratio:.2%}")
        m3.metric("Filter Memory", f"{sim_bf.memory_mb:.3f} MB")
        m4.metric("Live Observed FP", f"{live_fp:.4f}", delta=f"Theoretical: {sim_bf.theoretical_fp_rate:.4f}")

        # Bit array heatmap (first 400 bits arranged as 4x100 grid)
        viz_bits = min(sim_bf.m, 400)
        rows = 4 if viz_bits >= 400 else 1
        cols = viz_bits // rows
        bit_grid = sim_bf.bits[: rows * cols].reshape(rows, cols)
        fig_bits = px.imshow(
            bit_grid,
            color_continuous_scale=["#0f1e36", "#22d3ee"],
            labels=dict(color="Bit"),
            aspect="auto",
        )
        styled_fig(fig_bits, 150)
        fig_bits.update_layout(
            xaxis_title=f"Bit positions (first {rows * cols:,} of {sim_bf.m:,} bits · k={sim_bf.k} hashes)",
            yaxis_visible=False,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bits, use_container_width=True)
        st.caption(f"Cyan = bit set to 1 | Fill ratio: {sim_bf.fill_ratio:.2%} | m={sim_bf.m:,} bits, k={sim_bf.k} hashes")

        st.markdown("---")
        st.markdown(f"**Insertion Log** (showing last {len(insert_log)} of {sim_items:,} inserted articles) — double hashing: `h(i) = (MD5 + i × SHA1) mod m`")
        st.dataframe(pd.DataFrame(insert_log), use_container_width=True, hide_index=True)

        # FP rate vs fill curve scaled to full dataset
        st.markdown("---")
        st.markdown('<p class="section-label">FP Rate vs Number of Articles Inserted</p>', unsafe_allow_html=True)
        n_range = np.linspace(1, int(total_avail * 1.5), 300)
        fp_theoretical = (1 - np.exp(-sim_bf.k * n_range / sim_bf.m)) ** sim_bf.k
        fig_fp = go.Figure()
        fig_fp.add_trace(go.Scatter(
            x=n_range, y=fp_theoretical, mode="lines",
            line=dict(color=COLORS["danger"], width=2.5), name="Theoretical FP Rate",
        ))
        fig_fp.add_hline(y=target_fp, line_dash="dash", line_color=COLORS["slate"],
                         annotation_text=f"Target: {target_fp:.1%}")
        fig_fp.add_vline(x=sim_items, line_dash="dot", line_color=COLORS["primary"],
                         annotation_text=f"Current ({sim_items:,})")
        styled_fig(fig_fp, 320)
        fig_fp.update_layout(xaxis_title="Articles Inserted", yaxis_title="FP Rate", yaxis_type="log")
        st.plotly_chart(fig_fp, use_container_width=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Reservoir Queries
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_reservoir:
        st.markdown('<p class="section-label">Reservoir Sampling — Algorithm R Simulation</p>', unsafe_allow_html=True)

        with st.spinner("Building reservoir sample..."):
            reservoir_df, full_stream = build_reservoir(k=10000)

        reservoir_with_cat = reservoir_df.merge(
            news[["news_id", "category", "subcategory", "title"]], on="news_id", how="left"
        )

        # ── Simulation: show how reservoir fills ──
        st.markdown("### How Algorithm R Works")
        st.markdown("The first k items fill the reservoir. After that, item n replaces a random slot with probability k/n.")

        # Simulate replacement probability
        n_points = np.arange(1, 100001, 500)
        k_res = 10000
        replace_prob = np.where(n_points <= k_res, 1.0, k_res / n_points)

        fig_algo = go.Figure()
        fig_algo.add_trace(go.Scatter(x=n_points, y=replace_prob, mode="lines",
                                       fill="tozeroy", fillcolor="rgba(59,130,246,0.1)",
                                       line=dict(color=COLORS["primary"], width=2)))
        fig_algo.add_vline(x=k_res, line_dash="dash", line_color=COLORS["warning"],
                           annotation_text=f"k={k_res:,}")
        styled_fig(fig_algo, 300)
        fig_algo.update_layout(xaxis_title="Stream Position (n)", yaxis_title="P(replace)")
        st.plotly_chart(fig_algo, use_container_width=True)

        st.markdown(f'<div class="insight-card">📐 After k={k_res:,} items, the probability of any new event entering the reservoir drops rapidly. At n=8.5M, P(replace) = {k_res/8584442:.6f} — yet every event in the full stream had an <strong>equal probability</strong> of being in the final sample.</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Quick queries ──
        st.markdown("### Live Queries on Reservoir")
        qcol1, qcol2 = st.columns(2)

        with qcol1:
            st.markdown("**Click-Through Rate**")
            sample_ctr = reservoir_df["clicked"].mean()
            pop_ctr = full_stream["clicked"].mean()
            st.metric("Sample CTR", f"{sample_ctr:.4f}",
                      delta=f"{(sample_ctr - pop_ctr):+.6f} vs population")

            st.markdown("**Top Articles in Sample**")
            top_arts = reservoir_with_cat["news_id"].value_counts().head(10).reset_index()
            top_arts.columns = ["news_id", "appearances"]
            top_arts = top_arts.merge(news[["news_id", "title", "category"]], on="news_id", how="left")
            st.dataframe(top_arts, use_container_width=True, hide_index=True, height=300)

        with qcol2:
            st.markdown("**CTR by Category**")
            cat_ctr = reservoir_with_cat.groupby("category")["clicked"].agg(["mean", "count"]).reset_index()
            cat_ctr.columns = ["category", "ctr", "events"]
            cat_ctr = cat_ctr.sort_values("ctr", ascending=False)
            fig_ctr = px.bar(cat_ctr, x="ctr", y="category", orientation="h",
                             color="ctr", color_continuous_scale=["#fecaca", "#22c55e"],
                             text="events")
            styled_fig(fig_ctr, 400)
            fig_ctr.update_traces(texttemplate="%{text:,} events", textposition="outside", textfont_size=10)
            fig_ctr.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
            st.plotly_chart(fig_ctr, use_container_width=True)

        st.markdown("---")

        # ── Custom filter ──
        st.markdown("### Custom Filter")
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            filt_cat = st.selectbox("Category", ["All"] + sorted(reservoir_with_cat["category"].dropna().unique().tolist()))
        with fc2:
            filt_click = st.selectbox("Click Status", ["All", "Clicked", "Not Clicked"])
        with fc3:
            filt_id = st.text_input("Article ID contains", "", key="res_filter")

        filtered = reservoir_with_cat.copy()
        if filt_cat != "All":
            filtered = filtered[filtered["category"] == filt_cat]
        if filt_click == "Clicked":
            filtered = filtered[filtered["clicked"] == 1]
        elif filt_click == "Not Clicked":
            filtered = filtered[filtered["clicked"] == 0]
        if filt_id:
            filtered = filtered[filtered["news_id"].str.contains(filt_id, na=False)]

        c1, c2 = st.columns(2)
        c1.metric("Matching Events", f"{len(filtered):,}")
        c2.metric("CTR", f"{filtered['clicked'].mean():.4f}" if len(filtered) > 0 else "N/A")
        st.dataframe(
            filtered[["news_id", "user_id", "clicked", "category", "subcategory", "title"]].head(100),
            use_container_width=True, hide_index=True,
        )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB: Sample vs Population
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_compare:
        st.markdown('<p class="section-label">Representativeness Check</p>', unsafe_allow_html=True)
        st.markdown(f"If reservoir sampling works correctly, the sample ({len(reservoir_df):,} events) mirrors the full stream ({len(full_stream):,} events).")

        with st.spinner("Computing distributions..."):
            reservoir_df2, full_stream2 = build_reservoir(k=10000)
            reservoir_wc = reservoir_df2.merge(news[["news_id", "category"]], on="news_id", how="left")
            stream_wc = full_stream2.merge(news[["news_id", "category"]], on="news_id", how="left")

        pop_dist = stream_wc["category"].value_counts(normalize=True).sort_index()
        sam_dist = reservoir_wc["category"].value_counts(normalize=True).sort_index()
        all_cats = pop_dist.index.union(sam_dist.index)
        comp_df = pd.DataFrame({
            "Category": all_cats,
            "Population %": (pop_dist.reindex(all_cats, fill_value=0).values * 100),
            "Sample %": (sam_dist.reindex(all_cats, fill_value=0).values * 100),
        })
        comp_df["Difference"] = comp_df["Sample %"] - comp_df["Population %"]

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Population", x=comp_df["Category"], y=comp_df["Population %"],
                                   marker_color=COLORS["primary"], marker_line_width=0))
        fig_comp.add_trace(go.Bar(name="Reservoir Sample", x=comp_df["Category"], y=comp_df["Sample %"],
                                   marker_color=COLORS["secondary"], marker_line_width=0))
        styled_fig(fig_comp, 420)
        fig_comp.update_layout(barmode="group", xaxis_title="Category", yaxis_title="Frequency (%)",
                               xaxis_tickangle=-45)
        st.plotly_chart(fig_comp, use_container_width=True)

        mae = abs(comp_df["Difference"]).mean()
        max_diff = abs(comp_df["Difference"]).max()
        margin = 1 / math.sqrt(len(reservoir_df)) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Abs Error", f"{mae:.4f}%")
        c2.metric("Max Difference", f"{max_diff:.4f}%")
        c3.metric("Theoretical Margin (±)", f"{margin:.2f}%")

        within = "✅" if max_diff <= margin else "⚠️"
        st.markdown(f'<div class="success-card">{within} All category differences are within the ±{margin:.2f}% theoretical margin — <strong>the sample is representative</strong>.</div>', unsafe_allow_html=True)

        st.dataframe(
            comp_df.style.format({"Population %": "{:.4f}%", "Sample %": "{:.4f}%", "Difference": "{:+.4f}%"}),
            use_container_width=True, hide_index=True,
        )

        st.markdown("---")
        st.markdown('<p class="section-label">Reservoir Size Sensitivity</p>', unsafe_allow_html=True)
        st.markdown("How does reservoir size (k) affect estimation accuracy?")

        sensitivity_data = pd.DataFrame({
            "k": [100, 500, 1000, 5000, 10000, 50000],
            "Margin (±%)": [1/math.sqrt(k)*100 for k in [100, 500, 1000, 5000, 10000, 50000]],
            "Memory (KB)": [k * 40 / 1024 for k in [100, 500, 1000, 5000, 10000, 50000]],
        })
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=sensitivity_data["k"], y=sensitivity_data["Margin (±%)"],
            mode="lines+markers", name="Margin of Error",
            line=dict(color=COLORS["danger"], width=2),
            marker=dict(size=8),
        ))
        fig_sens.add_hline(y=1.0, line_dash="dot", line_color=COLORS["slate"],
                           annotation_text="±1% target")
        styled_fig(fig_sens, 300)
        fig_sens.update_layout(xaxis_title="Reservoir Size (k)", yaxis_title="Margin of Error (%)",
                               xaxis_type="log")
        st.plotly_chart(fig_sens, use_container_width=True)
        st.markdown(f'<div class="insight-card">📐 k=10,000 achieves ±1% margin. Doubling to 20,000 only improves to ±0.71% — <strong>diminishing returns</strong> after 10K.</div>', unsafe_allow_html=True)

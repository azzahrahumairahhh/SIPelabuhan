import ast
import json
import os
import re
from datetime import datetime, timedelta

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    ArrayDictionary,
    StopWordRemover,
    StopWordRemoverFactory,
)
from wordcloud import WordCloud

from config import DATA_PROCESSED
from preprocessing.preprocessing import TextPreprocessor


ACTIVE_DATASET_PATH = os.path.join(DATA_PROCESSED, "final_dataset_dashboard_v2.csv")
ACTIVE_MODEL_PATH = os.path.join("data", "models", "v2", "svm_model_v2.pkl")
ACTIVE_VECTORIZER_PATH = os.path.join("data", "models", "v2", "tfidf_vectorizer_v2.pkl")
ACTIVE_METRICS_PATH = os.path.join("data", "models", "v2", "eval_metrics_v2.json")


st.set_page_config(page_title="SIPelabuhan", page_icon="⚓", layout="wide", initial_sidebar_state="expanded")


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
    :root { --navy:#0A2647; --blue:#144272; --teal:#2C9FA3; --bg:#F7FAFC; --line:#DCE7ED; --ink:#17293D; --muted:#64748B; }
    .stApp { background:var(--bg); color:var(--ink); font-family:Inter,sans-serif; }
    .stApp, .stApp * { color-scheme:light; }
    #MainMenu, footer, [data-testid="stToolbar"] { visibility:hidden; height:0; }
    header[data-testid="stHeader"] { visibility:hidden; height:0; }
    .block-container { max-width:none; padding:1.35rem 1.1rem 3rem; }
    h1,h2,h3 { font-family:'Plus Jakarta Sans',sans-serif !important; color:var(--ink) !important; letter-spacing:-.03em; }
    h1 { font-size:1.72rem !important; margin:.12rem 0 .25rem !important; }
    h2 { font-size:1.08rem !important; }
    section[data-testid="stSidebar"] { background:var(--navy); border-right:1px solid #153a66; min-width:17.8rem; }
    /* Desktop: sidebar selalu terlihat. Collapse hanya dipakai pada layar kecil. */
    @media (min-width: 801px) {
      section[data-testid="stSidebar"],
      section[data-testid="stSidebar"][aria-expanded="false"] {
        width:17.8rem !important; min-width:17.8rem !important; max-width:17.8rem !important;
        transform:translateX(0) !important; margin-left:0 !important; visibility:visible !important;
      }
      section[data-testid="stSidebar"][aria-expanded="false"] > div {
        width:17.8rem !important; min-width:17.8rem !important; transform:translateX(0) !important; visibility:visible !important;
      }
      [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"] {
        display:none !important;
      }
    }
    section[data-testid="stSidebar"] > div { background:var(--navy); }
    section[data-testid="stSidebar"] * { color:#E7F0FA; }
    section[data-testid="stSidebar"] .stButton { margin:.12rem 0; }
    section[data-testid="stSidebar"] .stButton button {
        background:transparent; color:#E7F0FA; border:0; border-radius:9px;
        justify-content:flex-start !important; text-align:left !important; min-height:2.7rem; padding:.55rem .7rem;
    }
    section[data-testid="stSidebar"] .stButton button > div { justify-content:flex-start !important; width:100% !important; gap:.55rem; }
    section[data-testid="stSidebar"] .stButton button:hover { background:#13355E; color:white; border-color:transparent; }
    section[data-testid="stSidebar"] .stButton button[kind="primary"] {
        background:#DCEBFF !important; color:var(--blue) !important; font-weight:700;
    }
    section[data-testid="stSidebar"] .stButton button[kind="primary"] * { color:var(--blue) !important; }
    section[data-testid="stSidebar"] .st-key-refresh_ui { margin-top:1.1rem; }
    section[data-testid="stSidebar"] .st-key-refresh_ui button { background:#0E315A; border:1px solid #1B4372; justify-content:center; }
    .brand { position:sticky; top:0; z-index:10; background:var(--navy); padding:.5rem 0 1.05rem; margin-bottom:1rem; border-bottom:1px solid #1B4372; }
    .brand-title { font-family:'Plus Jakarta Sans'; color:white; font-size:1.15rem; font-weight:800; }
    .brand-subtitle { color:#B6C8DD; font-size:.72rem; margin-top:.18rem; }
    .side-caption { color:#92A9C3; font-size:.68rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin:.4rem 0; }
    .team-card { position:fixed; bottom:1rem; left:1rem; width:15.7rem; box-sizing:border-box; padding:.7rem .8rem; border:1px solid #1B4372; background:#0E315A; border-radius:10px; font-size:.78rem; line-height:1.45; }
    .team-card span { color:#9DC4E8 !important; font-size:.7rem; }
    .topbar { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.3rem 0 1rem; border-bottom:1px solid var(--line); margin-bottom:1.1rem; }
    .crumb { font-size:.7rem; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }
    .crumb strong { color:var(--ink); letter-spacing:0; text-transform:none; }
    .model-badge { display:inline-flex; align-items:center; gap:.35rem; color:var(--blue); background:#EDF6FF; border:1px solid #D5E8F7; border-radius:7px; padding:.35rem .55rem; font-size:.72rem; font-weight:700; white-space:nowrap; }
    .eyebrow { color:var(--teal); font-size:.68rem; font-weight:800; letter-spacing:.11em; text-transform:uppercase; margin:0; }
    .page-description { color:var(--muted); margin:0 0 1rem; font-size:.91rem; }
    .filter-panel { background:#EAF6F6; border:1px solid var(--line); border-radius:12px; padding:.9rem 1rem .25rem; margin-bottom:1rem; }
    .filter-panel .stMultiSelect label, .filter-panel .stSelectbox label { color:var(--muted) !important; font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; }
    .filter-panel [data-baseweb="select"] > div { background:white; border-color:var(--line); }
    .filter-panel .stButton button { background:var(--blue); color:white; border:none; margin-top:1.6rem; width:100%; }
    .metric-card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:1rem 1.05rem; min-height:138px; box-sizing:border-box; }
    .metric-top { display:flex; align-items:flex-start; justify-content:space-between; color:var(--muted); font-size:.66rem; font-weight:800; text-transform:uppercase; letter-spacing:.07em; }
    .metric-icon { font-size:1rem; background:#EAF2FC; color:var(--blue); border-radius:7px; padding:.3rem .48rem; }
    .metric-value { font-family:'Plus Jakarta Sans'; font-size:2rem; font-weight:800; margin:.48rem 0; color:var(--ink); letter-spacing:-.06em; }
    .metric-detail { border-top:1px solid #E8EEF2; padding-top:.55rem; color:var(--muted); font-size:.75rem; line-height:1.4; }
    .metric-green { color:#15803D; }
    div[data-testid="stVerticalBlockBorderWrapper"] { background:white; border-color:var(--line) !important; border-radius:12px !important; }
    div[data-testid="stVerticalBlockBorderWrapper"] > div { padding:.25rem .45rem .35rem; }
    .card-caption { color:var(--muted); font-size:.78rem; margin-top:-.45rem; margin-bottom:.5rem; }
    .source-card { display:grid; grid-template-columns:1fr 1fr 1.25fr; gap:.75rem; padding:.75rem; border:1px solid var(--line); border-radius:12px; background:white; margin:1rem 0; }
    .source-visual { min-height:116px; border-radius:8px; position:relative; overflow:hidden; background:linear-gradient(135deg,#0A2647,#144272 58%,#2C9FA3); }
    .source-visual.alt { background:linear-gradient(135deg,#144272,#2C9FA3 55%,#0A2647); }
    .source-visual::after { content:'⚓'; font-size:4rem; position:absolute; right:.8rem; top:.6rem; color:rgba(255,255,255,.16); }
    .source-label { position:absolute; left:.55rem; bottom:.55rem; padding:.25rem .4rem; color:white; background:rgba(10,38,71,.8); border-radius:5px; font-size:.68rem; font-weight:700; z-index:1; }
    .source-text { align-self:center; padding:.3rem .5rem; }
    .source-text h3 { margin:.25rem 0 !important; font-size:1rem !important; }
    .source-text p { margin:0; color:var(--muted); font-size:.78rem; line-height:1.45; }
    .stat-note { padding:.8rem 1rem; border-radius:10px; min-height:100px; box-sizing:border-box; border:1px solid var(--line); background:#F9FCFD; }
    .stat-note h4 { margin:0 0 .35rem; font-size:.84rem; color:var(--ink); }
    .stat-note p { color:var(--muted); margin:0; font-size:.78rem; line-height:1.45; }
    .review-box { border:1px solid #F3CDCD; background:#FFF8F8; border-radius:9px; padding:.85rem; min-height:132px; }
    .review-box h4 { margin:0 0 .3rem; color:#B42318; font-size:.82rem; }
    .review-box p { margin:0; color:#475569; font-size:.78rem; line-height:1.45; font-style:italic; }
    .review-meta { color:#B42318; font-size:.7rem; margin-top:.65rem !important; font-style:normal !important; }
    textarea, input, [data-baseweb="select"] > div { background:#fff !important; color:var(--ink) !important; border-color:var(--line) !important; }
    textarea::placeholder, input::placeholder { color:#94A3B8 !important; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
    @media(max-width:800px){
      /* Tombol hamburger bawaan Streamlit harus terlihat agar sidebar dapat dibuka/tutup di mobile. */
      header[data-testid="stHeader"] {
        visibility:visible !important; height:3.5rem !important; background:#F7FAFC !important;
        border-bottom:1px solid #DCE7ED !important;
      }
      header[data-testid="stHeader"] [data-testid="stToolbar"],
      header[data-testid="stHeader"] #MainMenu { visibility:hidden !important; }
      button[data-testid="stExpandSidebarButton"],
      [data-testid="stSidebarCollapsedControl"],
      [data-testid="collapsedControl"],
      [data-testid="stSidebarCollapseButton"] {
        display:flex !important; visibility:visible !important; opacity:1 !important;
        color:#0A2647 !important; background:#FFFFFF !important; border:1px solid #DCE7ED !important;
        border-radius:8px !important; margin:.55rem !important;
      }
      .block-container{padding:1rem .8rem 2rem;}
      .source-card{grid-template-columns:1fr;}
      .team-card{position:static;width:100%;margin-top:1rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def preprocessing_tools():
    stemmer = StemmerFactory().create_stemmer()
    stopwords = StopWordRemoverFactory().get_stop_words()
    custom_words = ["saya", "kami", "yang", "dan", "atau", "dengan", "untuk", "dari", "di", "ke", "pelabuhan", "terminal", "batam"]
    return stemmer, StopWordRemover(ArrayDictionary(stopwords + custom_words))


def preprocess_text(text):
    # Harus identik dengan tahap preprocessing pelatihan model v2.
    processor = TextPreprocessor(translate_enabled=False)
    semi_clean = processor.semi_clean_pipeline(text)
    return processor.final_clean_pipeline(semi_clean)


def parse_relative_time(value):
    text = str(value).lower().replace("diedit", "").replace("edited", "").strip()
    if any(x in text for x in ["baru", "just", "jam", "hour", "menit", "minute"]):
        return 0, "Baru saja"
    equivalents = [("hari", "day", 1, "Hari"), ("minggu", "week", 7, "Minggu"), ("bulan", "month", 30, "Bulan"), ("tahun", "year", 365, "Tahun")]
    for ind, eng, days, label in equivalents:
        if ind in text or eng in text:
            if text.startswith("se") or text.startswith("a "):
                number = 1
            else:
                found = re.findall(r"\d+", text)
                number = int(found[0]) if found else 1
            return number * days, f"{number} {label} lalu"
    return 0, "Baru saja"


@st.cache_data(ttl="1d")
def load_data():
    path = ACTIVE_DATASET_PATH
    if not os.path.exists(path):
        return pd.DataFrame()
    data = pd.read_csv(path)
    data = data.rename(columns={"location": "pelabuhan", "text": "review_text"})
    data["review_rating"] = data["rating"].astype(str).str.extract(r"(\d+)").astype(float)
    periods = data["time"].apply(parse_relative_time)
    data["days_ago"] = periods.apply(lambda pair: pair[0])
    data["periode_rel"] = periods.apply(lambda pair: pair[1])

    def to_list(value):
        if pd.isna(value) or not str(value).strip():
            return []
        try:
            return ast.literal_eval(value) if str(value).strip().startswith("[") else [str(value)]
        except (ValueError, SyntaxError):
            return []

    data["aspects"] = data.get("aspects", pd.Series([[]] * len(data))).apply(to_list)
    data["sentiment"] = data.get("sentiment", "NETRAL").astype(str).str.upper()
    return data


@st.cache_resource
def load_model():
    try:
        return joblib.load(ACTIVE_MODEL_PATH), joblib.load(ACTIVE_VECTORIZER_PATH)
    except FileNotFoundError:
        return None, None


df_full = load_data()
svm_model, vectorizer = load_model()
if df_full.empty:
    st.error("Dataset dashboard belum tersedia. Jalankan `preprocessing/prepare_dashboard_dataset_v2.py`.")
    st.stop()


def page_heading(eyebrow, title, description):
    st.markdown(f"<p class='eyebrow'>{eyebrow}</p><h1>{title}</h1><p class='page-description'>{description}</p>", unsafe_allow_html=True)


def filter_panel(df, key):
    ports = sorted(df["pelabuhan"].dropna().unique())
    periods = df[["periode_rel", "days_ago"]].drop_duplicates().sort_values("days_ago", ascending=False)["periode_rel"].tolist()
    with st.container():
        st.markdown("<div class='eyebrow'>Filter Data Ulasan Terpadu</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns([2.1, 1.35, 1.35, .85])
        selected_ports = c1.multiselect("Pilih Pelabuhan", ports, default=ports, key=f"ports_{key}")
        selected_period = c2.selectbox("Perkiraan Periode Ulasan", ["Semua Periode"] + periods, key=f"period_{key}")
        selected_sentiment = c3.selectbox("Kategori Sentimen", ["Semua Sentimen", "POSITIF", "NETRAL", "NEGATIF"], key=f"sent_{key}")
        c4.button("Terapkan Filter", type="primary", key=f"apply_{key}", use_container_width=True)
    result = df[df["pelabuhan"].isin(selected_ports)].copy()
    if selected_period != "Semua Periode":
        result = result[result["periode_rel"] == selected_period]
    if selected_sentiment != "Semua Sentimen":
        result = result[result["sentiment"] == selected_sentiment]
    return result


def card_title(title, subtitle):
    st.subheader(title)
    st.markdown(f"<p class='card-caption'>{subtitle}</p>", unsafe_allow_html=True)


def calculate_metrics(df):
    total = len(df)
    avg = df["review_rating"].mean() if total else 0
    counts = df["sentiment"].value_counts()
    pos, neu, neg = (int(counts.get(x, 0)) for x in ["POSITIF", "NETRAL", "NEGATIF"])
    pos_pct = (pos / total * 100) if total else 0
    best = df.groupby("pelabuhan")["review_rating"].mean().sort_values(ascending=False)
    best_text = f"Tertinggi {best.index[0]} ({best.iloc[0]:.2f}★)" if not best.empty else "Belum ada data"
    return total, avg, pos_pct, pos, neu, neg, best_text


def render_visualisasi():
    page_heading("Analitik ulasan penumpang", "Visualisasi Data", "Ringkasan pola ulasan, rating, sentimen, dan aspek layanan pada terminal ferry Batam.")
    df = filter_panel(df_full, "overview")
    if df.empty:
        st.warning("Tidak ada data yang cocok dengan filter saat ini.")
        return
    total, avg, pos_pct, pos, neu, neg, best_text = calculate_metrics(df)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='metric-top'>Total Ulasan Final <span class='metric-icon'>▤</span></div><div class='metric-value'>{total:,}</div><div class='metric-detail'>Ulasan bersih yang siap dianalisis sistem.</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div class='metric-top'>Rata-rata Rating Pelabuhan <span class='metric-icon' style='background:#FFF7E6;color:#D97706'>★</span></div><div class='metric-value'>{avg:.1f}<span style='font:500 .82rem Inter;color:#64748B'> / 5.0</span></div><div class='metric-detail'>{best_text}</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div class='metric-top'>Distribusi Sentimen <span class='metric-icon' style='background:#ECFDF3;color:#15803D'>◔</span></div><div class='metric-value metric-green'>{pos_pct:.1f}%</div><div class='metric-detail'>Positif {pos:,} · Netral {neu:,} · Negatif {neg:,}</div></div>", unsafe_allow_html=True)

    st.markdown(f"""<div class="source-card"><div class="source-visual"><span class="source-label">Terminal Ferry Batam</span></div><div class="source-visual alt"><span class="source-label">Google Maps Reviews</span></div><div class="source-text"><p class="eyebrow">Sumber Data Penelitian</p><h3>Ulasan publik Google Maps hasil scraping</h3><p>Dataset terdiri dari {len(df):,} ulasan terfilter yang telah melalui pembersihan duplikasi, normalisasi teks, dan ekstraksi aspek sebelum dianalisis oleh SVM.</p></div></div>""", unsafe_allow_html=True)

    port_stats = df.groupby("pelabuhan", as_index=False).agg(Volume=("review_text", "size"), Rating=("review_rating", "mean"))
    left, right = st.columns(2)
    with left, st.container(border=True):
        card_title("Popularitas Pelabuhan", "Volume ulasan yang terkumpul pada setiap terminal.")
        order = port_stats.sort_values("Volume")
        chart = px.bar(order, x="Volume", y="pelabuhan", orientation="h", text="Volume", color="pelabuhan", color_discrete_sequence=["#144272", "#2C9FA3", "#4F46E5", "#15803D", "#64748B"])
        chart.update_layout(height=340, showlegend=False, margin=dict(l=0, r=10, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
        chart.update_xaxes(gridcolor="#E2E8F0"); chart.update_yaxes(title=None)
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    with right, st.container(border=True):
        card_title("Rating vs. Volume Ulasan", "Perbandingan tingkat rating dan jumlah ulasan per terminal.")
        chart = px.scatter(port_stats, x="Volume", y="Rating", size="Volume", color="pelabuhan", hover_name="pelabuhan", size_max=42, color_discrete_sequence=["#144272", "#2C9FA3", "#4F46E5", "#15803D", "#64748B"])
        chart.update_layout(height=340, showlegend=False, margin=dict(l=0, r=10, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
        chart.update_xaxes(gridcolor="#E2E8F0", title="Jumlah ulasan"); chart.update_yaxes(range=[1, 5.2], gridcolor="#E2E8F0", title="Rata-rata rating")
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        card_title("Tren Volume Ulasan Berdasarkan Periode Relatif", "Google Maps menyediakan waktu ulasan dalam format relatif; grafik menampilkan estimasi kategori periode.")
        trend = df.groupby(["periode_rel", "days_ago"]).size().reset_index(name="Jumlah Ulasan").sort_values("days_ago", ascending=False)
        chart = px.line(trend, x="periode_rel", y="Jumlah Ulasan", markers=True, color_discrete_sequence=["#144272"])
        chart.update_layout(height=320, margin=dict(l=0, r=10, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
        chart.update_xaxes(categoryorder="array", categoryarray=trend["periode_rel"].tolist(), title=None, showgrid=False, tickangle=-30); chart.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns(2)
    with left, st.container(border=True):
        card_title("Sentimen per Pelabuhan", "Komposisi klasifikasi Positif, Netral, dan Negatif.")
        sentiment = pd.crosstab(df["pelabuhan"], df["sentiment"], normalize="index").mul(100).reset_index()
        columns = [x for x in ["POSITIF", "NETRAL", "NEGATIF"] if x in sentiment.columns]
        chart = px.bar(sentiment, y="pelabuhan", x=columns, orientation="h", barmode="stack", color_discrete_map={"POSITIF":"#15803D", "NETRAL":"#64748B", "NEGATIF":"#DC2626"})
        chart.update_layout(height=330, legend_title=None, margin=dict(l=0, r=10, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
        chart.update_xaxes(range=[0,100], ticksuffix="%", gridcolor="#E2E8F0"); chart.update_yaxes(title=None)
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    with right, st.container(border=True):
        card_title("Distribusi Topik Aspek Layanan", "Aspek yang paling sering muncul pada ulasan penumpang.")
        aspects = df[["aspects"]].explode("aspects").dropna()
        aspects = aspects[aspects["aspects"].astype(str).str.strip() != ""]
        if aspects.empty:
            st.info("Aspek layanan belum tersedia.")
        else:
            aspect_count = aspects["aspects"].value_counts().head(8).sort_values().rename_axis("Aspek").reset_index(name="Jumlah")
            chart = px.bar(aspect_count, x="Jumlah", y="Aspek", orientation="h", text="Jumlah", color_discrete_sequence=["#2C9FA3"])
            chart.update_layout(height=330, showlegend=False, margin=dict(l=0, r=10, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
            chart.update_xaxes(gridcolor="#E2E8F0"); chart.update_yaxes(title=None)
            st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})

    negative = df[df["review_rating"] <= 2]
    counts_by_port = negative["pelabuhan"].value_counts()
    aspects_negative = negative[["aspects"]].explode("aspects").dropna()["aspects"].value_counts()
    top_port = counts_by_port.index[0] if not counts_by_port.empty else "-"
    top_port_count = int(counts_by_port.iloc[0]) if not counts_by_port.empty else 0
    top_aspect = aspects_negative.index[0] if not aspects_negative.empty else "-"
    st.subheader("Ringkasan Fakta Data Terfilter")
    n1, n2, n3 = st.columns(3)
    n1.markdown(f"<div class='stat-note'><h4>Keluhan terbanyak</h4><p>{top_port} memiliki {top_port_count:,} ulasan rating 1–2 pada data terfilter.</p></div>", unsafe_allow_html=True)
    n2.markdown(f"<div class='stat-note'><h4>Aspek yang perlu diperhatikan</h4><p>{top_aspect} paling sering muncul pada kelompok keluhan penumpang.</p></div>", unsafe_allow_html=True)
    n3.markdown(f"<div class='stat-note'><h4>Terminal dengan rating tertinggi</h4><p>{best_text}. Data ini berubah sesuai filter yang dipilih.</p></div>", unsafe_allow_html=True)


def render_data_ulasan():
    page_heading("Korpus terkurasi", "Data Ulasan", "Telusuri ulasan publik Google Maps, rating, hasil klasifikasi sentimen, serta aspek layanan yang terdeteksi.")
    df = filter_panel(df_full, "reviews")
    keyword = st.text_input("Pencarian kata kunci", placeholder="Contoh: antre, toilet, pelayanan", key="keyword_reviews")
    if keyword:
        df = df[df["review_text"].str.contains(keyword, case=False, na=False)]
    summary = st.columns(4)
    for column, label, value in zip(summary, ["Total Ulasan", "Positif", "Netral", "Negatif"], [len(df), (df.sentiment == "POSITIF").sum(), (df.sentiment == "NETRAL").sum(), (df.sentiment == "NEGATIF").sum()]):
        column.metric(label, f"{value:,}")
    display = df[["pelabuhan", "review_rating", "review_text", "sentiment", "aspects", "periode_rel"]].copy()
    display.columns = ["Pelabuhan", "Rating", "Teks Ulasan", "Sentimen SVM", "Aspek Layanan", "Periode Relatif"]
    display["Aspek Layanan"] = display["Aspek Layanan"].apply(lambda x: ", ".join(x) if isinstance(x, list) else "-")
    st.dataframe(display, use_container_width=True, hide_index=True, height=600)
    st.caption(f"Menampilkan {len(display):,} ulasan dari korpus terfilter.")


def render_wordcloud_heatmap():
    page_heading("Eksplorasi korpus", "WordCloud & Heatmap", "Eksplorasi kata dominan serta persebaran keluhan berdasarkan terminal dan periode relatif.")
    df = filter_panel(df_full, "explore")
    left, right = st.columns(2)
    with left, st.container(border=True):
        card_title("WordCloud Ulasan Penumpang", "Semakin besar kata, semakin sering kata tersebut muncul di korpus.")
        text_column = "wordcloud_text" if "wordcloud_text" in df.columns else "final_text"
        corpus = " ".join(df[text_column].dropna().astype(str))
        if corpus.strip():
            cloud = WordCloud(width=1100, height=620, background_color="white", colormap="viridis", collocations=False).generate(corpus)
            fig, ax = plt.subplots(figsize=(11, 6)); ax.imshow(cloud, interpolation="bilinear"); ax.axis("off")
            st.pyplot(fig, use_container_width=True); plt.close(fig)
    with right, st.container(border=True):
        card_title("Heatmap Distribusi Keluhan", "Jumlah ulasan rating 1–2 pada setiap pelabuhan dan periode.")
        negative = df[df["review_rating"] <= 2]
        heatmap = pd.crosstab(negative["pelabuhan"], negative["periode_rel"])
        ordered = df[["periode_rel", "days_ago"]].drop_duplicates().sort_values("days_ago", ascending=False)["periode_rel"]
        heatmap = heatmap.reindex(columns=[x for x in ordered if x in heatmap.columns], fill_value=0)
        if heatmap.empty:
            st.info("Tidak ada keluhan pada data yang dipilih.")
        else:
            fig, ax = plt.subplots(figsize=(11, 6)); sns.heatmap(heatmap, cmap="Reds", annot=True, fmt="d", linewidths=.5, linecolor="white", ax=ax)
            ax.set_xlabel("Periode relatif"); ax.set_ylabel("Pelabuhan"); plt.xticks(rotation=35, ha="right")
            st.pyplot(fig, use_container_width=True); plt.close(fig)


def normalise_prediction(prediction):
    value = str(prediction).upper()
    return {"0":"NEGATIF", "1":"NETRAL", "2":"POSITIF", "-1":"NEGATIF"}.get(value, value)


def render_prediction():
    page_heading("Inference engine", "Prediksi Sentimen (SVM)", "Masukkan satu ulasan untuk melihat prediksi model SVM beserta estimasi probabilitas tiga kelas.")
    if svm_model is None or vectorizer is None:
        st.error("Model SVM atau TF-IDF vectorizer belum tersedia.")
        return
    left, right = st.columns([1.18, .82])
    with left, st.container(border=True):
        st.subheader("Input Ulasan Penumpang")
        st.caption("Ketik atau ubah contoh ulasan terkait layanan pelabuhan.")
        sample = st.selectbox("Pilih contoh", ["Tulis sendiri", "Positif: petugas ramah dan terminal bersih", "Negatif: antrean loket lama dan ruang tunggu panas", "Netral: fasilitas cukup lengkap tetapi perlu perawatan"])
        default = "" if sample == "Tulis sendiri" else sample.split(": ", 1)[1]
        text = st.text_area("Teks ulasan", value=default, height=180, max_chars=1500, placeholder="Tulis ulasan penumpang di sini...")
        analyze = st.button("Analisis Ulasan (SVM)", type="primary", use_container_width=True)
    with right, st.container(border=True):
        st.subheader("Arsitektur Model")
        st.markdown("**Kernel:** Linear SVM (C=1.0)  \n**Ekstraksi fitur:** TF-IDF unigram & bigram  \n**Maksimum fitur:** 5.000  \n**Preprocessing:** case folding, cleansing, stopword removal, stemming")
    if analyze:
        if not text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
            return
        clean = preprocess_text(text)
        vector = vectorizer.transform([clean])
        prediction = normalise_prediction(svm_model.predict(vector)[0])
        probabilities = svm_model.predict_proba(vector)[0] if hasattr(svm_model, "predict_proba") else None
        color = {"POSITIF":"#15803D", "NETRAL":"#64748B", "NEGATIF":"#DC2626"}.get(prediction, "#144272")
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown(f"<p class='eyebrow'>Hasil klasifikasi SVM</p><div style='font:800 2rem Plus Jakarta Sans;color:{color}'>{prediction}</div><p class='card-caption'>Teks bersih: <code>{clean}</code></p>", unsafe_allow_html=True)
        with b, st.container(border=True):
            st.subheader("Distribusi Probabilitas")
            if probabilities is not None:
                for label, value in zip(svm_model.classes_, probabilities):
                    st.progress(float(value), text=f"{normalise_prediction(label).title()}: {value:.1%}")


def render_evaluasi():
    page_heading("Validasi model", "Evaluasi Kinerja Model SVM", "Metrik performa yang tersimpan dari pelatihan model terakhir dan visualisasi confusion matrix.")
    path = ACTIVE_METRICS_PATH
    if not os.path.exists(path):
        st.warning("File metrik evaluasi belum tersedia. Jalankan pelatihan model terlebih dahulu.")
        return
    with open(path, encoding="utf-8") as file:
        metrics = json.load(file)
    cols = st.columns(4)
    metric_keys = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    for column, label, key in zip(cols, ["Akurasi", "Precision", "Recall", "F1-Score"], metric_keys):
        column.metric(label, f"{metrics.get(key, 0):.1%}")
    matrix = np.array(metrics.get("confusion_matrix", []))
    if matrix.size:
        left, right = st.columns([1.25, .75])
        with left, st.container(border=True):
            card_title("Matriks Konfusi", "Baris menunjukkan kelas aktual; kolom menunjukkan hasil prediksi model.")
            fig, ax = plt.subplots(figsize=(8, 5)); labels = metrics.get("labels", ["NEGATIF", "NETRAL", "POSITIF"])
            sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); st.pyplot(fig, use_container_width=True); plt.close(fig)
        with right, st.container(border=True):
            st.subheader("Catatan Evaluasi")
            st.markdown("Baseline model v2 dievaluasi dengan pembagian data latih/uji 80:20. Label awal berasal dari rating bintang, sehingga hasil evaluasi perlu dibaca sebagai baseline dan dilengkapi audit label manual.")


with st.sidebar:
    st.markdown("<div class='brand'><div class='brand-title'>⚓ SIPelabuhan</div><div class='brand-subtitle'>Ferry Batam (D3 AI PBL)</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='side-caption'>Menu Utama</div>", unsafe_allow_html=True)
    menu = [
        ("visual", "Visualisasi Data", ":material/dashboard:"),
        ("reviews", "Data Ulasan", ":material/table_chart:"),
        ("explore", "WordCloud & Heatmap", ":material/cloud:"),
        ("predict", "Prediksi Sentimen (SVM)", ":material/psychology:"),
        ("evaluate", "Evaluasi Model", ":material/analytics:"),
    ]
    if "active_page" not in st.session_state:
        st.session_state.active_page = "visual"
    for page_id, label, icon in menu:
        if st.button(label, icon=icon, key=f"nav_{page_id}", use_container_width=True,
                     type="primary" if st.session_state.active_page == page_id else "secondary"):
            st.session_state.active_page = page_id
            st.rerun()
    if st.button("Segarkan Tampilan", icon=":material/refresh:", key="refresh_ui", use_container_width=True):
        st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
    st.markdown("<div class='team-card'><b>🤖 Tim Peneliti AI</b><br><span>● Online / Streamlit</span></div>", unsafe_allow_html=True)


pages = {"visual": render_visualisasi, "reviews": render_data_ulasan, "explore": render_wordcloud_heatmap, "predict": render_prediction, "evaluate": render_evaluasi}
pages[st.session_state.active_page]()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import os
import PIL.Image as PILImage
from datetime import datetime, timedelta
import plotly.express as px
from deep_translator import GoogleTranslator
import math
import joblib
import numpy as np
import json
import ast

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory, StopWordRemover, ArrayDictionary
from config import DATA_PROCESSED
from aspect.summary import AspectSummarizer

sns.set_theme(style="whitegrid")
sns.set_palette("Blues_d")

st.set_page_config(
    page_title="Dashboard Analisis Pelabuhan", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

responsive_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600;700&display=swap');

    :root {
        --ocean-deep: #0A2647;
        --ocean-mid: #144272;
        --tide-teal: #2C9FA3;
        --foam: #EAF6F6;
        --sand: #F7FAFC;
        --ink: #17293D;
        --muted: #64748B;
        --card-shadow: 0 4px 18px rgba(10, 38, 71, 0.08);
        --card-shadow-hover: 0 10px 28px rgba(10, 38, 71, 0.16);
    }

    .stApp { background: linear-gradient(180deg, var(--foam) 0%, var(--sand) 55%, #FFFFFF 100%); font-family: 'Inter', sans-serif; color: var(--ink); }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 { font-family: 'Sora', sans-serif !important; color: var(--ocean-deep); letter-spacing: -0.01em; }
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; padding-left: clamp(0.75rem, 3vw, 2.5rem); padding-right: clamp(0.75rem, 3vw, 2.5rem); max-width: 1440px; }
    #MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
    header[data-testid="stHeader"] { background: transparent; visibility: visible !important; height: 3.5rem; }
    /* Kontrol ini muncul ketika sidebar dalam keadaan tertutup. */
    [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {
        display: flex !important; visibility: visible !important; opacity: 1 !important;
        position: fixed !important; top: .65rem; left: .65rem; z-index: 999999 !important;
        background: #0A2647 !important; color: white !important;
        border: 1px solid #1B4372 !important; border-radius: 8px !important;
        box-shadow: 0 3px 10px rgba(10,38,71,.2) !important;
    }
    [data-testid="collapsedControl"] *, [data-testid="stSidebarCollapsedControl"] * { color: white !important; }
    /* Desktop: sidebar selalu tampil. Mobile: kembali ke perilaku hamburger bawaan Streamlit. */
    @media (min-width: 769px) {
        section[data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 18rem !important;
            max-width: 18rem !important;
            transform: translateX(0) !important;
            visibility: visible !important;
        }
        [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
    }
    @media (max-width: 768px) {
        [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {
            position: static !important; display: flex !important;
        }
    }
    hr { border: none; height: 1px; background: linear-gradient(90deg, transparent, rgba(10,38,71,0.15), transparent); margin: 1.6rem 0; }
    ::selection { background: var(--tide-teal); color: white; }

    @keyframes tideShift { 0%, 100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
    @keyframes fadeInUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    
    .hero-banner {
        position: relative; overflow: hidden; background: linear-gradient(120deg, var(--ocean-deep) 0%, var(--ocean-mid) 45%, var(--tide-teal) 100%);
        background-size: 200% 200%; animation: tideShift 14s ease-in-out infinite; border-radius: 20px;
        padding: clamp(1.1rem, 4vw, 2rem) clamp(1.2rem, 4vw, 2.4rem) clamp(1.6rem, 5vw, 2.6rem); margin-bottom: 1.3rem; box-shadow: var(--card-shadow); color: white;
    }
    .hero-banner::after { content: "⚓"; position: absolute; right: 0.5rem; top: -1.2rem; font-size: clamp(4rem, 12vw, 7rem); opacity: 0.10; }
    .hero-title { font-family: 'Sora', sans-serif !important; font-weight: 700; font-size: clamp(1.3rem, 3.6vw, 2.1rem); margin: 0; line-height: 1.25; color: white !important; position: relative; z-index: 1; }
    .hero-subtitle { font-size: clamp(0.78rem, 2vw, 0.98rem); opacity: 0.92; margin-top: 0.35rem; font-weight: 400; position: relative; z-index: 1; }

    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 0.4rem; }
    .kpi-card { background: white; border-radius: 16px; padding: 1.1rem 1.3rem; box-shadow: var(--card-shadow); border: 1px solid rgba(10,38,71,0.06); display: flex; align-items: center; gap: 0.9rem; transition: transform 0.25s ease, box-shadow 0.25s ease; animation: fadeInUp 0.5s ease-out both; }
    .kpi-card:hover { transform: translateY(-3px); box-shadow: var(--card-shadow-hover); }
    .kpi-icon { flex-shrink: 0; width: 48px; height: 48px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.5rem; background: linear-gradient(135deg, var(--ocean-mid), var(--tide-teal)); }
    .kpi-label { font-size: clamp(0.68rem, 1.8vw, 0.8rem); color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 0.15rem; }
    .kpi-value { font-family: 'IBM Plex Mono', monospace; font-size: clamp(1.2rem, 3.2vw, 1.65rem); font-weight: 600; color: var(--ocean-deep); }

    div[data-testid="metric-container"] { background: white; border-radius: 14px; padding: 0.9rem 1.1rem; box-shadow: var(--card-shadow); border: 1px solid rgba(10,38,71,0.06); }
    div[data-testid="metric-container"] > div > div { font-family: 'IBM Plex Mono', monospace; font-size: clamp(1.05rem, 2.8vw, 1.5rem) !important; word-wrap: break-word; color: var(--ocean-deep); }
    div[data-testid="metric-container"] label { color: var(--muted) !important; }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; overflow-x: auto; flex-wrap: nowrap; background: var(--foam); padding: 6px; border-radius: 14px; }
    .stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 0.55rem 1.1rem; font-weight: 600; font-size: clamp(0.76rem, 2vw, 0.92rem); white-space: nowrap; transition: all 0.2s ease; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, var(--ocean-deep), var(--tide-teal)) !important; color: white !important; }

    .stButton>button { border-radius: 10px; font-weight: 600; min-height: 42px; border: 1px solid rgba(10,38,71,0.15); transition: all 0.2s ease; margin-top: 0; margin-bottom: 0.5rem; }
    .stButton>button:hover { border-color: var(--tide-teal); color: var(--tide-teal); transform: translateY(-1px); box-shadow: 0 4px 10px rgba(44,159,163,0.18); }
    .stButton>button[kind="primary"] { background: linear-gradient(135deg, var(--ocean-deep), var(--tide-teal)) !important; border: none !important; color: white !important; }

    .stProgress > div > div > div { border-radius: 10px; background-color: #E3ECEF; }
    .stProgress > div > div > div > div { background: linear-gradient(90deg, var(--ocean-mid), var(--tide-teal)); border-radius: 10px; }

    section[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--foam) 0%, #DCEEF0 100%); border-right: 1px solid rgba(10,38,71,0.08); }
    span[data-baseweb="tag"] { background-color: var(--tide-teal) !important; }

    .insight-card { background: white; border-radius: 14px; padding: 1rem 1.3rem; box-shadow: var(--card-shadow); border-left: 4px solid var(--tide-teal); margin-bottom: 0.7rem; font-size: clamp(0.8rem, 1.9vw, 0.94rem); line-height: 1.65; color: var(--ink); animation: fadeInUp 0.5s ease-out both; }
    [data-testid="stExpander"] { border-radius: 14px !important; overflow: hidden; border: 1px solid rgba(10,38,71,0.08) !important; }

    @media (max-width: 992px) { .kpi-grid { grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); } }
    /* Redesign Sprint 2: Light Maritime navigation */
    .stApp { background: #F7FAFC; }
    .stApp, .stApp * { color-scheme: light; }
    /* Kunci input native Streamlit ke tampilan terang meskipun Chrome memakai Dark Mode. */
    .stApp textarea, .stApp input, .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="input"] > div {
        background-color: #FFFFFF !important;
        color: #17293D !important;
        border-color: #DCE7ED !important;
    }
    .stApp textarea, .stApp input { caret-color: #144272 !important; }
    .stApp textarea::placeholder, .stApp input::placeholder { color: #94A3B8 !important; opacity: 1; }
    .stApp [data-baseweb="select"] *, .stApp [data-baseweb="input"] * { color: #17293D !important; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'Sora', sans-serif !important; color: #17293D; }
    .block-container { max-width: 1440px; padding-top: 1.6rem; }
    .page-eyebrow { color: #2C9FA3; font-size: .7rem; letter-spacing: .12em; font-weight: 700; text-transform: uppercase; margin-bottom: .25rem; }
    .page-description { color: #64748B; margin-top: -.25rem; margin-bottom: 1.4rem; max-width: 780px; }
    .section-card { background: #FFFFFF; border: 1px solid #DCE7ED; border-radius: 14px; padding: 1.25rem; box-shadow: 0 2px 8px rgba(10,38,71,.04); }
    /* st.markdown tidak dapat membungkus komponen Streamlit di dalam satu div HTML.
       Sembunyikan wrapper kosong agar tidak menghasilkan garis kartu tanpa isi. */
    .section-card:empty { display: none; }
    /* Streamlit menutup HTML di setiap st.markdown; div kosong ini tidak perlu dirender. */
    .section-card:empty { display: none; }
    .section-caption { color: #64748B; font-size: .82rem; margin-top: -.35rem; margin-bottom: .85rem; }
    .dashboard-kpis { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: 1.15rem 0; }
    .dashboard-kpi { background: #FFFFFF; border: 1px solid #DCE7ED; border-radius: 12px; padding: 1.1rem; min-height: 138px; box-sizing: border-box; box-shadow: 0 2px 8px rgba(10,38,71,.04); }
    .dashboard-kpi__top { display: flex; align-items: start; justify-content: space-between; gap: .5rem; }
    .dashboard-kpi__label { color: #64748B; font-size: .67rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; }
    .dashboard-kpi__icon { width: 30px; height: 30px; display: grid; place-items: center; border-radius: 8px; font-size: 1rem; }
    .dashboard-kpi__value { color: #17293D; font-family: 'Sora', sans-serif; font-size: 2rem; font-weight: 700; letter-spacing: -.04em; margin-top: .35rem; }
    .dashboard-kpi__detail { color: #64748B; font-size: .76rem; border-top: 1px solid #E2E8F0; margin-top: .7rem; padding-top: .55rem; line-height: 1.35; }
    .source-overview { display: grid; grid-template-columns: 1.15fr 1.15fr 1.4fr; gap: .75rem; padding: .85rem; background: #FFFFFF; border: 1px solid #DCE7ED; border-radius: 12px; margin: 1rem 0 1.4rem; box-shadow: 0 2px 8px rgba(10,38,71,.04); }
    .source-image { min-height: 118px; border-radius: 9px; background: linear-gradient(135deg, #0A2647, #144272 55%, #2C9FA3); position: relative; overflow: hidden; }
    .source-image::after { content: '⚓'; position: absolute; color: rgba(255,255,255,.14); font-size: 5rem; right: 1rem; top: 1rem; }
    .source-image span { position: absolute; left: .7rem; bottom: .7rem; color: white; background: rgba(10,38,71,.8); border-radius: 5px; font-size: .7rem; font-weight: 600; padding: .28rem .45rem; z-index: 1; }
    .source-overview__content { align-self: center; padding: .35rem .45rem; }
    .source-overview__eyebrow { color: #2C9FA3; font-size: .65rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
    .source-overview__title { color: #17293D; font-family: 'Sora', sans-serif; font-size: 1rem; font-weight: 700; margin: .3rem 0; }
    .source-overview__text { color: #64748B; font-size: .78rem; line-height: 1.45; margin: 0; }
    section[data-testid="stSidebar"] { background: #0A2647; border-right: 1px solid #153a66; min-width: 18rem !important; }
    section[data-testid="stSidebar"] * { color: #E5EEF8; }
    section[data-testid="stSidebar"] .stRadio label { padding: .58rem .7rem; border-radius: 8px; margin: .08rem 0; }
    /* Hilangkan indikator lingkaran default BaseWeb dari st.radio. */
    section[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child,
    section[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child > div,
    section[data-testid="stSidebar"] [data-baseweb="radio"] input[type="radio"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="radio"] > div:last-child { margin-left: 0 !important; }
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) { background: #DCEBFF; }
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) p { color: #144272 !important; font-weight: 700; }
    section[data-testid="stSidebar"] .stRadio label:hover { background: #13355e; }
    section[data-testid="stSidebar"] .stButton > button {
        background: #0E315A !important; color: #E5EEF8 !important;
        border: 1px solid #1B4372 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover { background: #13355E !important; color: white !important; }
    .sidebar-brand {
        position: sticky; top: 0; z-index: 20; background: #0A2647;
        padding: .6rem 0 1rem; border-bottom: 1px solid #1b4372; margin-bottom: 1rem;
    }
    .sidebar-brand h2 { color: white !important; font-size: 1.2rem !important; margin: 0 !important; }
    .sidebar-brand p { color: #B7C8DC !important; font-size: .75rem; margin: .1rem 0 0 !important; }
    .sidebar-caption { color: #8FA7C2 !important; text-transform: uppercase; letter-spacing: .1em; font-size: .68rem; font-weight: 700; margin: .9rem 0 .35rem; }
    .team-card { margin-top: 2rem; border: 1px solid #1b4372; background: #0e315a; border-radius: 10px; padding: .75rem; font-size: .78rem; color: white; }
    @media (max-width: 800px) { .dashboard-kpis, .source-overview { grid-template-columns: 1fr; } }
    @media (max-width: 640px) { .block-container { padding-left: 0.6rem; padding-right: 0.6rem; padding-top: 0.8rem; } .kpi-grid { grid-template-columns: 1fr; gap: 0.65rem; } .hero-banner { border-radius: 14px; } .stTabs [data-baseweb="tab"] { padding: 0.45rem 0.75rem; } }
</style>
"""
st.markdown(responsive_css, unsafe_allow_html=True)

# ==========================================
# FUNGSI POP-UP DIAGRAM BESAR
# ==========================================
@st.dialog("Tampilan Diagram Diperbesar", width="large")
def show_large_plot(fig=None, plot_type="pyplot", extra_data=None):
    if plot_type == "pyplot" and fig is not None:
        st.pyplot(fig, use_container_width=True)
    elif plot_type == "plotly" and fig is not None:
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)
    elif plot_type == "heatmap_khusus" and extra_data is not None:
        pivot_data = extra_data['pivot']
        fig_large, ax_large = plt.subplots(figsize=(20, 8)) 
        sns.heatmap(pivot_data, cmap='Reds', annot=True, fmt='d', 
                    linewidths=1.5, linecolor='white', ax=ax_large, annot_kws={"size": 12, "weight": "bold"})
        ax_large.set_xlabel("Periode Ulasan (Google Maps)", fontsize=14, fontweight='bold', labelpad=15)
        ax_large.set_ylabel("Terminal Pelabuhan", fontsize=14, fontweight='bold', labelpad=15)
        plt.setp(ax_large.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=12, fontweight='bold')
        plt.setp(ax_large.get_yticklabels(), rotation=0, fontsize=12, fontweight='bold')
        sns.despine(left=True, bottom=True)
        fig_large.tight_layout()
        st.pyplot(fig_large, use_container_width=True)

# ==========================================
# PREPROCESSING & LOAD DATA
# ==========================================
@st.cache_resource
def init_preprocessing_tools():
    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()
    stopword_factory = StopWordRemoverFactory()
    default_stopwords = stopword_factory.get_stop_words()
    
    # Custom stopwords hanya digunakan untuk pemrosesan teks uji SVM real-time
    custom_stopwords = [
        'menjadi', 'kemudian', 'selama', 'untuk', 'utk', 'dari', 'pada', 'di', 'ke', 'dengan', 'dalam', 'yang', 'dan', 'atau', 'tapi',
        'saya', 'kami', 'kita', 'mereka', 'orang', 'orang-orang', 'org', 'tiba', 'kedatangan', 'berangkat', 'keberangkatan', 'perjalanan', 'waktu', 'jadwal', 'hari', 'pagi', 'malam',
        'lakukan', 'melakukan', 'ambil', 'mengambil', 'beri', 'memberikan', 'minta', 'bertanya', 'tahu', 'lihat', 'melihat', 'pakai', 'pake', 'bilang', 'kata', 'mengatakan', 'miliki', 'punya', 'ada',
        'batam', 'nongsa', 'karimun', 'dumai', 'kepri', 'johor', 'singapura', 'pelabuhan', 'terminal', 'dermaga', 'pintu', 'jalur', 'rute',
        'kapal', 'fery', 'boat', 'angkutan', 'taksi', 'ojek', 'kendaraan', 'bus', 'hotel', 'toko', 'mall', 'mal', 'restoran', 'warung', 'toilet', 'parkir', 'parkiran',
        'terlalu', 'sangat', 'cukup', 'banyak', 'terus', 'pas', 'sendiri', 'imigrasi', 'petugas', 'staf', 'bea cukai', 'porter', 'tiket', 'proses', 'sistem', 'renovasi', 'antrian', 'antrean', 'covid',
        'error', 'server', 'please', 'try', 'later', 'that', 'there', 'know', 'nya', 'yg', 'aja', 'udah', 'karena', 'kalau', 'buat',
        's', '500', '1500', 'laku', 'tuju', 'antar', 'hubung', 'guna', 'makin', 'dulu', 'bandara', 'changi', 'tanah', 'merah', 'resort', 'front', 'harbourfront', 'mega', 'megamall',
        'menyeberang', 'nyebrang', 'lewat', 'langsung', 'pengalaman', 'lainnya', 'biasanya', 'sebelumnya', 'akhirnya', 'memiliki', 'terdapat', 'tersedia', 'pilihan', 'berada', 'macam',
        'dah', 'sdh', 'tersebut', 'merupakan', 'terjadi', 'diberikan', 'kembali', 'terasa', 'terlihat', 'termasuk', 'terhadap', 'melalui', 'sehingga', 'menang', 'pekan', 'anak', 'kamu',
        'namun', 'maupun', 'malah', 'padahal', 'meski', 'meskipun', 'mulai', 'tetap', 'sama', 'bagian', 'sebuah', 'suatu', 'setiap', 'seluruh',
        'disini', 'disana', 'disitu', 'demikian', 'berikut', 'umumnya', 'memang', 'bahkan', 'hampir', 'kadang', 'sering',
        'awalnya', 'nantinya', 'sekedar', 'sekadar', 'tentang', 'antara', 'hingga', 'serta', 'yakni', 'yaitu', 'adapun', 'merasa', 'mohon'
    ]
    all_stopwords = default_stopwords + custom_stopwords
    dictionary = ArrayDictionary(all_stopwords)
    stopword_remover = StopWordRemover(dictionary)
    return stemmer, stopword_remover

stemmer, stopword_remover = init_preprocessing_tools()

def preprocess_text_svm(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text).strip()
    text = stopword_remover.remove(text)
    text = stemmer.stem(text)
    return text

@st.cache_data(ttl="1d")
def load_logo():
    logo_path = 'image_0.png' 
    try:
        return PILImage.open(logo_path)
    except FileNotFoundError:
        return "https://www.polibatam.ac.id/wp-content/uploads/2024/01/cropped-cropped-cropped-02_Logo_1_Utama_Polibatam_Horizontal@2x.png"

logo_polibatam = load_logo()

def parse_gmaps_time(time_str):
    # Anchor date untuk pembatasan filter tanggal di sidebar
    now = datetime(2026, 9, 20)
    if pd.isna(time_str) or str(time_str).strip() == "": return now
    time_str = str(time_str).lower()
    
    if any(x in time_str for x in ['sebulan', 'a month', '1 month']): return now - timedelta(days=30)
    if any(x in time_str for x in ['setahun', 'a year', '1 year']): return now - timedelta(days=365)
    if any(x in time_str for x in ['seminggu', 'a week', '1 week']): return now - timedelta(days=7)
    if any(x in time_str for x in ['sehari', 'a day', '1 day']): return now - timedelta(days=1)
    if any(x in time_str for x in ['sejam', 'an hour', '1 hour', 'baru saja', 'just now', 'minutes']): return now 
    
    num_match = re.findall(r'\d+', time_str)
    if not num_match: return now
    num = int(num_match[0])
    
    if 'tahun' in time_str or 'year' in time_str: return now - timedelta(days=num*365)
    if 'bulan' in time_str or 'month' in time_str: return now - timedelta(days=num*30)
    if 'minggu' in time_str or 'week' in time_str: return now - timedelta(days=num*7)
    if 'hari' in time_str or 'day' in time_str: return now - timedelta(days=num)
    if 'jam' in time_str or 'hour' in time_str: return now 
    return now

def parse_gmaps_time_relative(time_str):
    """
    Fungsi BARU: Merubah teks gmaps acak menjadi teks yang rapi dan seragam (contoh: '2 Tahun lalu').
    Mengembalikan format Tuple: (Int Days Ago, String Periode) untuk keperluan pengurutan (Sorting) grafis.
    """
    if pd.isna(time_str) or str(time_str).strip() == "": return (0, "Baru saja")
    t_str = str(time_str).lower().replace('diedit', '').replace('edited', '').strip()
    
    if any(x in t_str for x in ['jam', 'hour', 'menit', 'minute', 'baru', 'just']):
        return (0, "Baru saja")
    
    if 'hari' in t_str or 'day' in t_str:
        if 'sehari' in t_str or 'a day' in t_str or '1 day' in t_str: return (1, "1 Hari lalu")
        nums = re.findall(r'\d+', t_str)
        return (int(nums[0]), f"{nums[0]} Hari lalu") if nums else (1, "1 Hari lalu")
        
    if 'minggu' in t_str or 'week' in t_str:
        if 'seminggu' in t_str or 'a week' in t_str or '1 week' in t_str: return (7, "1 Minggu lalu")
        nums = re.findall(r'\d+', t_str)
        return (int(nums[0]) * 7, f"{nums[0]} Minggu lalu") if nums else (7, "1 Minggu lalu")
        
    if 'bulan' in t_str or 'month' in t_str:
        if 'sebulan' in t_str or 'a month' in t_str or '1 month' in t_str: return (30, "1 Bulan lalu")
        nums = re.findall(r'\d+', t_str)
        return (int(nums[0]) * 30, f"{nums[0]} Bulan lalu") if nums else (30, "1 Bulan lalu")
        
    if 'tahun' in t_str or 'year' in t_str:
        if 'setahun' in t_str or 'a year' in t_str or '1 year' in t_str: return (365, "1 Tahun lalu")
        nums = re.findall(r'\d+', t_str)
        return (int(nums[0]) * 365, f"{nums[0]} Tahun lalu") if nums else (365, "1 Tahun lalu")
        
    return (0, "Baru saja")

@st.cache_data(ttl="1d") 
def load_data():
    file_path = os.path.join(DATA_PROCESSED, "final_dataset.csv")
    if not os.path.exists(file_path): return None
    
    df = pd.read_csv(file_path)
    df = df.rename(columns={'location': 'pelabuhan', 'text': 'review_text'})
    
    if 'rating' in df.columns:
        df['review_rating'] = df['rating'].astype(str).str.extract(r'(\d+)').astype(float)
    
    if 'time' in df.columns:
        # [TETAP] Dipertahankan untuk fitur kalender Filter Sidebar saja
        df['tanggal'] = df['time'].apply(parse_gmaps_time)
        
        # [BARU] Mengekstrak teks relatif "1 Tahun lalu" untuk Grafik dan Tabel
        parsed_rel = df['time'].apply(parse_gmaps_time_relative)
        df['days_ago'] = parsed_rel.apply(lambda x: x[0])
        df['bulan_tahun'] = parsed_rel.apply(lambda x: x[1]) # Gantikan variabel bulan_tahun agar langsung dibaca chart
        
    if 'aspects' in df.columns:
        def convert_to_list(val):
            if pd.isna(val) or str(val).strip() == "": return []
            val_str = str(val).strip()
            if val_str.startswith('[') and val_str.endswith(']'):
                try: return ast.literal_eval(val_str)
                except (ValueError, SyntaxError): return []
            else:
                return [val_str]
        df['aspects'] = df['aspects'].apply(convert_to_list)
    return df

@st.cache_resource
def load_svm_model():
    try:
        svm_model = joblib.load('data/models/svm_model.pkl')
        tfidf_vectorizer = joblib.load('data/models/tfidf_vectorizer.pkl')
        return svm_model, tfidf_vectorizer
    except FileNotFoundError:
        return None, None

df_full = load_data()
svm_model, tfidf_vectorizer = load_svm_model()

if df_full is None or df_full.empty:
    st.error("Data ulasan belum tersedia. Silakan jalankan script pengumpulan data terlebih dahulu.")
    st.stop()

# ==========================================
# REDESAIN SPRINT 2 — LAYOUT, NAVIGASI, VISUALISASI & INSIGHT
# Filter dan kartu KPI akan diintegrasikan oleh PIC filter/KPI pada backlog terpisah.
# ==========================================
def render_page_header(eyebrow, title, description):
    st.markdown(f"<div class='page-eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<p class='page-description'>{description}</p>", unsafe_allow_html=True)


def render_visualisasi(df):
    render_page_header(
        "Analitik ulasan penumpang", "Visualisasi Data",
        "Ringkasan pola ulasan, rating, sentimen, dan aspek layanan pada terminal ferry Batam."
    )
    st.caption("Data aktif: seluruh korpus ulasan bersih. Filter pelabuhan dan periode akan ditambahkan pada backlog PIC Zahra.")

    total_reviews = len(df)
    average_rating = df['review_rating'].mean()
    sentiment_counts = df['sentiment'].value_counts()
    positive_count = int(sentiment_counts.get('POSITIF', 0))
    neutral_count = int(sentiment_counts.get('NETRAL', 0))
    negative_count = int(sentiment_counts.get('NEGATIF', 0))
    positive_percentage = (positive_count / total_reviews * 100) if total_reviews else 0
    highest_rating = df.groupby('pelabuhan')['review_rating'].mean().sort_values(ascending=False)
    top_port_name = highest_rating.index[0] if not highest_rating.empty else '-'
    top_port_rating = highest_rating.iloc[0] if not highest_rating.empty else 0

    st.markdown(f"""
    <section class="dashboard-kpis">
      <article class="dashboard-kpi">
        <div class="dashboard-kpi__top"><span class="dashboard-kpi__label">Total Ulasan Final</span><span class="dashboard-kpi__icon" style="background:#EAF2FC;color:#144272">▤</span></div>
        <div class="dashboard-kpi__value">{total_reviews:,}</div>
        <div class="dashboard-kpi__detail">Ulasan bersih yang siap dianalisis oleh sistem.</div>
      </article>
      <article class="dashboard-kpi">
        <div class="dashboard-kpi__top"><span class="dashboard-kpi__label">Rata-rata Rating Pelabuhan</span><span class="dashboard-kpi__icon" style="background:#FFF7E6;color:#D97706">★</span></div>
        <div class="dashboard-kpi__value">{average_rating:.1f}<span style="font-family:Inter;font-size:.85rem;font-weight:500;color:#64748B"> / 5.0</span></div>
        <div class="dashboard-kpi__detail">Tertinggi: {top_port_name} ({top_port_rating:.2f}★).</div>
      </article>
      <article class="dashboard-kpi">
        <div class="dashboard-kpi__top"><span class="dashboard-kpi__label">Distribusi Sentimen</span><span class="dashboard-kpi__icon" style="background:#ECFDF3;color:#15803D">◔</span></div>
        <div class="dashboard-kpi__value" style="color:#15803D">{positive_percentage:.1f}%</div>
        <div class="dashboard-kpi__detail">Positif: {positive_count:,} &nbsp; • &nbsp; Netral: {neutral_count:,} &nbsp; • &nbsp; Negatif: {negative_count:,}</div>
      </article>
    </section>
    <section class="source-overview">
      <div class="source-image"><span>Terminal Ferry Batam</span></div>
      <div class="source-image" style="background:linear-gradient(135deg,#144272,#2C9FA3 58%,#0A2647)"><span>Google Maps Reviews</span></div>
      <div class="source-overview__content">
        <div class="source-overview__eyebrow">Sumber Data Penelitian</div>
        <div class="source-overview__title">Ulasan publik Google Maps hasil scraping</div>
        <p class="source-overview__text">Dataset terdiri dari {total_reviews:,} ulasan final yang telah melalui pembersihan duplikasi, normalisasi teks, dan ekstraksi aspek sebelum digunakan dalam analisis sentimen SVM.</p>
      </div>
    </section>
    """, unsafe_allow_html=True)

    port_counts = df['pelabuhan'].value_counts().rename_axis('Pelabuhan').reset_index(name='Jumlah Ulasan')
    rating_by_port = df.groupby('pelabuhan', as_index=False).agg(
        Rata_Rating=('review_rating', 'mean'), Volume=('review_rating', 'count')
    )
    palette = ['#144272', '#2C9FA3', '#4F46E5', '#15803D', '#64748B']

    col_pop, col_rating = st.columns(2)
    with col_pop:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Popularitas Pelabuhan")
        st.markdown("<p class='section-caption'>Volume ulasan yang terkumpul pada setiap terminal.</p>", unsafe_allow_html=True)
        fig_pop = px.bar(port_counts.sort_values('Jumlah Ulasan'), x='Jumlah Ulasan', y='Pelabuhan', orientation='h',
                         color='Pelabuhan', color_discrete_sequence=palette, text='Jumlah Ulasan')
        fig_pop.update_layout(showlegend=False, height=360, margin=dict(l=0, r=10, t=5, b=0),
                              paper_bgcolor='white', plot_bgcolor='white')
        fig_pop.update_xaxes(showgrid=True, gridcolor='#E2E8F0')
        fig_pop.update_yaxes(title=None)
        st.plotly_chart(fig_pop, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_rating:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Rating vs. Volume Ulasan")
        st.markdown("<p class='section-caption'>Perbandingan tingkat rating dan jumlah ulasan per terminal.</p>", unsafe_allow_html=True)
        fig_rating = px.scatter(rating_by_port, x='Volume', y='Rata_Rating', size='Volume', color='pelabuhan',
                                size_max=42, color_discrete_sequence=palette,
                                hover_name='pelabuhan', labels={'pelabuhan': 'Pelabuhan'})
        fig_rating.update_layout(height=360, margin=dict(l=0, r=10, t=5, b=0), showlegend=False,
                                 paper_bgcolor='white', plot_bgcolor='white')
        fig_rating.update_yaxes(range=[1, 5.2], gridcolor='#E2E8F0', title='Rata-rata rating')
        fig_rating.update_xaxes(gridcolor='#E2E8F0', title='Jumlah ulasan')
        st.plotly_chart(fig_rating, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Tren Volume Ulasan Berdasarkan Periode Relatif")
    st.markdown("<p class='section-caption'>Google Maps menyediakan waktu ulasan dalam format relatif; grafik ini menampilkan estimasi kategori periode tersebut.</p>", unsafe_allow_html=True)
    trend = df.groupby(['bulan_tahun', 'days_ago']).size().reset_index(name='Jumlah Ulasan').sort_values('days_ago', ascending=False)
    fig_trend = px.line(trend, x='bulan_tahun', y='Jumlah Ulasan', markers=True, line_shape='linear',
                        color_discrete_sequence=['#144272'])
    fig_trend.update_layout(height=350, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor='white', plot_bgcolor='white')
    fig_trend.update_xaxes(categoryorder='array', categoryarray=trend['bulan_tahun'].tolist(), title=None, showgrid=False)
    fig_trend.update_yaxes(gridcolor='#E2E8F0', title='Jumlah ulasan')
    st.plotly_chart(fig_trend, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col_sentiment, col_aspect = st.columns(2)
    with col_sentiment:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Sentimen per Pelabuhan")
        st.markdown("<p class='section-caption'>Komposisi hasil klasifikasi Positif, Netral, dan Negatif.</p>", unsafe_allow_html=True)
        sentimen_port = pd.crosstab(df['pelabuhan'], df['sentiment'], normalize='index').mul(100).reset_index()
        available_sentiments = [x for x in ['POSITIF', 'NETRAL', 'NEGATIF'] if x in sentimen_port.columns]
        fig_sent = px.bar(sentimen_port, y='pelabuhan', x=available_sentiments, orientation='h', barmode='stack',
                          color_discrete_map={'POSITIF': '#15803D', 'NETRAL': '#64748B', 'NEGATIF': '#DC2626'},
                          labels={'value': 'Persentase', 'pelabuhan': ''})
        fig_sent.update_layout(height=360, margin=dict(l=0, r=10, t=5, b=0), legend_title=None,
                               paper_bgcolor='white', plot_bgcolor='white')
        fig_sent.update_xaxes(range=[0, 100], ticksuffix='%', gridcolor='#E2E8F0')
        st.plotly_chart(fig_sent, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_aspect:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Distribusi Topik Aspek Layanan")
        st.markdown("<p class='section-caption'>Aspek yang paling sering muncul pada ulasan penumpang.</p>", unsafe_allow_html=True)
        aspect_data = df[['aspects']].explode('aspects').dropna()
        aspect_data = aspect_data[aspect_data['aspects'].astype(str).str.strip() != '']
        if not aspect_data.empty:
            aspect_counts = aspect_data['aspects'].value_counts().head(8).sort_values().rename_axis('Aspek').reset_index(name='Jumlah')
            fig_aspect = px.bar(aspect_counts, x='Jumlah', y='Aspek', orientation='h', text='Jumlah', color_discrete_sequence=['#2C9FA3'])
            fig_aspect.update_layout(height=360, margin=dict(l=0, r=10, t=5, b=0), showlegend=False,
                                     paper_bgcolor='white', plot_bgcolor='white')
            fig_aspect.update_xaxes(gridcolor='#E2E8F0')
            fig_aspect.update_yaxes(title=None)
            st.plotly_chart(fig_aspect, use_container_width=True)
        else:
            st.info("Data aspek layanan belum tersedia.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br><div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Ringkasan Fakta Data")
    negatives = df[df['review_rating'] <= 2]
    top_port = negatives['pelabuhan'].value_counts()
    top_issue = df[['aspects', 'review_rating']].explode('aspects')
    top_issue = top_issue[top_issue['review_rating'] <= 2]['aspects'].dropna().value_counts()
    best_port = rating_by_port.sort_values('Rata_Rating', ascending=False).iloc[0]
    c1, c2, c3 = st.columns(3)
    with c1:
        if not top_port.empty:
            st.success(f"**Konsentrasi keluhan**  \n{top_port.index[0]} memiliki {top_port.iloc[0]:,} ulasan rating 1–2.")
    with c2:
        if not top_issue.empty:
            st.warning(f"**Aspek yang perlu diperhatikan**  \n{top_issue.index[0]} paling sering muncul pada ulasan negatif ({top_issue.iloc[0]:,} kali).")
    with c3:
        st.info(f"**Rating tertinggi**  \n{best_port['pelabuhan']} memiliki rata-rata rating {best_port['Rata_Rating']:.2f} dari {int(best_port['Volume']):,} ulasan.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_data_ulasan(df):
    render_page_header("Korpus terkurasi", "Data Ulasan", "Daftar ulasan publik Google Maps yang digunakan oleh sistem analisis sentimen.")
    keyword = st.text_input("Cari kata pada ulasan", placeholder="Contoh: antre, toilet, pelayanan")
    table = df.copy()
    if keyword:
        table = table[table['review_text'].str.contains(keyword, case=False, na=False)]
    display = table[['pelabuhan', 'review_rating', 'review_text', 'sentiment', 'bulan_tahun']].rename(columns={
        'pelabuhan': 'Pelabuhan', 'review_rating': 'Rating', 'review_text': 'Teks Ulasan', 'sentiment': 'Sentimen', 'bulan_tahun': 'Periode Relatif'
    })
    st.dataframe(display, use_container_width=True, height=600, hide_index=True)
    st.caption(f"Menampilkan {len(display):,} dari {len(df):,} ulasan.")


def render_wordcloud_heatmap(df):
    render_page_header("Eksplorasi korpus", "WordCloud & Heatmap", "Kata dominan dan persebaran keluhan berdasarkan terminal serta periode relatif.")
    col_wc, col_hm = st.columns(2)
    with col_wc:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("WordCloud Ulasan Penumpang")
        text_col = 'wordcloud_text' if 'wordcloud_text' in df.columns else 'final_text'
        corpus = ' '.join(df[text_col].dropna().astype(str))
        if corpus.strip():
            cloud = WordCloud(width=900, height=550, background_color='white', colormap='viridis', collocations=False).generate(corpus)
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.imshow(cloud, interpolation='bilinear'); ax.axis('off')
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with col_hm:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Heatmap Distribusi Keluhan")
        negative = df[df['review_rating'] <= 2]
        pivot = pd.crosstab(negative['pelabuhan'], negative['bulan_tahun'])
        order = df[['bulan_tahun', 'days_ago']].drop_duplicates().sort_values('days_ago', ascending=False)['bulan_tahun'].tolist()
        pivot = pivot.reindex(columns=[x for x in order if x in pivot.columns], fill_value=0)
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.heatmap(pivot, cmap='Reds', annot=True, fmt='d', linewidths=.5, linecolor='white', ax=ax)
            ax.set_xlabel('Periode relatif'); ax.set_ylabel('Pelabuhan')
            plt.xticks(rotation=45, ha='right'); st.pyplot(fig, use_container_width=True); plt.close(fig)
        else:
            st.info("Tidak ada ulasan negatif pada data aktif.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_prediction():
    render_page_header("Inference engine", "Prediksi Sentimen (SVM)", "Uji satu teks ulasan untuk melihat hasil klasifikasi model SVM dan probabilitas tiga kelas sentimen.")
    if svm_model is None or tfidf_vectorizer is None:
        st.error("Model SVM atau vectorizer belum tersedia.")
        return
    text_input = st.text_area("Masukkan ulasan terkait pelayanan pelabuhan", height=160, placeholder="Contoh: Antrean loket sangat panjang dan ruang tunggu panas.")
    if st.button("Analisis Ulasan (SVM)", type="primary"):
        if not text_input.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
            return
        clean_text = preprocess_text_svm(text_input)
        vector = tfidf_vectorizer.transform([clean_text])
        prediction = str(svm_model.predict(vector)[0]).upper()
        probabilities = svm_model.predict_proba(vector)[0] if hasattr(svm_model, 'predict_proba') else None
        color = {'POSITIF': '#15803D', 'NETRAL': '#64748B', 'NEGATIF': '#DC2626'}.get(prediction, '#144272')
        left, right = st.columns(2)
        with left:
            st.markdown(f"<div class='section-card'><div class='page-eyebrow'>Hasil klasifikasi</div><h2 style='color:{color}'>{prediction}</h2><p>Teks bersih: <code>{clean_text}</code></p></div>", unsafe_allow_html=True)
        with right:
            if probabilities is not None:
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.subheader("Probabilitas Kelas")
                for label, value in zip(svm_model.classes_, probabilities):
                    st.progress(float(value), text=f"{str(label).title()}: {value:.1%}")
                st.markdown("</div>", unsafe_allow_html=True)


def render_evaluasi():
    render_page_header("Validasi model", "Evaluasi Kinerja Model SVM", "Metrik performa model klasifikasi yang tersimpan dari proses pelatihan terakhir.")
    metrics_path = os.path.join('data', 'models', 'eval_metrics.json')
    if not os.path.exists(metrics_path):
        st.warning("File metrik evaluasi belum tersedia. Jalankan pelatihan model terlebih dahulu.")
        return
    with open(metrics_path, 'r') as file:
        metrics = json.load(file)
    a, b, c, d = st.columns(4)
    a.metric('Akurasi', f"{metrics.get('accuracy', 0):.1%}")
    b.metric('Precision', f"{metrics.get('precision', 0):.1%}")
    c.metric('Recall', f"{metrics.get('recall', 0):.1%}")
    d.metric('F1-Score', f"{metrics.get('f1_score', 0):.1%}")
    cm = np.array(metrics.get('confusion_matrix', []))
    if cm.size:
        st.markdown("<br><div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Matriks Konfusi")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=metrics.get('labels'), yticklabels=metrics.get('labels'), ax=ax)
        ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual')
        st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("<div class='sidebar-brand'><h2>⚓ SIPelabuhan</h2><p>Ferry Batam (D3 AI PBL)</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-caption'>Menu Utama</div>", unsafe_allow_html=True)
    page_options = {
        '▦  Visualisasi Data': 'Visualisasi Data',
        '▤  Data Ulasan': 'Data Ulasan',
        '☁  WordCloud & Heatmap': 'WordCloud & Heatmap',
        '◉  Prediksi Sentimen (SVM)': 'Prediksi Sentimen (SVM)',
        '▣  Evaluasi Model': 'Evaluasi Model',
    }
    selected_menu = st.radio("Navigasi", list(page_options), label_visibility='collapsed')
    active_page = page_options[selected_menu]
    if st.button('↻ Segarkan Tampilan', use_container_width=True):
        st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
    st.markdown("<div class='team-card'>🤖 <b>Tim Peneliti AI</b><br><span style='color:#9DC4E8'>● Online / Streamlit</span></div>", unsafe_allow_html=True)

# Seluruh korpus dipakai sementara. Komponen filter dan KPI disiapkan pada backlog PIC Zahra.
df_working = df_full.copy()
if active_page == 'Visualisasi Data':
    render_visualisasi(df_working)
elif active_page == 'Data Ulasan':
    render_data_ulasan(df_working)
elif active_page == 'WordCloud & Heatmap':
    render_wordcloud_heatmap(df_working)
elif active_page == 'Prediksi Sentimen (SVM)':
    render_prediction()
else:
    render_evaluasi()

# Kode dashboard lama di bawah dipertahankan sementara sebagai referensi saat migrasi selesai.
st.stop()

# ==========================================
# SIDEBAR & FILTERING (LEGACY)
# ==========================================
with st.sidebar:
    if logo_polibatam:
        if isinstance(logo_polibatam, PILImage.Image):
            logo_resized = logo_polibatam.resize((150, int(150 * logo_polibatam.height / logo_polibatam.width)))
            st.image(logo_resized, use_container_width=True)
        else:
            st.image(logo_polibatam, use_container_width=True)
    else:
        st.write("**[POLIBATAM]**")

    st.markdown("## Pusat Data Pelabuhan")
    if st.button("🔄 Segarkan Data Sekarang", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.markdown("---")
    all_ports = df_full['pelabuhan'].unique().tolist()
    selected_ports = st.multiselect("Pilih Pelabuhan:", options=all_ports, default=all_ports)

    st.markdown("#### Pilih Rentang Tanggal")
    min_date = df_full['tanggal'].min().date()
    max_date = df_full['tanggal'].max().date()

    col_date1, col_date2 = st.columns(2)
    with col_date1: start_date = st.date_input("📅 Mulai", value=min_date, min_value=min_date, max_value=max_date)
    with col_date2: end_date = st.date_input("📅 Akhir", value=max_date, min_value=min_date, max_value=max_date)

    if start_date > end_date: st.error("⚠️ Tgl Mulai tidak boleh melewati Tgl Akhir!")
    st.markdown("---")
    st.markdown("<small>Dikembangkan oleh Tim Analitik Polibatam</small>", unsafe_allow_html=True)

df_working = df_full[df_full['pelabuhan'].isin(selected_ports)]
if start_date <= end_date:
    df_working = df_working[(df_working['tanggal'].dt.date >= start_date) & (df_working['tanggal'].dt.date <= end_date)]
else:
    df_working = pd.DataFrame(columns=df_full.columns) 

port_color_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
port_colors = {port: port_color_palette[i % len(port_color_palette)] for i, port in enumerate(all_ports)}

# ==========================================
# MAIN CONTENT AREA
# ==========================================
col_title, col_toggle = st.columns([5, 1])
with col_title:
    st.markdown("""
        <div class="hero-banner">
            <p class="hero-title">Dashboard Analisis Sentimen Pelabuhan</p>
            <p class="hero-subtitle">Powered by Tim Analitik Polibatam — Pemantauan Ulasan Pelanggan Berbasis Kecerdasan Buatan</p>
        </div>
        """, unsafe_allow_html=True)

with col_toggle:
    btn_label = "⏩ Tampilkan Sidebar" if st.session_state.sidebar_state == 'collapsed' else "⏪ Sembunyikan Sidebar"
    if st.button(btn_label, use_container_width=True):
        st.session_state.sidebar_state = 'collapsed' if st.session_state.sidebar_state == 'expanded' else 'expanded'
        st.rerun()

st.markdown("---")

if df_working.empty:
    st.warning("⚠️ Tidak ada data pelabuhan yang dipilih atau sesuai rentang waktu. Sesuaikan filter di sidebar.")
    st.stop()

kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
total_reviews = len(df_working)
avg_rating = df_working['review_rating'].mean() if 'review_rating' in df_working.columns else 0
ports_counted = df_working['pelabuhan'].nunique()

with kpi_col1: st.metric(label="Total Volume Ulasan", value=f"{total_reviews:,}")
with kpi_col2: st.metric(label="Rata-rata Rating (Bintang)", value=f"{avg_rating:.1f} ⭐")
with kpi_col3: st.metric(label="Pelabuhan Teranalisis", value=f"{ports_counted}")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualisasi Data", "☁️ WordCloud & Heatmap", "🤖 Prediksi Sentimen (SVM)", "📈 Evaluasi Model"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Distribusi Popularitas")
        pop_df = df_working['pelabuhan'].value_counts().reset_index()
        pop_df.columns = ['Pelabuhan', 'Jumlah Ulasan']
        fig_pop = px.bar(pop_df, x='Jumlah Ulasan', y='Pelabuhan', orientation='h', color='Pelabuhan', color_discrete_map=port_colors, text='Jumlah Ulasan', labels={'Jumlah Ulasan': 'Total Ulasan (Volume)', 'Pelabuhan': ''})
        fig_pop.update_traces(hovertemplate="<b>%{y}</b><br>Terdapat %{x} ulasan yang masuk di pelabuhan ini.<extra></extra>", textposition='outside')
        fig_pop.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', showlegend=False, margin=dict(l=0, r=20, t=20, b=0))
        fig_pop.update_xaxes(showgrid=False)
        fig_pop.update_yaxes(categoryorder='total ascending')
        st.plotly_chart(fig_pop, use_container_width=True)
        if st.button("🔍 Perbesar Diagram Popularitas", key="pop_btn"): show_large_plot(fig_pop, "plotly")

    with col2:
        st.markdown("#### Kualitas (Rating) vs Volume")
        if 'review_rating' in df_working.columns:
            scatter_df = df_working.groupby('pelabuhan').agg(Rata_Rating=('review_rating', 'mean'), Volume=('review_rating', 'count')).reset_index()
            fig_scat = px.scatter(scatter_df, x='Volume', y='Rata_Rating', color='pelabuhan', color_discrete_map=port_colors, size='Volume', size_max=30, labels={'Volume': 'Volume (Jumlah Ulasan)', 'Rata_Rating': 'Kualitas (Rata-rata Rating)', 'pelabuhan': 'Pelabuhan'})
            fig_scat.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Rata-rata Rating: %{y:.2f} Bintang<br>Total Ulasan: %{x}<extra></extra>", customdata=scatter_df[['pelabuhan']])
            fig_scat.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', yaxis=dict(range=[1, 5.5], showgrid=True, gridcolor='#EEEEEE'), xaxis=dict(showgrid=True, gridcolor='#EEEEEE'), margin=dict(l=0, r=0, t=20, b=0), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            st.plotly_chart(fig_scat, use_container_width=True)
            if st.button("🔍 Perbesar Diagram Kualitas", key="scat_btn"): show_large_plot(fig_scat, "plotly")

    st.markdown("---")
    st.markdown("#### Tren Volume Ulasan")
    if 'bulan_tahun' in df_working.columns:
        trend_df = df_working.groupby(['bulan_tahun', 'pelabuhan', 'days_ago']).size().reset_index(name='Jumlah')
        trend_df = trend_df.sort_values('days_ago', ascending=False) # Mengurutkan secara logis dari waktu terlama ke terbaru
        urutan_waktu = trend_df['bulan_tahun'].unique().tolist()
        
        fig_trend = px.line(trend_df, x='bulan_tahun', y='Jumlah', color='pelabuhan', color_discrete_map=port_colors, markers=True, line_shape='linear', labels={'bulan_tahun': 'Periode Ulasan', 'Jumlah': 'Volume Ulasan', 'pelabuhan': 'Pelabuhan'})
        fig_trend.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Waktu: %{x}<br>Jumlah Ulasan: %{y}<extra></extra>", customdata=trend_df[['pelabuhan']])
        fig_trend.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', hovermode="x unified", yaxis=dict(showgrid=True, gridcolor='#EEEEEE'), xaxis=dict(showgrid=False, tickangle=-45), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        fig_trend.update_xaxes(categoryorder='array', categoryarray=urutan_waktu) # Memaksa sumbu X mengikuti urutan days_ago
        st.plotly_chart(fig_trend, use_container_width=True)
        if st.button("🔍 Perbesar Tren Volume Ulasan", key="trend_btn"): show_large_plot(fig_trend, "plotly")

    st.markdown("---")
    st.markdown("#### Analisis Aspek Keluhan & Pujian")
    if 'aspects' in df_working.columns and 'sentiment' in df_working.columns:
        summarizer = AspectSummarizer()
        df_aspect_summary = summarizer.get_aspect_sentiment_summary(df_working, aspect_col='aspects', sentiment_col='sentiment', location_col='pelabuhan')
        label_mapping = {"LABEL_0": "POSITIF", "LABEL_1": "NETRAL", "LABEL_2": "NEGATIF", "POSITIVE": "POSITIF", "NEUTRAL": "NETRAL", "NEGATIVE": "NEGATIF"}
        df_aspect_summary['sentiment'] = df_aspect_summary['sentiment'].replace(label_mapping)
        urutan_sentimen = ["NEGATIF", "NETRAL", "POSITIF"]
        jml_pelabuhan_unik = df_aspect_summary['pelabuhan'].nunique()
        dynamic_height = max(500, math.ceil(jml_pelabuhan_unik / 2) * 400)
        
        fig_aspect = px.bar(df_aspect_summary, x='aspects', y='count', color='sentiment', facet_col='pelabuhan', facet_col_wrap=2, facet_row_spacing=0.15, facet_col_spacing=0.08, category_orders={"sentiment": urutan_sentimen}, color_discrete_map={"POSITIF": "#2E7D32", "NETRAL": "#B0BEC5", "NEGATIF": "#E53935"}, labels={'aspects': '', 'count': 'Jumlah Ulasan', 'sentiment': 'Sentimen:'})
        fig_aspect.update_layout(height=dynamic_height, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(family="Arial", size=12, color="#424242"), margin=dict(t=80, b=50), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_font=dict(size=1)))
        fig_aspect.update_xaxes(matches=None, showticklabels=True, tickangle=-45, showgrid=False, title_text='')
        fig_aspect.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#EEEEEE', title_text='')
        fig_aspect.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1]}</b>", font=dict(size=14)))
        st.plotly_chart(fig_aspect, use_container_width=True)
        if st.button("🔍 Perbesar Grafik Aspek Keluhan", key="aspect_btn"): show_large_plot(fig_aspect, "plotly")

    st.markdown("---")
    st.markdown("#### 📈 Tren Aspek dari Waktu ke Waktu (Analisis Prediktif)")
    st.write("Pantau kapan suatu aspek sering dibicarakan untuk memprediksi potensi masalah di masa depan berdasarkan histori.")

    if 'aspects' in df_working.columns and 'bulan_tahun' in df_working.columns:
        df_trend_base = df_working.copy()
        if not df_trend_base.empty: df_trend_base = df_trend_base.explode('aspects')
        unique_aspects = [asp for asp in df_trend_base['aspects'].unique() if pd.notna(asp) and str(asp).strip() != ""]

        if len(unique_aspects) > 0:
            col_filter1, col_filter2 = st.columns([2, 1])
            with col_filter1: selected_trend_aspects = st.multiselect("🔍 Filter Aspek (Bisa pilih lebih dari satu):", options=unique_aspects, default=unique_aspects[:3] if len(unique_aspects) >= 3 else unique_aspects)
            with col_filter2: sentimen_fokus = st.radio("🎯 Fokus Analisis:", ["Semua Ulasan", "Khusus Keluhan (Negatif)"], horizontal=False)

            if selected_trend_aspects:
                df_trend_aspect = df_trend_base[df_trend_base['aspects'].isin(selected_trend_aspects)]
                if sentimen_fokus == "Khusus Keluhan (Negatif)" and 'review_rating' in df_trend_aspect.columns:
                    df_trend_aspect = df_trend_aspect[df_trend_aspect['review_rating'] <= 2]

                if not df_trend_aspect.empty:
                    trend_data = df_trend_aspect.groupby(['bulan_tahun', 'pelabuhan', 'aspects', 'days_ago']).size().reset_index(name='Frekuensi')
                    trend_data = trend_data.sort_values('days_ago', ascending=False)
                    urutan_waktu_aspek = trend_data['bulan_tahun'].unique().tolist()
                    
                    st.markdown(f"<p style='text-align: center; color: gray;'>Data yang ditampilkan: <b>{sentimen_fokus}</b></p>", unsafe_allow_html=True)
                    fig_aspect_trend = px.line(trend_data, x='bulan_tahun', y='Frekuensi', color='aspects', facet_col='pelabuhan', facet_col_wrap=2, markers=True, line_shape='spline', labels={'bulan_tahun': 'Periode', 'Frekuensi': 'Jumlah Kemunculan'})
                    fig_aspect_trend.update_layout(height=max(400, math.ceil(df_trend_aspect['pelabuhan'].nunique() / 2) * 350), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', hovermode="x unified", margin=dict(t=40, b=100), legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5, title_text=""))
                    fig_aspect_trend.update_xaxes(categoryorder='array', categoryarray=urutan_waktu_aspek, showgrid=False, tickangle=-45, title_text='')
                    fig_aspect_trend.update_yaxes(showgrid=True, gridcolor='#EEEEEE', title_text='Jumlah')
                    fig_aspect_trend.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1]}</b>"))
                    st.plotly_chart(fig_aspect_trend, use_container_width=True)
                    if st.button("🔍 Perbesar Grafik Tren Prediktif", key="trend_prediksi_btn"): show_large_plot(fig_aspect_trend, "plotly")
                else: st.info(f"Tidak ada data untuk aspek yang dipilih pada filter **{sentimen_fokus}** di rentang waktu ini.")
            else: st.warning("⚠️ Silakan pilih minimal satu aspek pada filter di atas.")
        else: st.warning("Data aspek belum diekstraksi. Pastikan model aspect extractor berjalan dengan benar.")

with tab2:
    col_wc, col_hm = st.columns(2)

    with col_wc:
        st.markdown("#### Visualisasi WordCloud")
        
        teks_kolom = 'wordcloud_text' if 'wordcloud_text' in df_working.columns else 'final_text' if 'final_text' in df_working.columns else 'review_text' if 'review_text' in df_working.columns else None

        if teks_kolom:
            semua_teks = " ".join(df_working[teks_kolom].dropna().astype(str))
            if semua_teks.strip(): 
                whitelist_kata = set([
                    'bagus', 'baik', 'nyaman', 'bersih', 'kotor', 'ramah', 'cepat', 'lambat', 'mahal', 'murah', 
                    'rapi', 'semrawut', 'panas', 'dingin', 'luas', 'sempit', 'aman', 'buruk', 'jelek', 
                    'mantap', 'keren', 'parah', 'lama', 'mudah', 'susah', 'ribet', 'terbaik', 'memadai', 
                    'puas', 'kecewa', 'tertib', 'sigap', 'lelet', 'pesing', 'wangi', 'terang', 'gelap', 
                    'sepi', 'ramai', 'penuh', 'sesak',
                    'fasilitas', 'pelayanan', 'tiket', 'parkir', 'parkiran', 'toilet', 'wc', 'ac', 'kipas', 
                    'kursi', 'ruang', 'ruangan', 'tunggu', 'imigrasi', 'petugas', 'staf', 'keamanan', 
                    'akses', 'jalan', 'jembatan', 'tangga', 'lift', 'eskalator', 'taksi', 'ojek', 'mobil', 
                    'motor', 'transportasi', 'makanan', 'minuman', 'kantin', 'kafe', 'harga', 'bangunan', 
                    'gedung', 'loket', 'antrian', 'sistem', 'jadwal', 'boarding',
                    'perbaiki', 'perbaikan', 'tingkatkan', 'bersihkan', 'tambah', 'ganti', 'renovasi', 
                    'tertata', 'teratur'
                ])

                teks_tersaring = " ".join([kata for kata in semua_teks.lower().split() if kata in whitelist_kata])
                
                if teks_tersaring.strip():
                    wordcloud = WordCloud(
                        width=800, height=500, background_color='white', colormap='Blues',
                        collocations=False, min_word_length=3
                    ).generate(teks_tersaring)
                    
                    fig_wc, ax_wc = plt.subplots(figsize=(8, 5))
                    ax_wc.imshow(wordcloud, interpolation='bilinear')
                    ax_wc.axis('off')
                    st.pyplot(fig_wc, use_container_width=True)
                    if st.button("🔍 Perbesar WordCloud", key="wc_btn"): show_large_plot(fig_wc, "pyplot")
                else: st.info("Tidak ada kata dalam ulasan yang cocok dengan filter Whitelist Anda.")
            else: st.info("Tidak ada data teks ulasan yang cukup untuk membuat WordCloud.")
        else: st.info("Kolom teks tidak ditemukan untuk membuat WordCloud.")

    with col_hm:
        st.markdown("#### Heatmap Keluhan Konsumen")
        if 'bulan_tahun' in df_working.columns and 'review_rating' in df_working.columns:
            df_negatif = df_working[df_working['review_rating'] <= 2]
            if not df_negatif.empty:
                pivot_keluhan = df_negatif.pivot_table(index='pelabuhan', columns='bulan_tahun', values='review_rating', aggfunc='count', fill_value=0)
                
                # URUTKAN KOLOM KRONOLOGIS (Dari yang terlama hingga Baru saja)
                order_df = df_working[['bulan_tahun', 'days_ago']].drop_duplicates().sort_values('days_ago', ascending=False)
                sorted_periods_hm = order_df['bulan_tahun'].tolist()
                
                pivot_keluhan = pivot_keluhan.reindex(index=selected_ports, fill_value=0)
                pivot_keluhan = pivot_keluhan.reindex(columns=[p for p in sorted_periods_hm if p in pivot_keluhan.columns], fill_value=0)
                pivot_keluhan = pivot_keluhan.loc[:, (pivot_keluhan != 0).any(axis=0)] # Bersihkan kolom kosong

                fig_hm, ax_hm = plt.subplots(figsize=(14, 6)) 
                sns.heatmap(pivot_keluhan, cmap='Reds', annot=True, fmt='d', linewidths=1.5, linecolor='white', ax=ax_hm, annot_kws={"size": 11, "weight": "bold"}, cbar_kws={'label': 'Jumlah Keluhan'})
                ax_hm.set_xlabel("Periode Ulasan (Google Maps)", fontsize=12, fontweight='bold', labelpad=12)
                ax_hm.set_ylabel("Terminal Pelabuhan", fontsize=12, fontweight='bold', labelpad=12)
                plt.setp(ax_hm.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=10, fontweight='bold')
                plt.setp(ax_hm.get_yticklabels(), rotation=0, fontsize=10, fontweight='bold')
                sns.despine(left=True, bottom=True)
                st.pyplot(fig_hm, use_container_width=True)
                if st.button("🔍 Perbesar Heatmap", key="hm_btn"): show_large_plot(fig=None, plot_type="heatmap_khusus", extra_data={'pivot': pivot_keluhan, 'ports': selected_ports})
            else: st.success("Luar biasa! Tidak ada ulasan negatif (Rating 1 & 2) yang ditemukan dalam rentang waktu terfilter.")

with tab3:
    st.header("Sistem Uji Sentimen Real-Time")
    st.markdown("Ketik ulasan di bawah ini untuk melihat bagaimana **Support Vector Machine (SVM) dan TF-IDF** memprediksi sentimen teks secara instan berdasarkan data latih.")

    if svm_model is None or tfidf_vectorizer is None:
        st.error("⚠️ Model SVM (`svm_model.pkl`) atau TF-IDF Vectorizer (`tfidf_vectorizer.pkl`) belum tersedia.")
    else:
        user_input = st.text_area("Ketik ulasan terkait layanan pelabuhan (maks. 500 kata):", height=120)
        if st.button("Analisis Ulasan (SVM)", type="primary", use_container_width=True):
            if user_input:
                with st.spinner('Memproses teks (Preprocessing & TF-IDF)...'):
                    try: teks_terjemahan = GoogleTranslator(source='auto', target='id').translate(user_input)
                    except: teks_terjemahan = user_input 

                    teks_bersih = preprocess_text_svm(teks_terjemahan)
                    vektor_teks = tfidf_vectorizer.transform([teks_bersih])
                    raw_prediksi = svm_model.predict(vektor_teks)[0]

                    if hasattr(svm_model, "predict_proba"):
                        probabilitas = svm_model.predict_proba(vektor_teks)[0]
                        kelas_model = svm_model.classes_
                        prob_pos, prob_neu, prob_neg = 0.0, 0.0, 0.0
                        for i, kls in enumerate(kelas_model):
                            if kls.upper() == "POSITIF" or kls == 1 or kls == 2: prob_pos = probabilitas[i]
                            elif kls.upper() == "NEGATIF" or kls == -1 or kls == 0: prob_neg = probabilitas[i]
                            else: prob_neu = probabilitas[i]
                    else:
                        prob_pos, prob_neu, prob_neg = (1.0, 0.0, 0.0) if raw_prediksi == "POSITIF" else (0.0, 0.0, 1.0) if raw_prediksi == "NEGATIF" else (0.0, 1.0, 0.0)

                    prediksi = str(raw_prediksi).upper()
                    if prediksi in ["0", "-1"]: prediksi = "NEGATIF"
                    elif prediksi in ["1"]: prediksi = "NETRAL"
                    elif prediksi in ["2"]: prediksi = "POSITIF"

                    result_col1, result_col2 = st.columns(2)
                    warna = "green" if prediksi == "POSITIF" else "red" if prediksi == "NEGATIF" else "gray"

                    with result_col1:
                        st.markdown(f"<div style='border: 1px solid lightgray; padding: 10px; border-radius: 5px; text-align: center;'>Hasil Prediksi AI:<br><b style='color:{warna}; font-size: 24px;'>{prediksi}</b></div>", unsafe_allow_html=True)
                        st.markdown(f"<br><small style='color:gray;'><b>Teks yang masuk ke model (setelah Sastrawi):</b><br> '{teks_bersih}'</small>", unsafe_allow_html=True)

                    with result_col2:
                        st.write("**Tingkat Keyakinan SVM (Probabilitas):**")
                        st.progress(float(prob_pos), text=f"Positif: {prob_pos:.1%}")
                        st.progress(float(prob_neu), text=f"Netral: {prob_neu:.1%}") 
                        st.progress(float(prob_neg), text=f"Negatif: {prob_neg:.1%}")
                        if not hasattr(svm_model, "predict_proba"): st.warning("Model SVM Anda saat ini tidak dikonfigurasi untuk mengeluarkan probabilitas.")

with tab4:
    st.header("Evaluasi Kinerja Model SVM")
    st.markdown("Bagian ini menampilkan metrik performa model Support Vector Machine.")

    metrics_path = os.path.join('data', 'models', 'eval_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f: metrics_data = json.load(f)
        metrik_col1, metrik_col2, metrik_col3, metrik_col4 = st.columns(4)
        with metrik_col1: st.metric(label="Accuracy", value=f"{metrics_data.get('accuracy', 0):.1%}")
        with metrik_col2: st.metric(label="Precision", value=f"{metrics_data.get('precision', 0):.1%}")
        with metrik_col3: st.metric(label="Recall", value=f"{metrics_data.get('recall', 0):.1%}")
        with metrik_col4: st.metric(label="F1-Score", value=f"{metrics_data.get('f1_score', 0):.1%}")

        st.markdown("---")
        st.markdown("#### Confusion Matrix")
        st.info("Visualisasi ini menunjukan kemampuan model dalam membedakan setiap kelas (Positif, Netral, Negatif). Sumbu Y adalah kelas asli (Actual), dan Sumbu X adalah tebakan model (Predicted).")

        data_cm = np.array(metrics_data.get('confusion_matrix', []))
        labels_cm = metrics_data.get('labels', ['NEGATIF', 'NETRAL', 'POSITIF'])

        if data_cm.size > 0:
            fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
            sns.heatmap(data_cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels_cm, yticklabels=labels_cm, ax=ax_cm)
            ax_cm.set_xlabel('Predicted Label')
            ax_cm.set_ylabel('True Label')
            st.pyplot(fig_cm)
            if st.button("🔍 Perbesar Confusion Matrix", key="cm_btn"): show_large_plot(fig_cm, "pyplot")
        else: st.warning("Data Confusion Matrix tidak ditemukan dalam file JSON.")
    else: st.warning("⚠️ File metrik evaluasi (`eval_metrics.json`) belum tersedia.")

# ==========================================
# INSIGHT BERBASIS FAKTA DATA REAL-TIME
# ==========================================
st.markdown("---")
st.subheader("💡 Ringkasan Fakta & Analisis Data Terfilter")

df_negatif_insight = df_working[df_working['review_rating'] <= 2] if 'review_rating' in df_working.columns else pd.DataFrame()

if df_working.empty:
    st.info("Pilih pelabuhan dan rentang waktu untuk melihat ringkasan fakta data.")
else:
    col_ins1, col_ins2 = st.columns([3, 2])
    with col_ins1:
        st.markdown("##### 📌 Temuan Aspek & Distribusi Keluhan")
        if not df_negatif_insight.empty:
            keluhan_per_port = df_negatif_insight['pelabuhan'].value_counts()
            total_per_port = df_working['pelabuhan'].value_counts()
            rasio_keluhan = (keluhan_per_port / total_per_port * 100).dropna().sort_values(ascending=False)
            port_terbanyak_komplain = keluhan_per_port.index[0]
            jml_komplain_max = keluhan_per_port.iloc[0]
            st.write(f"- **Volume Keluhan Tertinggi:** Pelabuhan **{port_terbanyak_komplain}** mencatatkan keluhan terbanyak yaitu **{jml_komplain_max} ulasan negatif** (sekitar {rasio_keluhan.get(port_terbanyak_komplain, 0):.1f}% dari total ulasan di pelabuhan tersebut pada periode yang dipilih).")
        else:
            st.write("- **Status Layanan:** Tidak ditemukan keluhan signifikan (Rating ≤ 2) pada filter data yang dipilih saat ini.")

        if 'aspects' in df_working.columns and not df_negatif_insight.empty:
            df_aspek_neg = df_negatif_insight.copy()
            if isinstance(df_aspek_neg['aspects'].iloc[0], list): df_aspek_neg = df_aspek_neg.explode('aspects')
            df_aspek_neg = df_aspek_neg[df_aspek_neg['aspects'].notna() & (df_aspek_neg['aspects'] != "")]
            
            if not df_aspek_neg.empty:
                top_aspect = df_aspek_neg['aspects'].value_counts().index[0]
                top_aspect_count = df_aspek_neg['aspects'].value_counts().iloc[0]
                port_top_aspect = df_aspek_neg[df_aspek_neg['aspects'] == top_aspect]['pelabuhan'].value_counts().index[0]
                port_top_aspect_count = df_aspek_neg[df_aspek_neg['aspects'] == top_aspect]['pelabuhan'].value_counts().iloc[0]
                st.write(f"- **Aspek Masalah Utama:** Aspek **'{top_aspect}'** adalah isu yang paling sering dikeluhkan oleh konsumen (muncul sebanyak **{top_aspect_count} kali**), dengan konsentrasi keluhan tertinggi berada di **{port_top_aspect}** ({port_top_aspect_count} ulasan).")

        st.write(f"- **Statistik Keseluruhan:** Dari total **{len(df_working):,}** ulasan terfilter, terdapat **{len(df_negatif_insight):,} keluhan (Rating 1-2)**, dengan rata-rata rating kepuasan konsumen berada di angka **{avg_rating:.2f} ⭐**.")

    with col_ins2:
        st.markdown("##### 💬 Contoh Ulasan Negatif Terbaru")
        if not df_negatif_insight.empty and 'review_text' in df_negatif_insight.columns:
            df_sample_neg = df_negatif_insight.sort_values('days_ago', ascending=True).head(2) 
            for _, row in df_sample_neg.iterrows():
                waktu_str = row['bulan_tahun'] if pd.notna(row['bulan_tahun']) else "-"
                rating_val = int(row['review_rating']) if pd.notna(row['review_rating']) else 1
                st.markdown(f"""<div style="background-color: rgba(255, 75, 75, 0.08); border-left: 4px solid #E53935; padding: 10px; border-radius: 4px; margin-bottom: 10px;">
                                <small style="color: #666;"><b>{row['pelabuhan']}</b> • {waktu_str} • {'⭐'*rating_val}</small><br>
                                <span style="font-size: 13px; font-style: italic;">"{row['review_text']}"</span></div>""", unsafe_allow_html=True)
        else: st.info("Tidak ada sampel keluhan terbaru pada filter yang aktif.")

st.markdown("---")
with st.expander("Lihat Data Ulasan Mentah (Tabel)"):
    cols_to_show = ['pelabuhan', 'bulan_tahun', 'review_text', 'review_rating'] 
    available_cols = [c for c in cols_to_show if c in df_working.columns]
    if 'aspects' in df_working.columns: available_cols.append('aspects')
    df_tabel = df_working[available_cols].copy()
    df_tabel = df_tabel.rename(columns={'bulan_tahun': 'Periode Ulasan'}) 
    st.dataframe(df_tabel, use_container_width=True)

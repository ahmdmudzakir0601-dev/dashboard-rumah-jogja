import base64
import html
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def logo_wongjogja_uri() -> str:
    """Jika ada file logo_wongjogja.png/.jpg di repo, pakai file itu; jika tidak, pakai logo SVG bawaan."""
    for nama_file in ["logo_wongjogja.png", "logo_wongjogja.jpg", "logo_wongjogja.jpeg"]:
        if os.path.exists(nama_file):
            ext = "png" if nama_file.endswith(".png") else "jpeg"
            with open(nama_file, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/{ext};base64,{b64}"

    svg_logo = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120">'
        '<rect width="120" height="120" rx="24" fill="#FFFFFF"/>'
        '<path d="M16 56 L42 42 L52 22 L68 22 L78 42 L104 56 L96 62 L76 50 L60 40 L44 50 L24 62 Z" fill="#173F8A"/>'
        '<path d="M40 44 L52 22 L68 22 L80 44" fill="none" stroke="#F59E0B" stroke-width="4" stroke-linecap="round"/>'
        '<path d="M60 36 C74 52 78 66 60 88 C42 66 46 52 60 36 Z" fill="#173F8A" stroke="#F59E0B" stroke-width="3.5"/>'
        '<path d="M60 46 L60 80 M60 56 L52 50 M60 56 L68 50 M60 66 L50 60 M60 66 L70 60" stroke="#FBBF24" stroke-width="2.5" stroke-linecap="round"/>'
        '<path d="M46 88 L72 68 L98 88 L88 88 L72 76 L56 88 Z" fill="#1D56C4"/>'
        '<circle cx="72" cy="85" r="5" fill="#F59E0B"/>'
        '</svg>'
    )
    b64 = base64.b64encode(svg_logo.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"


LOGO_URI = logo_wongjogja_uri()

st.set_page_config(
    page_title="wongjogja.com | Segmen & Pencarian Properti DIY",
    page_icon=LOGO_URI,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= CUSTOM CSS PORTAL PROPERTI MODERN =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Top Navbar */
.top-navbar {
    background: #173F8A;
    color: white;
    padding: 12px 24px;
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(23, 63, 138, 0.18);
}
.brand-logo {
    font-size: 1.38rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-logo img {
    width: 42px;
    height: 42px;
    border-radius: 10px;
    object-fit: cover;
    background: white;
    padding: 2px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.18);
}
.brand-badge {
    background: rgba(255,255,255,0.16);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* Hero Banner */
.hero-box {
    background: linear-gradient(120deg, #0D2B6B 0%, #1D56C4 55%, #2B7AF0 100%);
    border-radius: 20px;
    padding: 34px 38px;
    color: white;
    box-shadow: 0 14px 32px rgba(13, 43, 107, 0.22);
    margin-bottom: 22px;
}
.hero-tag {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 12px;
}
.hero-title {
    font-size: 2.25rem;
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 8px 0;
}
.hero-sub {
    font-size: 0.98rem;
    color: #E2ECFF;
    max-width: 720px;
    margin-bottom: 0;
}
.hero-stats {
    display: flex;
    gap: 28px;
    margin-top: 22px;
    padding-top: 18px;
    border-top: 1px solid rgba(255,255,255,0.18);
}
.hero-stat-item b {
    font-size: 1.45rem;
    font-weight: 800;
    display: block;
}
.hero-stat-item span {
    font-size: 0.8rem;
    color: #CFE0FF;
}

/* Kartu Segmen */
.segmen-card {
    background: white;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
    border: 1px solid #E6ECF5;
    margin-bottom: 14px;
}
.segmen-pill {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    color: white;
}
.segmen-price {
    font-size: 1.9rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin-top: 8px;
}
.segmen-meta {
    font-size: 0.85rem;
    color: #64748B;
    margin-top: 6px;
}

/* Strip Info Peta */
.map-strip {
    background: linear-gradient(90deg, #EAF2FF 0%, #F5F9FF 100%);
    border: 1px solid #C8DCFF;
    border-radius: 14px;
    padding: 14px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 12px 0 18px 0;
    color: #163B82;
    font-weight: 600;
    font-size: 0.95rem;
}

/* Komponen Dalam Kartu Properti */
.prop-img {
    width: 100%;
    height: 160px;
    object-fit: cover;
    border-radius: 10px;
    display: block;
    background: #E2E8F0;
}
.prop-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
    margin-bottom: 4px;
}
.prop-price {
    font-size: 1.2rem;
    font-weight: 800;
    color: #173F8A;
}
.prop-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #1E293B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.prop-loc {
    font-size: 0.82rem;
    color: #64748B;
    margin: 2px 0 6px 0;
}
.prop-note {
    font-size: 0.72rem;
    font-weight: 700;
    color: #92400E;
    background: #FEF3C7;
    padding: 3px 8px;
    border-radius: 6px;
    display: inline-block;
    margin-bottom: 6px;
}

/* Banner Rekomendasi */
.showcase-banner {
    background: linear-gradient(135deg, #FCE7F3 0%, #EFF6FF 100%);
    border: 1px solid #DBEAFE;
    border-radius: 20px;
    padding: 22px 24px;
    margin-top: 24px;
    margin-bottom: 14px;
}
.showcase-badge {
    display: inline-block;
    background: #DB2777;
    color: white;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EBF5;
}
</style>
""", unsafe_allow_html=True)

# ================= KONFIGURASI & DATA (SELARAS LAPORAN EDA & MODELLING) =================
FITUR = [
    "price_num_log",
    "surface_area_num_log",
    "price_per_m2_log",
    "building_land_ratio",
    "bed",
    "bath",
    "carport",
]
NAMA = ["Ekonomis", "Menengah", "Premium"]
WARNA = {"Ekonomis": "#0D9488", "Menengah": "#2563EB", "Premium": "#7C3AED"}
DESKRIPSI_SEGMEN = {
    "Ekonomis": "Hunian terjangkau & kompak (median Rp650 jt, LT 100 m², LB 64 m², 2 KT, 1 KM)",
    "Menengah": "Hunian keluarga & bertingkat (median Rp1,79 M, LT 135 m², LB 142,5 m², 3 KT, 3 KM)",
    "Premium": "Hunian luas & harga tinggi (median Rp3,87 M, LT 383 m², LB 250 m², 5 KT, 4 KM, 2 Carport)",
}
KOLOM = {
    "kecamatan": "Kecamatan",
    "kabupaten": "Kabupaten",
    "segmen": "Segmen",
    "price_num": "Harga (Rp)",
    "surface_area_num": "Luas tanah (m²)",
    "building_area_num": "Luas bangunan (m²)",
    "bed": "Kamar tidur",
    "bath": "Kamar mandi",
    "carport": "Carport",
}

KOORDINAT = {
    "Ngaglik": (-7.718, 110.400), "Depok": (-7.762, 110.395), "Sleman": (-7.690, 110.345),
    "Kalasan": (-7.755, 110.470), "Mlati": (-7.740, 110.358), "Gamping": (-7.795, 110.320),
    "Ngemplak": (-7.705, 110.445), "Maguwoharjo": (-7.765, 110.425), "Banguntapan": (-7.825, 110.410),
    "Kasihan": (-7.830, 110.325), "Umbulharjo": (-7.815, 110.388), "Bantul": (-7.888, 110.330),
    "Godean": (-7.768, 110.295), "Purwomartani": (-7.750, 110.455), "Condong Catur": (-7.750, 110.408),
    "Sedayu": (-7.815, 110.265), "Jetis": (-7.780, 110.365), "Kaliurang": (-7.600, 110.425),
    "Berbah": (-7.805, 110.450), "Sewon": (-7.845, 110.362), "Wirobrajan": (-7.802, 110.350),
    "Prambanan": (-7.770, 110.495), "Gondokusuman": (-7.785, 110.383), "Kotagede": (-7.822, 110.400),
    "Sayegan": (-7.725, 110.300), "Mantrijeron": (-7.820, 110.358), "Sentolo": (-7.840, 110.220),
    "Kulonprogo": (-7.860, 110.160), "Pakem": (-7.665, 110.420), "Kraton": (-7.808, 110.362),
    "Plered": (-7.865, 110.408), "Cebongan": (-7.722, 110.330), "Tegalrejo": (-7.780, 110.350),
    "Pogung": (-7.760, 110.373), "Caturtunggal": (-7.772, 110.395), "Turi": (-7.650, 110.370),
    "Danurejan": (-7.792, 110.372), "Wonosari": (-7.965, 110.600), "Pajangan": (-7.875, 110.290),
    "Wates": (-7.858, 110.158), "Demangan": (-7.783, 110.390), "Seturan": (-7.767, 110.410),
    "Tempel": (-7.660, 110.320), "Gedong Tengen": (-7.792, 110.360), "Gondomanan": (-7.803, 110.368),
    "Moyudan": (-7.770, 110.245), "Pandak": (-7.910, 110.295), "Jombor": (-7.748, 110.362),
    "Piyungan": (-7.840, 110.460), "Imogiri": (-7.925, 110.385), "Nanggulan": (-7.770, 110.200),
    "Nologaten": (-7.770, 110.402), "Mergangsan": (-7.815, 110.374), "Minggir": (-7.725, 110.245),
    "Playen": (-7.940, 110.545), "Pakualaman": (-7.800, 110.376), "Sidoarum": (-7.772, 110.315),
    "Bambanglipuro": (-7.945, 110.320), "Karangmojo": (-7.950, 110.660),
}


def rupiah(x):
    if x >= 1e9:
        return f"Rp{x / 1e9:.2f} M".replace(".", ",")
    return f"Rp{x / 1e6:.0f} jt"


@st.cache_data
def ilustrasi_rumah_svg(segmen: str, kecamatan: str, varian: int = 0) -> str:
    """Menghasilkan gambar ilustrasi rumah otomatis sesuai segmen & gaya fasad."""
    tema = {
        "Ekonomis": {
            "langit1": "#CCFBF1", "langit2": "#E0F2FE", "atap": "#0F766E",
            "dinding": "#FFFFFF", "aksen": "#14B8A6", "tanah": "#86EFAC", "label": "SEGMEN EKONOMIS"
        },
        "Menengah": {
            "langit1": "#DBEAFE", "langit2": "#EFF6FF", "atap": "#1E3A8A",
            "dinding": "#F8FAFC", "aksen": "#2563EB", "tanah": "#A7F3D0", "label": "SEGMEN MENENGAH"
        },
        "Premium": {
            "langit1": "#EDE9FE", "langit2": "#FCE7F3", "atap": "#4C1D95",
            "dinding": "#FFFBEB", "aksen": "#7C3AED", "tanah": "#99F6E4", "label": "SEGMEN PREMIUM"
        },
    }.get(segmen, {
        "langit1": "#DBEAFE", "langit2": "#EFF6FF", "atap": "#1E3A8A",
        "dinding": "#FFFFFF", "aksen": "#2563EB", "tanah": "#86EFAC", "label": "HUNIAN JOGJA"
    })

    kec_aman = html.escape(str(kecamatan))
    label_aman = html.escape(tema["label"])
    dua_lantai = (segmen in ["Menengah", "Premium"]) or (varian % 2 == 1)
    lantai_y = 52 if dua_lantai else 76
    tinggi_dinding = 74 if dua_lantai else 50
    jendela_atas = (
        "<rect x='172' y='64' width='36' height='18' rx='3' fill='#BAE6FD' stroke='#64748B' stroke-width='1.5'/>"
        "<rect x='224' y='64' width='36' height='18' rx='3' fill='#BAE6FD' stroke='#64748B' stroke-width='1.5'/>"
        "<rect x='276' y='64' width='36' height='18' rx='3' fill='#BAE6FD' stroke='#64748B' stroke-width='1.5'/>"
        if dua_lantai else ""
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 220" width="480" height="220">'
        f'<defs><linearGradient id="sky" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{tema["langit1"]}"/>'
        f'<stop offset="100%" stop-color="{tema["langit2"]}"/>'
        f'</linearGradient></defs>'
        f'<rect width="480" height="220" fill="url(#sky)"/>'
        f'<circle cx="390" cy="42" r="24" fill="#FFFFFF" opacity="0.7"/>'
        f'<circle cx="412" cy="46" r="18" fill="#FFFFFF" opacity="0.7"/>'
        f'<rect x="0" y="126" width="480" height="94" fill="{tema["tanah"]}" opacity="0.65"/>'
        f'<polygon points="0,145 480,126 480,220 0,220" fill="#DCFCE7" opacity="0.7"/>'
        f'<rect x="66" y="104" width="8" height="26" rx="3" fill="#78350F"/>'
        f'<circle cx="70" cy="92" r="22" fill="#22C55E"/>'
        f'<rect x="405" y="106" width="8" height="24" rx="3" fill="#78350F"/>'
        f'<circle cx="409" cy="94" r="20" fill="#16A34A"/>'
        f'<rect x="145" y="{lantai_y}" width="190" height="{tinggi_dinding}" rx="6" fill="{tema["dinding"]}" stroke="#CBD5E1" stroke-width="2"/>'
        f'<polygon points="132,{lantai_y + 2} 240,{max(16, lantai_y - 34)} 348,{lantai_y + 2}" fill="{tema["atap"]}"/>'
        f'<polygon points="240,{max(16, lantai_y - 34)} 348,{lantai_y + 2} 366,{lantai_y + 2} 248,{max(16, lantai_y - 34)}" fill="{tema["aksen"]}" opacity="0.85"/>'
        f'<rect x="172" y="92" width="26" height="34" rx="4" fill="{tema["aksen"]}"/>'
        f'<rect x="214" y="88" width="42" height="22" rx="4" fill="#BAE6FD" stroke="#64748B" stroke-width="1.5"/>'
        f'<rect x="272" y="88" width="42" height="22" rx="4" fill="#BAE6FD" stroke="#64748B" stroke-width="1.5"/>'
        f'{jendela_atas}'
        f'<polygon points="175,126 195,126 175,185 130,185" fill="#E2E8F0"/>'
        f'<rect x="14" y="14" width="142" height="26" rx="13" fill="#0F172A" opacity="0.78"/>'
        f'<text x="85" y="31" text-anchor="middle" fill="#FFFFFF" font-family="Arial, sans-serif" font-size="11" font-weight="bold">{label_aman}</text>'
        f'<rect x="14" y="182" width="195" height="24" rx="12" fill="#FFFFFF" opacity="0.92"/>'
        f'<text x="24" y="198" fill="#0F172A" font-family="Arial, sans-serif" font-size="11" font-weight="bold">Jogja • {kec_aman}</text>'
        f'</svg>'
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"


@st.cache_resource
def muat():
    df = pd.read_csv("rumah123_yogya_clean_new.csv")
    salah = df["kecamatan"].isin(["Maguwoharjo", "Sleman"])
    df.loc[salah, "kabupaten"] = "Sleman"

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FITUR])
    model = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42).fit(X)
    urut = df.groupby(model.labels_)["price_num"].median().sort_values().index
    nama = dict(zip(urut, NAMA))
    df["segmen"] = [nama[i] for i in model.labels_]
    return df, X, scaler, model, nama


@st.cache_data
def evaluasi(X):
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X)
        baris.append((k, m.inertia_, silhouette_score(X, m.labels_)))
    uji_k = pd.DataFrame(baris, columns=["k", "Inertia", "Silhouette"])

    label = {
        "K-Means": KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42).fit_predict(X),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=3, linkage="ward", metric="euclidean").fit_predict(X),
    }
    banding = pd.DataFrame([
        {
            "Algoritma": a,
            "Silhouette Score": silhouette_score(X, l),
            "Davies-Bouldin Index": davies_bouldin_score(X, l),
            "Calinski-Harabasz Index": calinski_harabasz_score(X, l),
        }
        for a, l in label.items()
    ])
    return uji_k, banding


df, X, scaler, model, nama = muat()


def navbar():
    st.markdown(
        f'<div class="top-navbar">'
        f'<div class="brand-logo">'
        f'<img src="{LOGO_URI}" alt="Logo wongjogja.com"/>'
        f'<span>wong<span style="color:#FBBF24;">jogja.com</span></span>'
        f'<span class="brand-badge">Portal Properti DIY</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def saring():
    lo, hi = float(df["price_num"].min() / 1e6), float(df["price_num"].max() / 1e6)

    if "flt_kab" not in st.session_state:
        st.session_state.flt_kab = []
    if "flt_kec" not in st.session_state:
        st.session_state.flt_kec = []
    if "flt_seg" not in st.session_state:
        st.session_state.flt_seg = []
    if "flt_harga" not in st.session_state:
        st.session_state.flt_harga = (lo, hi)

    st.sidebar.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">'
        f'<img src="{LOGO_URI}" style="width:36px;height:36px;border-radius:8px;border:1px solid #E2E8F0;" alt="Logo"/>'
        f'<div><div style="font-weight:800;font-size:1rem;color:#173F8A;line-height:1.1;">wongjogja.com</div>'
        f'<div style="font-size:0.72rem;color:#64748B;">Segmen & Cari Properti DIY</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    st.sidebar.markdown("### 🔍 Filter Properti")
    st.sidebar.caption("Sesuaikan wilayah, segmen, dan rentang harga")

    if st.sidebar.button("🔄 Reset Filter", use_container_width=True):
        st.session_state.flt_kab = []
        st.session_state.flt_kec = []
        st.session_state.flt_seg = []
        st.session_state.flt_harga = (lo, hi)
        st.rerun()

    kab = st.sidebar.multiselect(
        "Kabupaten / Kota",
        sorted(df["kabupaten"].unique()),
        placeholder="Semua Kabupaten",
        key="flt_kab",
    )
    d = df[df["kabupaten"].isin(kab)] if kab else df

    kec_tersedia = sorted(d["kecamatan"].unique())
    st.session_state.flt_kec = [k for k in st.session_state.flt_kec if k in kec_tersedia]

    kec = st.sidebar.multiselect(
        "Kecamatan / Kawasan",
        kec_tersedia,
        placeholder="Semua Kecamatan",
        key="flt_kec",
    )
    d = d[d["kecamatan"].isin(kec)] if kec else d

    seg = st.sidebar.multiselect(
        "Segmen Hunian",
        NAMA,
        placeholder="Semua Segmen",
        key="flt_seg",
    )
    d = d[d["segmen"].isin(seg)] if seg else d

    h_min, h_max = st.session_state.flt_harga
    h_min = max(lo, min(float(h_min), hi))
    h_max = max(h_min, min(float(h_max), hi))
    st.session_state.flt_harga = (h_min, h_max)

    a, b = st.sidebar.slider(
        "Rentang Harga (Juta Rp)",
        lo,
        hi,
        key="flt_harga",
    )
    hasil = d[d["price_num"].between(a * 1e6 - 1, b * 1e6 + 1)]
    st.sidebar.divider()
    st.sidebar.info(f"Menampilkan **{len(hasil):,}** dari **{len(df):,}** listing bersih di DIY.")
    return hasil


def peta_jogja(d):
    st.markdown(
        '<div class="map-strip">'
        '<div>📍 <b>Peta Persebaran Segmen & Harga Properti DIY</b> — Profil wilayah berdasarkan kecamatan (1.435 listing bersih)</div>'
        '<div style="font-size:0.82rem;color:#2563EB;">Interaktif • Zoom & Hover</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_mode, _ = st.columns([2, 3])
    with col_mode:
        mode = st.radio("Mode pewarnaan peta:", ["Segmen terbanyak", "Median harga"], horizontal=True)

    g = d.groupby("kecamatan").agg(
        jumlah=("price_num", "size"),
        median=("price_num", "median"),
        dominan=("segmen", lambda x: x.mode().iat[0]),
    )
    porsi = pd.crosstab(d["kecamatan"], d["segmen"]).reindex(columns=NAMA, fill_value=0)
    g = g.join(porsi).reset_index()
    g = g[g["kecamatan"].isin(KOORDINAT)]
    g["lat"] = [KOORDINAT[k][0] for k in g["kecamatan"]]
    g["lon"] = [KOORDINAT[k][1] for k in g["kecamatan"]]
    g["Median harga"] = g["median"].map(rupiah)
    g["Harga (M)"] = g["median"] / 1e9

    opsi = dict(
        lat="lat", lon="lon", size="jumlah", size_max=42, zoom=10, height=540,
        center={"lat": -7.79, "lon": 110.37}, hover_name="kecamatan",
        hover_data={
            "jumlah": True, "Median harga": True, "Ekonomis": True,
            "Menengah": True, "Premium": True, "lat": False, "lon": False,
            "Harga (M)": False, "dominan": False,
        },
        map_style="carto-positron",
    )
    if mode == "Segmen terbanyak":
        fig = px.scatter_map(
            g, color="dominan", color_discrete_map=WARNA,
            category_orders={"dominan": NAMA}, labels={"dominan": "Segmen Dominan"},
            opacity=0.9, **opsi
        )
    else:
        batas_bawah = float(g["Harga (M)"].quantile(0.05)) if len(g) > 1 else 0.2
        batas_atas = float(g["Harga (M)"].quantile(0.92)) if len(g) > 1 else float(g["Harga (M)"].max())
        batas_atas = max(batas_atas, batas_bawah + 0.5)
        fig = px.scatter_map(
            g, color="Harga (M)",
            color_continuous_scale="YlOrRd",
            range_color=[batas_bawah, batas_atas],
            opacity=0.92,
            **opsi
        )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
    st.caption("Catatan: Ukuran lingkaran mewakili jumlah listing. Koordinat merupakan titik tengah perkiraan kecamatan/kawasan (bukan input jarak clustering).")


def peta_segmen():
    navbar()
    d = saring()

    median_all = rupiah(d["price_num"].median()) if not d.empty else "-"
    kec_count = d["kecamatan"].nunique() if not d.empty else 0

    st.markdown(
        f'<div class="hero-box">'
        f'<div class="hero-tag">✨ Segmentasi Pasar Properti DIY • K-Means (k = 3)</div>'
        f'<h1 class="hero-title">Segmentasi Pasar Rumah di Daerah Istimewa Yogyakarta</h1>'
        f'<p class="hero-sub">Analisis 1.435 listing rumah bersih dari wongjogja.com menggunakan 7 fitur ter-scaling (StandardScaler) dengan profil wilayah berbasis kecamatan.</p>'
        f'<div class="hero-stats">'
        f'<div class="hero-stat-item"><b>{len(d):,}</b><span>Listing Sesuai Filter</span></div>'
        f'<div class="hero-stat-item"><b>{median_all}</b><span>Median Harga Keseluruhan</span></div>'
        f'<div class="hero-stat-item"><b>{kec_count}</b><span>Kecamatan / Kawasan</span></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if d.empty:
        st.warning("Tidak ada rumah yang cocok dengan filter saat ini. Silakan longgarkan filter di sidebar kiri.")
        return

    for kolom, n in zip(st.columns(3), NAMA):
        x = d[d["segmen"] == n]
        harga = rupiah(x["price_num"].median()) if len(x) else "-"
        porsi = (len(x) / len(d) * 100) if len(d) else 0
        kolom.markdown(
            f'<div class="segmen-card" style="border-top: 4px solid {WARNA[n]};">'
            f'<span class="segmen-pill" style="background:{WARNA[n]};">{n} • {porsi:.1f}%</span>'
            f'<div class="segmen-price">{harga}</div>'
            f'<div class="segmen-meta"><b>{len(x):,} unit</b> • Median harga segmen</div>'
            f'<div style="font-size:0.78rem;color:#64748B;margin-top:8px;">{DESKRIPSI_SEGMEN[n]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    peta_jogja(d)

    st.markdown("### 📊 Analisis Perbandingan Harga & Wilayah")
    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.scatter(
            d, x="surface_area_num", y="price_num", color="segmen",
            color_discrete_map=WARNA, category_orders={"segmen": NAMA},
            hover_data=["kecamatan"], labels=KOLOM, log_x=True, log_y=True,
            title="Hubungan Luas Tanah & Harga per Segmen (Skala Log)",
        )
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with kanan:
        top = d["kecamatan"].value_counts().head(10).index
        hitung = d[d["kecamatan"].isin(top)].groupby(["kecamatan", "segmen"]).size().reset_index(name="Jumlah")
        fig = px.bar(
            hitung, x="Jumlah", y="kecamatan", color="segmen", color_discrete_map=WARNA,
            category_orders={"segmen": NAMA, "kecamatan": list(top)}, labels=KOLOM,
            title="Komposisi Segmen pada Top 10 Kecamatan Terbanyak",
        )
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)


def cari_rumah():
    navbar()
    d = saring()

    st.markdown(
        '<div class="hero-box" style="padding: 26px 32px;">'
        '<div class="hero-tag">🔎 Pencarian Listing Properti</div>'
        '<h1 class="hero-title" style="font-size:1.85rem;">Cari Rumah Sesuai Budget & Spesifikasi</h1>'
        '<p class="hero-sub">Jelajahi listing rumah pada dataset bersih (1.435 baris) berdasarkan segmen K-Means, spesifikasi ruangan, dan lokasi di DIY.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([3, 1.5, 1.5, 1.5])
    with c1:
        kata_kunci = st.text_input("Cari lokasi / kecamatan", placeholder="Contoh: Ngaglik, Depok, Mlati, Kalasan...")
    with c2:
        min_kt = st.number_input("Min. Kamar Tidur", 1, int(df["bed"].max()), 1)
    with c3:
        min_km = st.number_input("Min. Kamar Mandi", 1, int(df["bath"].max()), 1)
    with c4:
        urutkan = st.selectbox("Urutkan", ["Termurah", "Termahal", "Tanah Terluas"])

    sembunyikan_lb_lebih = st.checkbox(
        "Sembunyikan listing dengan Luas Bangunan > Luas Tanah (rumah bertingkat / rasio B/L > 1)",
        value=False,
    )

    if kata_kunci.strip():
        d = d[
            d["kecamatan"].str.contains(kata_kunci, case=False, na=False)
            | d["kabupaten"].str.contains(kata_kunci, case=False, na=False)
        ]

    d = d[(d["bed"] >= min_kt) & (d["bath"] >= min_km)]

    if sembunyikan_lb_lebih:
        d = d[d["building_area_num"] <= d["surface_area_num"]]

    if urutkan == "Termurah":
        d = d.sort_values("price_num", ascending=True)
    elif urutkan == "Termahal":
        d = d.sort_values("price_num", ascending=False)
    else:
        d = d.sort_values("surface_area_num", ascending=False)

    st.markdown(f"**Ditemukan {len(d):,} properti** yang sesuai kriteria kamu:")

    tab_kartu, tab_tabel = st.tabs(["🖼️ Katalog Bergambar", "📋 Tabel Lengkap"])

    with tab_kartu:
        if d.empty:
            st.info("Tidak ada properti yang cocok dengan pencarianmu.")
        else:
            tampil = d.head(12)
            cols = st.columns(4)
            for idx, (_, row) in enumerate(tampil.iterrows()):
                warna_badge = WARNA.get(row["segmen"], "#2563EB")
                img_src = ilustrasi_rumah_svg(row["segmen"], row["kecamatan"], idx)
                judul_rumah = html.escape(f"Rumah {row['segmen']} di {row['kecamatan']}")
                lokasi_rumah = html.escape(f"{row['kecamatan']}, {row['kabupaten']}")
                lb_lebih = row["building_area_num"] > row["surface_area_num"]
                catatan_html = '<div class="prop-note">🏢 LB &gt; LT (rumah bertingkat / rasio &gt; 1)</div>' if lb_lebih else ""
                with cols[idx % 4]:
                    with st.container(border=True):
                        st.markdown(
                            f'<img src="{img_src}" class="prop-img" alt="{judul_rumah}"/>'
                            f'<div class="prop-top-row">'
                            f'<span class="prop-price">{rupiah(row["price_num"])}</span>'
                            f'<span class="segmen-pill" style="background:{warna_badge};">{html.escape(str(row["segmen"]))}</span>'
                            f'</div>'
                            f'<div class="prop-title">{judul_rumah}</div>'
                            f'<div class="prop-loc">{lokasi_rumah}</div>'
                            f'{catatan_html}',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"🛏️ {int(row['bed'])}  •  🚿 {int(row['bath'])}  •  "
                            f"🚗 {int(row['carport'])}  •  LT: {int(row['surface_area_num'])} m²  •  "
                            f"LB: {int(row['building_area_num'])} m²"
                        )

            if not d.empty:
                st.markdown(
                    '<div class="showcase-banner">'
                    '<span class="showcase-badge">⭐ PROFIL REPRESENTATIF PER KLASTER</span>'
                    '<div style="font-size:1.35rem;font-weight:800;color:#0F172A;">Contoh Listing di Tiap Segmen</div>'
                    '<div style="font-size:0.88rem;color:#475569;">Satu contoh listing dari hasil filter saat ini untuk tiap segmen K-Means</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                pilihan = []
                for n in NAMA:
                    sub = d[d["segmen"] == n]
                    if not sub.empty:
                        pilihan.append(sub.iloc[0])
                if pilihan:
                    p_cols = st.columns(len(pilihan))
                    for idx, (p_col, item) in enumerate(zip(p_cols, pilihan)):
                        img_p = ilustrasi_rumah_svg(item["segmen"], item["kecamatan"], idx + 3)
                        lb_lebih_p = item["building_area_num"] > item["surface_area_num"]
                        catatan_p = '<div class="prop-note">🏢 LB &gt; LT (rumah bertingkat / rasio &gt; 1)</div>' if lb_lebih_p else ""
                        with p_col:
                            with st.container(border=True):
                                st.markdown(
                                    f'<img src="{img_p}" class="prop-img" alt="Contoh {html.escape(str(item["segmen"]))}"/>'
                                    f'<div class="prop-price" style="margin-top:10px;">{rupiah(item["price_num"])}</div>'
                                    f'<div class="prop-title">Segmen {html.escape(str(item["segmen"]))} • {html.escape(str(item["kecamatan"]))}</div>'
                                    f'<div class="prop-loc">{html.escape(str(item["kecamatan"]))}, {html.escape(str(item["kabupaten"]))}</div>'
                                    f'{catatan_p}',
                                    unsafe_allow_html=True,
                                )
                                st.caption(
                                    f"🛏️ {int(item['bed'])}  •  🚿 {int(item['bath'])}  •  "
                                    f"LT: {int(item['surface_area_num'])} m²  •  LB: {int(item['building_area_num'])} m²"
                                )

            if len(d) > 12:
                st.caption(f"Menampilkan 12 kartu teratas dari {len(d):,} properti. Gunakan tab 'Tabel Lengkap' untuk melihat semua data.")

    with tab_tabel:
        d_tabel = d[list(KOLOM)]
        st.dataframe(d_tabel.rename(columns=KOLOM), use_container_width=True, hide_index=True)

    st.download_button("⬇️ Unduh Hasil Pencarian (CSV)", d[list(KOLOM)].to_csv(index=False), "hasil_cari_rumah.csv", "text/csv")


def cek_segmen():
    navbar()
    st.markdown(
        '<div class="hero-box" style="padding: 26px 32px;">'
        '<div class="hero-tag">🧮 Simulasi Jarak Klaster • 7 Fitur Ter-Scaling</div>'
        '<h1 class="hero-title" style="font-size:1.85rem;">Cek Segmen Rumah Berdasarkan Model K-Means</h1>'
        '<p class="hero-sub">Prediksi dihitung dari jarak Euclidean ke pusat 3 klaster pada 7 fitur yang distandardisasi dengan StandardScaler (bukan aturan tunggal harga atau luas tanah).</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    batas = lambda v, c: float(np.clip(v, df[c].min(), df[c].max()))
    with st.container(border=True):
        a, b = st.columns(2)
        harga = a.number_input("Harga Properti (Juta Rp)", 230.0, 10000.0, 1000.0, 50.0) * 1e6
        tanah = a.number_input("Luas Tanah (m²)", 60.0, 999.0, 120.0)
        bangunan = a.number_input("Luas Bangunan (m²)", 30.0, 626.0, 100.0)
        bed = b.number_input("Jumlah Kamar Tidur", 1, 8, 3)
        bath = b.number_input("Jumlah Kamar Mandi", 1, 7, 2)
        carport = b.number_input("Kapasitas Carport", 0, 4, 1)

    harga_m2_eff = batas(harga / bangunan, "price_per_m2")
    rasio_bl_eff = batas(bangunan / tanah, "building_land_ratio")

    baru = pd.DataFrame([{
        "price_num_log": np.log(harga),
        "surface_area_num_log": np.log(tanah),
        "price_per_m2_log": np.log(harga_m2_eff),
        "building_land_ratio": rasio_bl_eff,
        "bed": bed,
        "bath": bath,
        "carport": carport,
    }])

    X_baru = scaler.transform(baru[FITUR])
    cluster_idx = model.predict(X_baru)[0]
    hasil = nama[cluster_idx]

    jarak_klaster = {
        seg_nama: float(np.linalg.norm(X_baru[0] - model.cluster_centers_[cid]))
        for cid, seg_nama in nama.items()
    }

    ka_img, ka_info = st.columns([1, 2.5])
    with ka_img:
        st.image(ilustrasi_rumah_svg(hasil, "DIY", 1), use_container_width=True)
    with ka_info:
        st.markdown(
            f'<div class="segmen-card" style="border-left: 6px solid {WARNA[hasil]};">'
            f'<span class="segmen-pill" style="background:{WARNA[hasil]};">Hasil Klasterisasi K-Means</span>'
            f'<div class="segmen-price">Rumah ini masuk segmen {hasil}</div>'
            f'<div class="segmen-meta">{DESKRIPSI_SEGMEN[hasil]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    med = df[df["segmen"] == hasil][["price_num", "surface_area_num", "building_area_num"]].median()
    for kolom, label, nilai, m, fmt in zip(
            st.columns(3), ["Harga Input", "Luas Tanah", "Luas Bangunan"], [harga, tanah, bangunan], med,
            [rupiah, lambda v: f"{v:.0f} m²", lambda v: f"{v:.0f} m²"]):
        kolom.metric(label, fmt(nilai), f"{(nilai / m - 1) * 100:+.0f}% dibanding median {hasil}",
                     delta_color="off")

    st.markdown("### 💡 Kenapa Rumah Ini Masuk Segmen Tersebut?")
    med_all = (
        df.groupby("segmen")[["price_num", "price_per_m2", "surface_area_num", "building_area_num", "building_land_ratio", "bed", "bath", "carport"]]
        .median()
        .reindex(NAMA)
    )
    p_prem = med_all.loc["Premium"]

    alasan_utama = (
        "Model **K-Means (`k = 3`)** menghitung jarak Euclidean gabungan pada **7 fitur ter-scaling** "
        "(`price_num_log`, `surface_area_num_log`, `price_per_m2_log`, `building_land_ratio`, `bed`, `bath`, dan `carport`) "
        "setelah `StandardScaler`—bukan sekadar ambang batas satu fitur seperti harga atau luas tanah saja."
    )
    if hasil != "Premium" and harga >= p_prem["price_num"]:
        alasan_khusus = (
            f"Meskipun **harga input ({rupiah(harga)})** berada di atas median **Premium ({rupiah(p_prem['price_num'])})**, "
            f"profil fisik/kapasitas ruangnya (**LT {tanah:.0f} m², LB {bangunan:.0f} m², {bed} KT, {bath} KM, {carport} Carport**) "
            f"masih jauh dari profil median **Premium** (median **LT {p_prem['surface_area_num']:.0f} m², LB {p_prem['building_area_num']:.0f} m², "
            f"{p_prem['bed']:.0f} KT, {p_prem['bath']:.0f} KM, {p_prem['carport']:.0f} Carport**), sehingga jarak totalnya paling dekat ke pusat **{hasil}**."
        )
    else:
        alasan_khusus = (
            f"Gabungan fitur input (**{rupiah(harga)}**, **LT {tanah:.0f} m²**, **LB {bangunan:.0f} m²**, rasio B/L **{rasio_bl_eff:.2f}**, "
            f"**{bed} KT**, **{bath} KM**, **{carport} Carport**) memiliki jarak Euclidean terkecil ke pusat klaster **{hasil}**."
        )

    st.info(f"{alasan_utama}\n\n{alasan_khusus}")

    c_jarak = st.columns(3)
    for col_j, seg_n in zip(c_jarak, NAMA):
        status = "Jarak Terdekat ✓" if seg_n == hasil else "Lebih jauh"
        col_j.metric(
            f"Jarak ke Pusat {seg_n}",
            f"{jarak_klaster[seg_n]:.2f}",
            status,
            delta_color="normal" if seg_n == hasil else "off",
        )

    st.markdown("### 📋 Profil Median Tiap Segmen pada Data Asli (1.435 Listing)")
    penjelasan_segmen = {
        "Ekonomis": (
            "Klaster dengan proporsi terbesar pada data DIY: harga terjangkau, lahan & bangunan kompak, "
            "serta jumlah kamar tidur, kamar mandi, dan carport paling ringkas."
        ),
        "Menengah": (
            "Klaster hunian keluarga/bertingkat dengan harga menengah-atas, rasio bangunan terhadap lahan sekitar 1,03, "
            "serta umumnya memiliki 3 kamar tidur dan 3 kamar mandi."
        ),
        "Premium": (
            "Klaster hunian berharga tinggi dengan skala lahan dan bangunan paling luas, jumlah kamar tidur/mandi terbanyak, "
            "serta carport lebih banyak."
        ),
    }

    cols_desc = st.columns(3)
    for col_d, seg_n in zip(cols_desc, NAMA):
        m_row = med_all.loc[seg_n]
        jml_seg = int((df["segmen"] == seg_n).sum())
        with col_d:
            with st.container(border=True):
                st.markdown(
                    f'<span class="segmen-pill" style="background:{WARNA[seg_n]};">{seg_n} ({jml_seg} listing)</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(penjelasan_segmen[seg_n])
                st.caption(
                    f"Median: **{rupiah(m_row['price_num'])}** • "
                    f"Harga/m² **{rupiah(m_row['price_per_m2'])}** • "
                    f"LT **{m_row['surface_area_num']:.0f} m²** • "
                    f"LB **{m_row['building_area_num']:.1f} m²** • "
                    f"**{m_row['bed']:.0f} KT / {m_row['bath']:.0f} KM / {m_row['carport']:.0f} Carport**"
                )


def tentang_model():
    navbar()
    st.markdown(
        '<div class="hero-box" style="padding: 26px 32px;">'
        '<div class="hero-tag">📊 Evaluasi & Profil Klaster • Minggu 12 & 13</div>'
        '<h1 class="hero-title" style="font-size:1.85rem;">Tentang Model Clustering (K-Means vs Hierarchical)</h1>'
        '<p class="hero-sub">Dilatih pada 1.435 listing bersih dengan 7 fitur ter-scaling (StandardScaler), k = 3, init="k-means++", n_init=10, dan random_state=42.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    uji_k, banding = evaluasi(X)
    a, b = st.columns(2)
    with a:
        fig1 = px.line(uji_k, x="k", y="Inertia", markers=True, title="Elbow Method: Inertia / WCSS (k = 2 sampai 10)")
        fig1.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig1, use_container_width=True)
    with b:
        fig2 = px.line(uji_k, x="k", y="Silhouette", markers=True, title="Silhouette Score (k = 2 sampai 10)")
        fig2.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Perbandingan K-Means vs Hierarchical Clustering (Ward, k = 3)")
    st.dataframe(banding.round(4), use_container_width=True, hide_index=True)

    st.subheader("Profil Median Tiap Segmen pada Data Asli (1.435 Listing)")
    kol = ["price_num", "price_per_m2", "surface_area_num", "building_area_num", "building_land_ratio", "bed", "bath", "carport"]
    profil_df = (
        df.groupby("segmen")[kol]
        .median()
        .reindex(NAMA)
        .rename(columns={
            **KOLOM,
            "price_per_m2": "Harga per m² bangunan (Rp)",
            "building_land_ratio": "Rasio B/L",
        })
    )
    st.dataframe(profil_df, use_container_width=True)


st.navigation([
    st.Page(peta_segmen, title="Peta segmen", icon="🗺️", default=True),
    st.Page(cari_rumah, title="Cari rumah", icon="🔍"),
    st.Page(cek_segmen, title="Cek segmen rumah", icon="🧮"),
    st.Page(tentang_model, title="Tentang model", icon="📊"),
]).run()

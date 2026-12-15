import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="RumahJogja AI | Segmen & Pencarian Properti DIY",
    page_icon="🏠",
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

/* Sembunyikan padding atas bawaan agar navbar lebih rapat */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Top Navbar ala Portal Properti */
.top-navbar {
    background: #173F8A;
    color: white;
    padding: 14px 28px;
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(23, 63, 138, 0.18);
}
.brand-logo {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.brand-badge {
    background: rgba(255,255,255,0.16);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}
.nav-links {
    display: flex;
    gap: 20px;
    font-size: 0.88rem;
    font-weight: 500;
    color: #DCE8FF;
}

/* Hero Banner Biru Royal */
.hero-box {
    background: linear-gradient(120deg, #0D2B6B 0%, #1D56C4 55%, #2B7AF0 100%);
    border-radius: 20px;
    padding: 36px 40px;
    color: white;
    position: relative;
    overflow: hidden;
    box-shadow: 0 14px 32px rgba(13, 43, 107, 0.22);
    margin-bottom: 22px;
}
.hero-tag {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(6px);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 12px;
}
.hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 8px 0;
}
.hero-sub {
    font-size: 1rem;
    color: #E2ECFF;
    max-width: 680px;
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

/* Kartu Segmen (KPI Cards) */
.segmen-card {
    background: white;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
    border: 1px solid #E6ECF5;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 14px;
}
.segmen-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 26px rgba(15, 23, 42, 0.09);
}
.segmen-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    color: white;
    margin-bottom: 10px;
}
.segmen-price {
    font-size: 1.95rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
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
    margin: 10px 0 18px 0;
    color: #163B82;
    font-weight: 600;
    font-size: 0.95rem;
}

/* Kartu Listing Properti di Halaman Cari Rumah */
.prop-card {
    background: white;
    border-radius: 16px;
    padding: 18px 20px;
    border: 1px solid #E5EBF5;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 14px;
}
.prop-price {
    font-size: 1.35rem;
    font-weight: 800;
    color: #173F8A;
}
.prop-loc {
    font-size: 0.95rem;
    font-weight: 600;
    color: #1E293B;
    margin: 4px 0 10px 0;
}
.prop-specs {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.82rem;
    color: #475569;
}
.spec-chip {
    background: #F1F5F9;
    padding: 4px 10px;
    border-radius: 8px;
    font-weight: 600;
}

/* Styling Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EBF5;
}
</style>
""", unsafe_allow_html=True)

# ================= KONFIGURASI & DATA =================
FITUR = ["price_num_log", "surface_area_num_log", "price_per_m2_log",
         "building_land_ratio", "bed", "bath", "carport"]
NAMA = ["Ekonomis", "Menengah", "Premium"]
WARNA = {"Ekonomis": "#0D9488", "Menengah": "#2563EB", "Premium": "#7C3AED"}
DESKRIPSI_SEGMEN = {
    "Ekonomis": "Hunian terjangkau & kompak untuk keluarga muda",
    "Menengah": "Keseimbangan luas bangunan & lokasi strategis",
    "Premium": "Hunian luas, fasilitas lengkap & kawasan elite",
}
KOLOM = {"kecamatan": "Kecamatan", "kabupaten": "Kabupaten", "segmen": "Segmen",
         "price_num": "Harga (Rp)", "surface_area_num": "Luas tanah (m²)",
         "building_area_num": "Luas bangunan (m²)", "bed": "Kamar tidur",
         "bath": "Kamar mandi", "carport": "Carport"}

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


@st.cache_resource
def muat():
    df = pd.read_csv("rumah123_yogya_clean_new.csv")
    salah = df["kecamatan"].isin(["Maguwoharjo", "Sleman"])
    df.loc[salah, "kabupaten"] = "Sleman"

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FITUR])
    model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    urut = df.groupby(model.labels_)["price_num"].median().sort_values().index
    nama = dict(zip(urut, NAMA))
    df["segmen"] = [nama[i] for i in model.labels_]
    return df, X, scaler, model, nama


@st.cache_data
def evaluasi(X):
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        baris.append((k, m.inertia_, silhouette_score(X, m.labels_)))
    uji_k = pd.DataFrame(baris, columns=["k", "Inertia", "Silhouette"])

    label = {"K-Means": KMeans(3, n_init=10, random_state=42).fit_predict(X),
             "Hierarchical (Ward)": AgglomerativeClustering(3).fit_predict(X)}
    banding = pd.DataFrame([
        {"Algoritma": a, "Silhouette": silhouette_score(X, l),
         "Davies-Bouldin": davies_bouldin_score(X, l),
         "Calinski-Harabasz": calinski_harabasz_score(X, l)}
        for a, l in label.items()])
    return uji_k, banding


df, X, scaler, model, nama = muat()


def navbar():
    st.markdown("""
    <div class="top-navbar">
        <div class="brand-logo">
            <span>🏠 RumahJogja<span style="color:#60A5FA;">AI</span></span>
            <span class="brand-badge">Data Rumah123 • DIY</span>
        </div>
        <div class="nav-links">
            <span>Peta Harga Properti</span>
            <span>•</span>
            <span>Segmentasi K-Means</span>
            <span>•</span>
            <span>Simulasi Segmen</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def saring():
    st.sidebar.markdown("### 🔍 Filter Properti")
    st.sidebar.caption("Sesuaikan wilayah, segmen, dan rentang harga")
    kab = st.sidebar.multiselect("Kabupaten / Kota", sorted(df["kabupaten"].unique()), placeholder="Semua Kabupaten")
    d = df[df["kabupaten"].isin(kab)] if kab else df
    kec = st.sidebar.multiselect("Kecamatan / Kawasan", sorted(d["kecamatan"].unique()), placeholder="Semua Kecamatan")
    d = d[d["kecamatan"].isin(kec)] if kec else d
    seg = st.sidebar.multiselect("Segmen Hunian", NAMA, placeholder="Semua Segmen")
    d = d[d["segmen"].isin(seg)] if seg else d
    lo, hi = float(df["price_num"].min() / 1e6), float(df["price_num"].max() / 1e6)
    a, b = st.sidebar.slider("Rentang Harga (Juta Rp)", lo, hi, (lo, hi))
    st.sidebar.divider()
    st.sidebar.info(f"Menampilkan **{len(d[d['price_num'].between(a * 1e6 - 1, b * 1e6 + 1)]):,}** dari **{len(df):,}** properti di DIY.")
    return d[d["price_num"].between(a * 1e6 - 1, b * 1e6 + 1)]


def peta_jogja(d):
    st.markdown("""
    <div class="map-strip">
        <div>📍 <b>Peta Harga Properti DIY</b> — Jelajahi sebaran segmen dan median harga per kecamatan di Yogyakarta</div>
        <div style="font-size:0.82rem;color:#2563EB;">Interaktif • Zoom & Hover</div>
    </div>
    """, unsafe_allow_html=True)

    col_mode, _ = st.columns([2, 3])
    with col_mode:
        mode = st.radio("Mode pewarnaan peta:", ["Segmen terbanyak", "Median harga"], horizontal=True)

    g = d.groupby("kecamatan").agg(jumlah=("price_num", "size"), median=("price_num", "median"),
                                   dominan=("segmen", lambda x: x.mode().iat[0]))
    porsi = pd.crosstab(d["kecamatan"], d["segmen"]).reindex(columns=NAMA, fill_value=0)
    g = g.join(porsi).reset_index()
    g = g[g["kecamatan"].isin(KOORDINAT)]
    g["lat"] = [KOORDINAT[k][0] for k in g["kecamatan"]]
    g["lon"] = [KOORDINAT[k][1] for k in g["kecamatan"]]
    g["Median harga"] = g["median"].map(rupiah)
    g["Harga (M)"] = g["median"] / 1e9

    opsi = dict(lat="lat", lon="lon", size="jumlah", size_max=42, zoom=10, height=540,
                center={"lat": -7.79, "lon": 110.37}, hover_name="kecamatan",
                hover_data={"jumlah": True, "Median harga": True, "Ekonomis": True,
                            "Menengah": True, "Premium": True, "lat": False, "lon": False,
                            "Harga (M)": False, "dominan": False},
                map_style="carto-positron")
    if mode == "Segmen terbanyak":
        fig = px.scatter_map(g, color="dominan", color_discrete_map=WARNA,
                             category_orders={"dominan": NAMA}, labels={"dominan": "Segmen Dominan"}, **opsi)
    else:
        fig = px.scatter_map(g, color="Harga (M)", color_continuous_scale="Blues", **opsi)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
    st.caption("Catatan: Ukuran lingkaran mewakili jumlah listing properti. Koordinat merupakan titik tengah perkiraan kecamatan/kawasan.")


def peta_segmen():
    navbar()
    d = saring()

    median_all = rupiah(d["price_num"].median()) if not d.empty else "-"
    kec_count = d["kecamatan"].nunique() if not d.empty else 0

    st.markdown(f"""
    <div class="hero-box">
        <div class="hero-tag">✨ Eksplorasi Pasar Properti Yogyakarta</div>
        <h1 class="hero-title">Temukan Segmen Rumah Impianmu di Jogja</h1>
        <p class="hero-sub">Analisis pemetaan harga, luas bangunan, dan klasterisasi hunian berbasis data listing rumah123.com untuk membantu keputusan beli maupun investasi properti.</p>
        <div class="hero-stats">
            <div class="hero-stat-item"><b>{len(d):,}</b><span>Listing Sesuai Filter</span></div>
            <div class="hero-stat-item"><b>{median_all}</b><span>Median Harga Keseluruhan</span></div>
            <div class="hero-stat-item"><b>{kec_count}</b><span>Kecamatan / Kawasan</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if d.empty:
        st.warning("Tidak ada rumah yang cocok dengan filter saat ini. Silakan longgarkan filter di sidebar kiri.")
        return

    # 3 Kartu Segmen Modern
    for kolom, n in zip(st.columns(3), NAMA):
        x = d[d["segmen"] == n]
        harga = rupiah(x["price_num"].median()) if len(x) else "-"
        porsi = (len(x) / len(d) * 100) if len(d) else 0
        kolom.markdown(f"""
        <div class="segmen-card" style="border-top: 4px solid {WARNA[n]};">
            <span class="segmen-pill" style="background:{WARNA[n]};">{n} • {porsi:.0f}%</span>
            <div class="segmen-price">{harga}</div>
            <div class="segmen-meta"><b>{len(x):,} unit</b> • Median harga segmen</div>
            <div style="font-size:0.78rem;color:#64748B;margin-top:8px;">{DESKRIPSI_SEGMEN[n]}</div>
        </div>
        """, unsafe_allow_html=True)

    peta_jogja(d)

    st.markdown("### 📊 Analisis Perbandingan Harga & Wilayah")
    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.scatter(d, x="surface_area_num", y="price_num", color="segmen",
                         color_discrete_map=WARNA, category_orders={"segmen": NAMA},
                         hover_data=["kecamatan"], labels=KOLOM, log_x=True, log_y=True,
                         title="Korelasi Luas Tanah & Harga (Skala Log)")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with kanan:
        top = d["kecamatan"].value_counts().head(10).index
        hitung = d[d["kecamatan"].isin(top)].groupby(["kecamatan", "segmen"]).size().reset_index(name="Jumlah")
        fig = px.bar(hitung, x="Jumlah", y="kecamatan", color="segmen", color_discrete_map=WARNA,
                     category_orders={"segmen": NAMA, "kecamatan": list(top)}, labels=KOLOM,
                     title="Top 10 Kecamatan dengan Listing Terbanyak")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)


def cari_rumah():
    navbar()
    d = saring()

    st.markdown("""
    <div class="hero-box" style="padding: 26px 32px;">
        <div class="hero-tag">🔎 Pencarian Properti</div>
        <h1 class="hero-title" style="font-size:1.85rem;">Cari Rumah Sesuai Budget & Spesifikasi</h1>
        <p class="hero-sub">Gunakan pencarian kata kunci kecamatan atau filter kamar tidur untuk menemukan properti terbaik.</p>
    </div>
    """, unsafe_allow_html=True)

    # Search Bar ala Portal Properti
    c1, c2, c3, c4 = st.columns([3, 1.5, 1.5, 1.5])
    with c1:
        kata_kunci = st.text_input("Cari lokasi / kecamatan", placeholder="Contoh: Ngaglik, Depok, Seturan, Sleman...")
    with c2:
        min_kt = st.number_input("Min. Kamar Tidur", 1, int(df["bed"].max()), 1)
    with c3:
        min_km = st.number_input("Min. Kamar Mandi", 1, int(df["bath"].max()), 1)
    with c4:
        urutkan = st.selectbox("Urutkan", ["Termurah", "Termahal", "Tanah Terluas"])

    if kata_kunci.strip():
        d = d[d["kecamatan"].str.contains(kata_kunci, case=False, na=False) |
              d["kabupaten"].str.contains(kata_kunci, case=False, na=False)]

    d = d[(d["bed"] >= min_kt) & (d["bath"] >= min_km)]

    if urutkan == "Termurah":
        d = d.sort_values("price_num", ascending=True)
    elif urutkan == "Termahal":
        d = d.sort_values("price_num", ascending=False)
    else:
        d = d.sort_values("surface_area_num", ascending=False)

    st.markdown(f"**Ditemukan {len(d):,} properti** yang sesuai kriteria kamu:")

    tab_kartu, tab_tabel = st.tabs(["🗂️ Tampilan Kartu Properti", "📋 Tampilan Tabel Lengkap"])

    with tab_kartu:
        if d.empty:
            st.info("Tidak ada properti yang cocok dengan pencarianmu.")
        else:
            tampil = d.head(18)
            cols = st.columns(3)
            for idx, (_, row) in enumerate(tampil.iterrows()):
                warna_badge = WARNA.get(row["segmen"], "#2563EB")
                with cols[idx % 3]:
                    st.markdown(f"""
                    <div class="prop-card">
                        <span class="segmen-pill" style="background:{warna_badge};margin-bottom:8px;">{row['segmen']}</span>
                        <div class="prop-price">{rupiah(row['price_num'])}</div>
                        <div class="prop-loc">📍 {row['kecamatan']}, {row['kabupaten']}</div>
                        <div class="prop-specs">
                            <span class="spec-chip">🛏️ {int(row['bed'])} KT</span>
                            <span class="spec-chip">🚿 {int(row['bath'])} KM</span>
                            <span class="spec-chip">🚗 {int(row['carport'])} Carport</span>
                            <span class="spec-chip">📐 LT {int(row['surface_area_num'])} m²</span>
                            <span class="spec-chip">🏠 LB {int(row['building_area_num'])} m²</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            if len(d) > 18:
                st.caption(f"Menampilkan 18 properti teratas dari {len(d):,} hasil. Gunakan tab 'Tampilan Tabel Lengkap' untuk melihat semua data.")

    with tab_tabel:
        d_tabel = d[list(KOLOM)]
        st.dataframe(d_tabel.rename(columns=KOLOM), use_container_width=True, hide_index=True)

    st.download_button("⬇️ Unduh Hasil Pencarian (CSV)", d[list(KOLOM)].to_csv(index=False), "hasil_cari_rumah.csv", "text/csv")


def cek_segmen():
    navbar()
    st.markdown("""
    <div class="hero-box" style="padding: 26px 32px;">
        <div class="hero-tag">🧮 Kalkulator & Prediksi AI</div>
        <h1 class="hero-title" style="font-size:1.85rem;">Cek Segmen & Kewajaran Harga Rumah</h1>
        <p class="hero-sub">Masukkan spesifikasi rumah untuk mengetahui masuk ke segmen Ekonomis, Menengah, atau Premium.</p>
    </div>
    """, unsafe_allow_html=True)

    batas = lambda v, c: float(np.clip(v, df[c].min(), df[c].max()))
    with st.container(border=True):
        a, b = st.columns(2)
        harga = a.number_input("Harga Properti (Juta Rp)", 230.0, 10000.0, 1000.0, 50.0) * 1e6
        tanah = a.number_input("Luas Tanah (m²)", 60.0, 999.0, 120.0)
        bangunan = a.number_input("Luas Bangunan (m²)", 30.0, 626.0, 100.0)
        bed = b.number_input("Jumlah Kamar Tidur", 1, 8, 3)
        bath = b.number_input("Jumlah Kamar Mandi", 1, 7, 2)
        carport = b.number_input("Kapasitas Carport", 0, 4, 1)

    baru = pd.DataFrame([{
        "price_num_log": np.log(harga),
        "surface_area_num_log": np.log(tanah),
        "price_per_m2_log": np.log(batas(harga / bangunan, "price_per_m2")),
        "building_land_ratio": batas(bangunan / tanah, "building_land_ratio"),
        "bed": bed, "bath": bath, "carport": carport}])
    hasil = nama[model.predict(scaler.transform(baru[FITUR]))[0]]

    st.markdown(f"""
    <div class="segmen-card" style="border-left: 6px solid {WARNA[hasil]}; margin-top: 16px;">
        <span class="segmen-pill" style="background:{WARNA[hasil]};">Hasil Prediksi Model</span>
        <div class="segmen-price">Rumah ini masuk segmen {hasil}</div>
        <div class="segmen-meta">{DESKRIPSI_SEGMEN[hasil]}</div>
    </div>
    """, unsafe_allow_html=True)

    med = df[df["segmen"] == hasil][["price_num", "surface_area_num", "building_area_num"]].median()
    for kolom, label, nilai, m, fmt in zip(
            st.columns(3), ["Harga Input", "Luas Tanah", "Luas Bangunan"], [harga, tanah, bangunan], med,
            [rupiah, lambda v: f"{v:.0f} m²", lambda v: f"{v:.0f} m²"]):
        kolom.metric(label, fmt(nilai), f"{(nilai / m - 1) * 100:+.0f}% dibanding median {hasil}",
                     delta_color="off")
    st.caption("Catatan: Batas antar klaster bersifat kontinu, sehingga properti di area perbatasan bisa memiliki karakteristik mirip dua segmen.")


def tentang_model():
    navbar()
    st.markdown("""
    <div class="hero-box" style="padding: 26px 32px;">
        <div class="hero-tag">🧠 Dokumentasi Metodologi</div>
        <h1 class="hero-title" style="font-size:1.85rem;">Tentang Model Clustering K-Means</h1>
        <p class="hero-sub">K-Means dengan k = 3 menggunakan 7 fitur numerik properti yang telah distandardisasi dengan StandardScaler.</p>
    </div>
    """, unsafe_allow_html=True)

    uji_k, banding = evaluasi(X)
    a, b = st.columns(2)
    with a:
        fig1 = px.line(uji_k, x="k", y="Inertia", markers=True, title="Metode Elbow (Inertia)")
        fig1.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig1, use_container_width=True)
    with b:
        fig2 = px.line(uji_k, x="k", y="Silhouette", markers=True, title="Analisis Silhouette Score")
        fig2.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Perbandingan K-Means vs Hierarchical Clustering (k = 3)")
    st.dataframe(banding.round(4), use_container_width=True, hide_index=True)

    st.subheader("Karakteristik Median Tiap Segmen")
    kol = ["price_num", "price_per_m2", "surface_area_num", "building_area_num", "bed", "bath", "carport"]
    st.dataframe(df.groupby("segmen")[kol].median().reindex(NAMA)
                 .rename(columns={**KOLOM, "price_per_m2": "Harga per m² bangunan (Rp)"}),
                 use_container_width=True)


st.navigation([
    st.Page(peta_segmen, title="Peta segmen", icon="🗺️", default=True),
    st.Page(cari_rumah, title="Cari rumah", icon="🔍"),
    st.Page(cek_segmen, title="Cek segmen rumah", icon="🧮"),
    st.Page(tentang_model, title="Tentang model", icon="📊"),
]).run()

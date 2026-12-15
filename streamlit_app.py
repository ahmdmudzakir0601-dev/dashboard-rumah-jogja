import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Segmen Rumah DIY", page_icon="🏠", layout="wide")

FITUR = ["price_num_log", "surface_area_num_log", "price_per_m2_log",
         "building_land_ratio", "bed", "bath", "carport"]
NAMA = ["Ekonomis", "Menengah", "Premium"]
WARNA = {"Ekonomis": "#2A9D8F", "Menengah": "#E9A23B", "Premium": "#7B3F61"}
KOLOM = {"kecamatan": "Kecamatan", "kabupaten": "Kabupaten", "segmen": "Segmen",
         "price_num": "Harga (Rp)", "surface_area_num": "Luas tanah (m²)",
         "building_area_num": "Luas bangunan (m²)", "bed": "Kamar tidur",
         "bath": "Kamar mandi", "carport": "Carport"}


def rupiah(x):
    if x >= 1e9:
        return f"Rp{x / 1e9:.2f} M".replace(".", ",")
    return f"Rp{x / 1e6:.0f} jt"


@st.cache_resource
def muat():
    df = pd.read_csv("rumah123_yogya_clean_new.csv")
    # Koreksi salah catat wilayah dari situs sumber
    salah = df["kecamatan"].isin(["Maguwoharjo", "Sleman"])
    df.loc[salah, "kabupaten"] = "Sleman"

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FITUR])
    model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    # Nomor cluster diberi nama berdasarkan urutan median harga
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


def saring():
    st.sidebar.header("Filter")
    kab = st.sidebar.multiselect("Kabupaten", sorted(df["kabupaten"].unique()))
    d = df[df["kabupaten"].isin(kab)] if kab else df
    kec = st.sidebar.multiselect("Kecamatan", sorted(d["kecamatan"].unique()))
    d = d[d["kecamatan"].isin(kec)] if kec else d
    seg = st.sidebar.multiselect("Segmen", NAMA)
    d = d[d["segmen"].isin(seg)] if seg else d
    lo, hi = float(df["price_num"].min() / 1e6), float(df["price_num"].max() / 1e6)
    a, b = st.sidebar.slider("Harga (juta Rp)", lo, hi, (lo, hi))
    return d[d["price_num"].between(a * 1e6 - 1, b * 1e6 + 1)]


def peta_segmen():
    d = saring()
    st.title("Segmen rumah di DIY")
    st.caption(f"{len(d):,} listing sesuai filter. Sumber: rumah123.com")
    if d.empty:
        st.info("Tidak ada rumah yang cocok. Longgarkan filter di samping.")
        return
    for kolom, s in zip(st.columns(3), NAMA):
        x = d[d["segmen"] == s]
        with kolom.container(border=True):
            st.metric(f"{s} (median harga)", rupiah(x["price_num"].median()) if len(x) else "-")
            st.caption(f"{len(x):,} rumah")

    kiri, kanan = st.columns(2)
    fig = px.scatter(d, x="surface_area_num", y="price_num", color="segmen",
                     color_discrete_map=WARNA, category_orders={"segmen": NAMA},
                     hover_data=["kecamatan"], labels=KOLOM, log_x=True, log_y=True,
                     title="Luas tanah dan harga (skala log)")
    kiri.plotly_chart(fig)

    top = d["kecamatan"].value_counts().head(10).index
    hitung = d[d["kecamatan"].isin(top)].groupby(["kecamatan", "segmen"]).size().reset_index(name="Jumlah")
    fig = px.bar(hitung, x="Jumlah", y="kecamatan", color="segmen", color_discrete_map=WARNA,
                 category_orders={"segmen": NAMA, "kecamatan": list(top)}, labels=KOLOM,
                 title="Komposisi segmen di kecamatan teratas")
    kanan.plotly_chart(fig)


def cari_rumah():
    d = saring()
    st.title("Cari rumah")
    min_kt = st.number_input("Minimal kamar tidur", 1, int(df["bed"].max()), 1)
    d = d[d["bed"] >= min_kt].sort_values("price_num")[list(KOLOM)]
    st.caption(f"{len(d):,} rumah ditemukan, diurutkan dari yang termurah")
    st.dataframe(d.rename(columns=KOLOM), hide_index=True)
    st.download_button("Unduh hasil (CSV)", d.to_csv(index=False), "hasil_cari.csv", "text/csv")


def cek_segmen():
    st.title("Cek segmen rumah")
    batas = lambda v, c: float(np.clip(v, df[c].min(), df[c].max()))
    a, b = st.columns(2)
    harga = a.number_input("Harga (juta Rp)", 230.0, 10000.0, 1000.0, 50.0) * 1e6
    tanah = a.number_input("Luas tanah (m²)", 60.0, 999.0, 120.0)
    bangunan = a.number_input("Luas bangunan (m²)", 30.0, 626.0, 100.0)
    bed = b.number_input("Kamar tidur", 1, 8, 3)
    bath = b.number_input("Kamar mandi", 1, 7, 2)
    carport = b.number_input("Carport", 0, 4, 1)

    # Sama seperti data latih: harga per m² dihitung dari luas BANGUNAN
    baru = pd.DataFrame([{
        "price_num_log": np.log(harga),
        "surface_area_num_log": np.log(tanah),
        "price_per_m2_log": np.log(batas(harga / bangunan, "price_per_m2")),
        "building_land_ratio": batas(bangunan / tanah, "building_land_ratio"),
        "bed": bed, "bath": bath, "carport": carport}])
    hasil = nama[model.predict(scaler.transform(baru[FITUR]))[0]]

    st.subheader(f"Rumah ini masuk segmen {hasil}")
    med = df[df["segmen"] == hasil][["price_num", "surface_area_num", "building_area_num"]].median()
    for kolom, label, nilai, m, fmt in zip(
            st.columns(3), ["Harga", "Luas tanah", "Luas bangunan"], [harga, tanah, bangunan], med,
            [rupiah, lambda v: f"{v:.0f} m²", lambda v: f"{v:.0f} m²"]):
        kolom.metric(label, fmt(nilai), f"{(nilai / m - 1) * 100:+.0f}% dari median segmen",
                     delta_color="off")
    st.caption("Batas antar segmen tidak tegas, jadi rumah di perbatasan bisa mirip dua segmen.")


def tentang_model():
    st.title("Tentang model")
    st.write("K-Means dengan k = 3 pada 7 fitur yang sudah distandardisasi.")
    uji_k, banding = evaluasi(X)
    a, b = st.columns(2)
    a.plotly_chart(px.line(uji_k, x="k", y="Inertia", markers=True, title="Elbow"))
    b.plotly_chart(px.line(uji_k, x="k", y="Silhouette", markers=True, title="Silhouette score"))
    st.subheader("K-Means vs Hierarchical (k = 3)")
    st.dataframe(banding.round(4), hide_index=True)
    st.subheader("Median tiap segmen")
    kol = ["price_num", "price_per_m2", "surface_area_num", "building_area_num", "bed", "bath", "carport"]
    st.dataframe(df.groupby("segmen")[kol].median().reindex(NAMA)
                 .rename(columns={**KOLOM, "price_per_m2": "Harga per m² bangunan (Rp)"}))


st.navigation([
    st.Page(peta_segmen, title="Peta segmen", default=True),
    st.Page(cari_rumah, title="Cari rumah"),
    st.Page(cek_segmen, title="Cek segmen rumah"),
    st.Page(tentang_model, title="Tentang model"),
]).run()

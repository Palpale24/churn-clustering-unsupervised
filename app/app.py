"""
Dashboard Segmentasi Pelanggan — pelengkap project Machine Learning Unsupervised.

Cara menjalankan (dari folder root project):

    streamlit run app/app.py

Dashboard ini hanya membaca artefak hasil notebook:
    data/clean/churn_features.joblib  -> matriks ter-scaling + scaler
    data/clean/churn_segmented.csv    -> data + label & nama segmen
    models/churn_segments.joblib      -> model K-Means, nama, metrik, rekomendasi

Tidak ada training ulang di sini. Kalau segmen berubah, jalankan ulang notebook 05-06.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Segmentasi Pelanggan — Churn Telco", page_icon="🧩", layout="wide")

BASE = Path(__file__).resolve().parent.parent
FEAT = BASE / "data" / "clean" / "churn_features.joblib"
SEGMEN = BASE / "data" / "clean" / "churn_segmented.csv"
MODEL = BASE / "models" / "churn_segments.joblib"


@st.cache_resource
def muat_artefak():
    if not MODEL.exists():
        st.error(
            "Model belum ada. Jalankan notebook 01 → 06 dulu "
            "(notebook 05 membuat model, notebook 06 menambahkan nama segmen)."
        )
        st.stop()
    bundle = joblib.load(MODEL)
    if "segment_info" not in bundle:
        st.error(
            "Nama segmen belum ada di model. Jalankan notebook 06 terlebih dahulu."
        )
        st.stop()
    return bundle, joblib.load(FEAT)


@st.cache_data
def muat_data():
    return pd.read_csv(SEGMEN)


bundle, feat = muat_artefak()
df = muat_data()

model = bundle["model"]
scaler = bundle["scaler"]
info = bundle["segment_info"]
nama = bundle["segment_names"]
metrik = bundle["metrics"]
FITUR = bundle["features"]

df["segmen_nama"] = df["segmen"].map(nama)
warna = {
    "Premium Setia": "#4c72b0",
    "Baru Rentan": "#dd8452",
    "Hemat Setia": "#55a868",
    "Boros Bulanan": "#c44e52",
}
churn_global = df["Churn"].mean()

profil = df.groupby("segmen_nama").agg(
    jumlah=("Churn", "size"),
    churn_n=("Churn", "sum"),
    churn_rate=("Churn", "mean"),
).reindex([nama[i] for i in range(4)])
profil["porsi_pelanggan"] = profil["jumlah"] / len(df)
profil["porsi_churn"] = profil["churn_n"] / df["Churn"].sum()


def prediksi(tenure: int, monthly: float, layanan: int, kontrak: str) -> tuple[str, pd.DataFrame]:
    """Petakan input ke ruang cluster yang sama, lalu cari segmen terdekat."""
    kontrak_ord = {"Month-to-month": 0, "One year": 1, "Two year": 2}[kontrak]
    baris = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
        "num_services": layanan,
        "Contract_ord": kontrak_ord,
    }])[FITUR]
    ter_scaling = scaler.transform(baris)
    label = int(model.predict(ter_scaling)[0])
    return nama[label], baris


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧩 Segmentasi Pelanggan — Churn Telco")
st.caption(
    f"K-Means · k={metrik['k']} · Silhouette {metrik['silhouette']:.3f} · "
    f"{len(df):,} pelanggan · churn rate {churn_global:.1%}"
)

tab1, tab2, tab3 = st.tabs(["🔎 Cari Segmen", "📊 Profil Segmen", "📁 Data"])

# ---------------------------------------------------------------------------
# Tab 1 — Cari segmen
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Profil pelanggan")
    st.caption(
        "Masukkan ciri pelanggan. Model mencari segmen dengan profil paling mirip — "
        "bukan memprediksi churn per orang."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tenure = st.slider("Masa berlangganan (bulan)", 0, 72, 3)
    with c2:
        monthly = st.number_input("Tagihan bulanan ($)", 10.0, 130.0, 45.0, 1.0)
    with c3:
        layanan = st.slider("Jumlah layanan aktif", 0, 8, 1)
    with c4:
        kontrak = st.selectbox("Tipe kontrak", ["Month-to-month", "One year", "Two year"])

    st.caption(
        f"Total pembayaran diperkirakan **${tenure * monthly:,.0f}** "
        "(tenure × tagihan bulanan), dipakai model sebagai gambaran nilai pelanggan."
    )

    if st.button("Cari segmen", type="primary"):
        segmen, baris = prediksi(tenure, monthly, layanan, kontrak)
        row = profil.loc[segmen]
        data_seg = info[[k for k, v in nama.items() if v == segmen][0]]

        st.divider()
        a, b, c = st.columns([1.4, 1, 1])
        a.metric("Segmen", segmen)
        b.metric("Churn rate segmen", f"{row['churn_rate']:.1%}")
        c.metric("Ukuran segmen", f"{int(row['jumlah']):,} pelanggan")

        st.progress(min(row["churn_rate"] / 0.5, 1.0))
        st.markdown(f"**Ciri khas:** {data_seg['deskripsi']}")

        if row["churn_rate"] > churn_global:
            st.warning(
                f"Segmen ini **di atas rata-rata** ({row['churn_rate']:.1%} vs "
                f"{churn_global:.1%}). Masuk prioritas retensi."
            )
        else:
            st.success(
                f"Segmen ini **di bawah rata-rata** ({row['churn_rate']:.1%} vs "
                f"{churn_global:.1%}). Tidak perlu intervensi agresif."
            )

        st.markdown("**Rekomendasi**")
        for saran in data_seg["rekomendasi"]:
            st.write(f"- {saran}")

        st.caption(
            "Catatan: segmentasi bersifat deskriptif. Churn rate adalah rata-rata "
            "kelompok, bukan ramalan untuk individu ini."
        )

# ---------------------------------------------------------------------------
# Tab 2 — Profil segmen
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Empat segmen pelanggan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah segmen", metrik["k"])
    m2.metric("Silhouette", f"{metrik['silhouette']:.3f}", help="Makin dekat 1 makin terpisah")
    m3.metric("Davies–Bouldin", f"{metrik['davies_bouldin']:.3f}", help="Makin kecil makin baik")
    m4.metric("Segmen berisiko", "2 dari 4", help="Baru Rentan + Boros Bulanan")

    kiri, kanan = st.columns(2)

    with kiri:
        st.markdown("**Churn rate per segmen**")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        urut = profil.sort_values("churn_rate", ascending=False)
        bars = ax.bar(urut.index, urut["churn_rate"] * 100,
                      color=[warna[n] for n in urut.index])
        ax.axhline(churn_global * 100, color="gray", linestyle="--", linewidth=1.2,
                   label=f"rata-rata {churn_global*100:.1f}%")
        for b, v in zip(bars, urut["churn_rate"] * 100):
            ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("churn rate (%)")
        ax.set_ylim(0, 50)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(fontsize=8)
        st.pyplot(fig)

    with kanan:
        st.markdown("**Porsi pelanggan vs porsi churn**")
        fig2, ax2 = plt.subplots(figsize=(5, 3.4))
        x = np.arange(len(profil))
        ax2.bar(x - 0.2, profil["porsi_pelanggan"] * 100, 0.4,
                label="porsi pelanggan", color="#4c72b0")
        ax2.bar(x + 0.2, profil["porsi_churn"] * 100, 0.4,
                label="porsi churn", color="#dd8452")
        ax2.set_xticks(x)
        ax2.set_xticklabels(profil.index, rotation=15)
        ax2.set_ylabel("persen (%)")
        ax2.legend(fontsize=8)
        st.pyplot(fig2)

    st.divider()
    st.markdown("**Peta segmen dalam ruang 2D (PCA)**")
    koordinat = bundle["pca"].transform(feat["X_scaled"])
    fig3, ax3 = plt.subplots(figsize=(7.5, 4.6))
    for s in range(4):
        mask = bundle["labels"] == s
        ax3.scatter(koordinat[mask, 0], koordinat[mask, 1], s=9, alpha=0.45,
                    color=warna[nama[s]], label=f"{nama[s]} (n={mask.sum():,})")
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.legend(fontsize=8, markerscale=2)
    st.pyplot(fig3)
    st.caption(
        f"PCA hanya untuk visualisasi; cluster dihitung di 5 dimensi. "
        f"Dua komponen menjelaskan {metrik['pca_variance']:.1%} variasi."
    )

    st.divider()
    st.markdown("**Tabel profil**")
    tabel = profil.copy()
    for c in ["churn_rate", "porsi_pelanggan", "porsi_churn"]:
        tabel[c] = (tabel[c] * 100).round(1)
    tabel = tabel.rename(columns={
        "jumlah": "pelanggan", "churn_n": "churn",
        "churn_rate": "churn (%)", "porsi_pelanggan": "porsi pelanggan (%)",
        "porsi_churn": "porsi churn (%)",
    })
    st.dataframe(tabel, width="stretch")

    st.info(
        "**Temuan utama:** Baru Rentan + Boros Bulanan = 59,4% pelanggan, "
        "tapi menyumbang 88,1% dari seluruh churn."
    )

    with st.expander("Lihat rekomendasi tiap segmen"):
        for i in range(4):
            st.markdown(f"**{info[i]['nama']}** — {info[i]['deskripsi']}")
            for saran in info[i]["rekomendasi"]:
                st.write(f"- {saran}")

# ---------------------------------------------------------------------------
# Tab 3 — Data
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Data dengan label segmen")
    st.caption(
        f"{len(df):,} pelanggan · sumber: `data/clean/churn_segmented.csv` · "
        "label `Churn` hanya untuk validasi, tidak dipakai membentuk segmen."
    )

    pilih = st.multiselect(
        "Filter segmen",
        [nama[i] for i in range(4)],
        default=[nama[i] for i in range(4)],
    )
    tampil = df[df["segmen_nama"].isin(pilih)]

    kolom = ["segmen_nama", "tenure", "Contract", "InternetService",
             "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]
    st.dataframe(tampil[kolom].head(400), width="stretch", height=430)
    st.download_button(
        "Unduh CSV",
        tampil.to_csv(index=False).encode("utf-8"),
        file_name="churn_segmented.csv",
        mime="text/csv",
    )
    st.caption(
        f"Menampilkan maksimal 400 baris. Total baris terfilter: {len(tampil):,}."
    )

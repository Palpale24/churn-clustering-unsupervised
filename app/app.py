"""
Dashboard Segmentasi Pelanggan — pelengkap project Machine Learning Unsupervised.

Cara menjalankan (dari folder root project):

    streamlit run app/app.py

Dashboard ini hanya membaca artefak hasil notebook:
    data/clean/churn_features.joblib  -> matriks ter-scaling + scaler
    data/clean/churn_segmented.csv    -> data + label & nama segmen
    models/churn_segments.joblib      -> model K-Means, nama, metrik, rekomendasi

Tidak ada training ulang di sini. Kalau segmen berubah, jalankan ulang notebook 05-06.

Semua grafik memakai Plotly: hover untuk detail, klik legenda untuk menyembunyikan
segmen, dan drag untuk zoom. Susunan tab mengikuti alur berpikir audiens non-teknis:
Ringkasan (jawabannya) -> Profil (kenapa begitu) -> Cari Segmen (alat) ->
Metode (boleh dipercaya?) -> Data.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# Streamlit sudah menambahkan folder script ke sys.path; dibuat eksplisit supaya
# `import charts` tetap jalan di server, di AppTest, maupun saat diimpor manual.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import charts

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Segmentasi Pelanggan — Churn Telco",
                   page_icon="🧩", layout="wide")

BASE = Path(__file__).resolve().parent.parent
FEAT = BASE / "data" / "clean" / "churn_features.joblib"
SEGMEN = BASE / "data" / "clean" / "churn_segmented.csv"
MODEL = BASE / "models" / "churn_segments.joblib"

# Warna mengikuti peringkat risiko (aman untuk buta warna, Okabe-Ito).
PALET = ["#D55E00", "#E69F00", "#0072B2", "#009E73"]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"filename": "segmentasi-churn", "scale": 2},
}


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


@st.cache_data
def koordinat_pca():
    return bundle["pca"].transform(feat["X_scaled"])


@st.cache_data
def pusat_pca():
    pusat = bundle["model"].cluster_centers_
    return bundle["pca"].transform(pd.DataFrame(pusat, columns=FITUR))


@st.cache_data
def ambang_jarak():
    """Jarak tipikal pelanggan asli ke pusat segmennya sendiri (persentil 95)."""
    X = np.asarray(feat["X_scaled"])
    pusat = bundle["model"].cluster_centers_
    jarak = np.linalg.norm(X[:, None, :] - pusat[None, :, :], axis=2).min(axis=1)
    return float(np.percentile(jarak, 95))


@st.cache_resource
def uji_stabilitas():
    """ARI pembagian segmen antar seed terhadap model utama."""
    X = np.asarray(feat["X_scaled"])
    k = bundle["metrics"]["k"]
    hasil = []
    for seed in (1, 7, 123, 2024):
        label = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
        hasil.append((seed, float(adjusted_rand_score(bundle["labels"], label))))
    return hasil


bundle, feat = muat_artefak()
df = muat_data()

model = bundle["model"]
scaler = bundle["scaler"]
info = bundle["segment_info"]
nama = bundle["segment_names"]
metrik = bundle["metrics"]
FITUR = bundle["features"]
labels = np.asarray(bundle["labels"])
Xr = feat["X_raw"]
sid = {v: k for k, v in nama.items()}

df["segmen_nama"] = df["segmen"].map(nama)
churn_global = df["Churn"].mean()
variansi = bundle["pca"].explained_variance_ratio_


def tampilkan(fig, alt: str = ""):
    """Render grafik Plotly dengan pengaturan modebar yang sama di semua tab."""
    st.plotly_chart(fig, width="stretch", theme="streamlit",
                    config=PLOTLY_CONFIG, alt=alt)


# ---------------------------------------------------------------------------
# Profil segmen (satu sumber angka untuk semua tab)
# ---------------------------------------------------------------------------
profil = bundle["validasi"].copy()
profil.index = [nama[i] for i in profil.index]
URUT = sorted(profil.index, key=lambda s: -profil.loc[s, "churn_rate"])
profil = profil.loc[URUT]
WARNA = {s: PALET[i % len(PALET)] for i, s in enumerate(URUT)}

churner = df[df["Churn"] == 1]
mrr = churner.groupby("segmen_nama")["MonthlyCharges"].sum().reindex(URUT)
porsi_mrr = mrr / mrr.sum()
bulanan_pct = (
    df.assign(bulanan=df["Contract"] == "Month-to-month")
    .groupby("segmen_nama")["bulanan"].mean()
    .mul(100)
    .reindex(URUT)
)
fitur_mean = Xr.groupby(df["segmen_nama"]).mean().reindex(URUT)

segmen_berisiko = profil[profil["lift"] > 1]

# ---------------------------------------------------------------------------
# Header: pesan bisnis dulu, baru teknisnya
# ---------------------------------------------------------------------------
st.title("🧩 Segmentasi Pelanggan — Churn Telco")
st.caption(
    f"**{len(URUT)} tipe pelanggan** dari {charts.angka(len(df))} pelanggan. "
    f"{len(segmen_berisiko)} segmen berisi "
    f"**{charts.persen(segmen_berisiko['porsi_pelanggan'].sum())} pelanggan** "
    f"tetapi menyumbang "
    f"**{charts.persen(segmen_berisiko['porsi_churn'].sum())} dari seluruh churn** "
    f"dan {charts.persen(porsi_mrr[segmen_berisiko.index].sum())} nilai tagihan "
    "yang hilang setiap bulan. Arahkan kursor ke grafik untuk detail; klik legenda "
    "untuk menyembunyikan segmen."
)

tab_ringkas, tab_profil, tab_cari, tab_metode, tab_data = st.tabs(
    ["📌 Ringkasan", "📊 Profil Segmen", "🔎 Cari Segmen", "🧪 Metode", "📁 Data"]
)

# ---------------------------------------------------------------------------
# Tab 1 — Ringkasan
# ---------------------------------------------------------------------------
with tab_ringkas:
    st.subheader("Empat tipe pelanggan")

    kartu = st.columns(len(URUT))
    for kolom, s in zip(kartu, URUT):
        kolom.metric(
            label=s,
            value=charts.persen(profil.loc[s, "churn_rate"]),
            delta=f"lift {charts.angka(profil.loc[s, 'lift'], 2)}×",
            delta_color="off",
            help=(
                f"{charts.angka(profil.loc[s, 'jumlah'])} pelanggan · "
                f"menyumbang {charts.persen(profil.loc[s, 'porsi_churn'])} dari "
                f"seluruh churn · {charts.persen(porsi_mrr[s])} nilai tagihan"
            ),
        )

    kiri, kanan = st.columns([1.15, 1], gap="large")
    with kiri:
        kepala, opsi = st.columns([1.6, 1])
        kepala.markdown("**Peta risiko — mana yang paling mendesak?**")
        ukuran = opsi.radio(
            "Ukuran lingkaran", ["Jumlah churner", "Nilai tagihan"],
            horizontal=True, label_visibility="collapsed",
            help="Pilih apakah besar lingkaran mewakili jumlah orang atau nilai uang",
        )
        tampilkan(
            charts.peta_risiko(profil, URUT, WARNA, churn_global, mrr,
                               ukuran="tagihan" if ukuran == "Nilai tagihan" else "churner"),
            alt="Peta risiko segmen: sumbu mendatar porsi pelanggan, sumbu tegak churn rate",
        )
        st.caption(
            "Sumbu mendatar = besar segmen, sumbu tegak = risiko per orang, "
            "ukuran lingkaran mengikuti pilihan di atas. Segmen di kanan atas = "
            "risiko tinggi **dan** jumlah besar. Arahkan kursor ke lingkaran "
            "untuk angka lengkap; klik nama segmen di grafik lain untuk "
            "membandingkan."
        )
    with kanan:
        st.markdown("**Churn rate per segmen**")
        tampilkan(
            charts.churn_rate(profil, URUT, WARNA, churn_global),
            alt="Diagram batang churn rate tiap segmen beserta selang kepercayaan 95%",
        )
        st.caption(
            "Angka di ujung kanan batang = churn rate; angka dalam tanda kurung di "
            "sumbu tegak = jumlah pelanggan di segmen itu. Garis tegak tipis = "
            "selang kepercayaan 95% — kalau selang dua segmen berdekatan, jangan "
            "dianggap berbeda nyata."
        )

    st.divider()
    st.markdown("**Churn dalam jumlah orang vs dalam jumlah uang**")
    tampilkan(
        charts.porsi_nilai(profil, mrr, URUT),
        alt="Perbandingan porsi jumlah churner dan porsi nilai tagihan per segmen",
    )
    st.caption(
        f"Tagihan bulanan pelanggan yang sudah churn, dihitung pada harga terakhir "
        f"mereka — totalnya **${charts.angka(mrr.sum())} per bulan**. Segmen yang "
        "batang birunya lebih panjang dari batang abu-abu berarti pelanggannya lebih "
        "mahal daripada rata-rata."
    )

    st.divider()
    st.markdown("**Tabel profil**")
    tabel = pd.DataFrame({
        "Segmen": URUT,
        "Pelanggan": [charts.angka(profil.loc[s, "jumlah"]) for s in URUT],
        "Churn (orang)": [charts.angka(profil.loc[s, "churn"]) for s in URUT],
        "Churn rate": [charts.persen(profil.loc[s, "churn_rate"]) for s in URUT],
        "Porsi pelanggan": [charts.persen(profil.loc[s, "porsi_pelanggan"]) for s in URUT],
        "Porsi churn": [charts.persen(profil.loc[s, "porsi_churn"]) for s in URUT],
        "Lift": [f"{charts.angka(profil.loc[s, 'lift'], 2)}×" for s in URUT],
        "Tagihan churn / bulan": [f"${charts.angka(mrr[s])}" for s in URUT],
    })
    st.dataframe(tabel, width="stretch", hide_index=True)
    st.caption(
        "**Lift** = churn rate segmen ÷ churn rate rata-rata. Lift 1,55× berarti "
        "pelanggan di segmen itu 1,55 kali lebih sering churn daripada pelanggan biasa."
    )

    with st.expander("Cara membaca angka di halaman ini"):
        st.markdown(
            "- **Churn rate** — dari 100 pelanggan di segmen itu, berapa yang pergi.\n"
            "- **Porsi pelanggan** — besar segmen dibanding seluruh pelanggan.\n"
            "- **Porsi churn** — dari semua orang yang pergi, berapa persen berasal "
            "dari segmen itu.\n"
            "- **Lift** — perbandingan keduanya. Di atas 1,00× = menyumbang churn "
            "lebih besar daripada ukuran segmennya; di bawah 1,00× = relatif aman.\n"
            "- **Interval kepercayaan 95%** — rentang wajar angka churn rate kalau "
            "datanya diambil ulang; makin kecil segmen, makin lebar rentangnya."
        )

# ---------------------------------------------------------------------------
# Tab 2 — Profil segmen
# ---------------------------------------------------------------------------
with tab_profil:
    st.subheader("Kenapa segmen ini berbeda?")
    st.caption(
        "Angka di dalam sel adalah nilai rata-rata segmen; warnanya menunjukkan "
        "posisi dibanding rata-rata seluruh pelanggan. Merah = di atas rata-rata, "
        "biru = di bawah rata-rata. Arahkan kursor ke sel untuk nilai z-nya."
    )

    baris_heatmap = [
        {
            "label": "Tenure (bulan)",
            "nilai": fitur_mean["tenure"],
            "rata": Xr["tenure"].mean(),
            "sd": Xr["tenure"].std(),
            "fmt": lambda v: charts.angka(v),
        },
        {
            "label": "Tagihan per bulan ($)",
            "nilai": fitur_mean["MonthlyCharges"],
            "rata": Xr["MonthlyCharges"].mean(),
            "sd": Xr["MonthlyCharges"].std(),
            "fmt": lambda v: "$" + charts.angka(v),
        },
        {
            "label": "Total pembayaran ($)",
            "nilai": fitur_mean["TotalCharges"],
            "rata": Xr["TotalCharges"].mean(),
            "sd": Xr["TotalCharges"].std(),
            "fmt": lambda v: "$" + charts.angka(v),
        },
        {
            "label": "Jumlah layanan aktif",
            "nilai": fitur_mean["num_services"],
            "rata": Xr["num_services"].mean(),
            "sd": Xr["num_services"].std(),
            "fmt": lambda v: charts.angka(v, 1),
        },
        {
            "label": "Kontrak bulanan (% pelanggan)",
            "nilai": bulanan_pct,
            "rata": (df["Contract"] == "Month-to-month").mean() * 100,
            "sd": np.sqrt(
                (df["Contract"] == "Month-to-month").mean()
                * (1 - (df["Contract"] == "Month-to-month").mean())
            ) * 100,
            "fmt": lambda v: charts.angka(v, 1) + "%",
        },
    ]
    tampilkan(
        charts.heatmap_profil(baris_heatmap, URUT),
        alt="Heatmap lima fitur clustering per segmen, diwarnai berdasarkan simpangan dari rata-rata",
    )
    st.caption(
        "Lima angka inilah yang dipakai K-Means untuk mengelompokkan — bukan churn. "
        "Perhatikan bahwa arah 'baik-buruk' tiap baris berbeda: tenure merah berarti "
        "pelanggan lebih lama (baik), sedangkan kontrak bulanan merah berarti lebih "
        "banyak yang tidak terikat (berisiko)."
    )

    st.divider()
    kiri, kanan = st.columns([2, 1], gap="large")
    kiri.markdown("**Sebaran fitur — bukan hanya rata-rata**")
    pilihan_fitur = kanan.selectbox(
        "Fitur",
        ["tenure", "MonthlyCharges", "TotalCharges", "num_services"],
        index=0,
        format_func=lambda k: charts.LABEL_FITUR[k],
        help="Ganti fitur untuk melihat sebaran tiap segmen",
    )
    tampilkan(
        charts.distribusi(Xr, labels, sid, URUT, WARNA, kolom=pilihan_fitur),
        alt="Boxplot sebaran fitur per segmen",
    )
    st.caption(
        "Kotak = 50% pelanggan di tengah, garis di dalamnya = median. Rata-rata bisa "
        "menipu: segmen yang 'baru' terlihat dari seluruh kotaknya yang menempel di "
        "kiri, bukan dari satu angka. Klik nama segmen di legenda untuk menyembunyikan "
        "yang lain."
    )

    st.divider()
    st.markdown("**Komposisi layanan — dasar untuk memilih tawaran**")
    for kolom in ["Contract", "InternetService", "PaymentMethod"]:
        st.markdown(f"*{charts.LABEL_KOLOM[kolom]}*")
        tampilkan(
            charts.komposisi(df, URUT, kolom),
            alt=f"Komposisi {charts.LABEL_KOLOM[kolom].lower()} per segmen",
        )
    st.caption(
        "Kategori tidak dipakai menghitung jarak antar pelanggan; grafik ini untuk "
        "menafsirkan segmen dan memilih tindakan (mis. dorong kontrak tahunan di "
        "segmen yang mayoritas bulanan)."
    )

# ---------------------------------------------------------------------------
# Tab 3 — Cari segmen (langsung bereaksi, tanpa tombol)
# ---------------------------------------------------------------------------
def prediksi(tenure: int, monthly: float, layanan: int, kontrak: str):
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
    jarak = np.linalg.norm(model.cluster_centers_ - ter_scaling[0], axis=1)
    label = int(model.predict(pd.DataFrame(ter_scaling, columns=FITUR))[0])
    return nama[label], ter_scaling[0], jarak


with tab_cari:
    st.subheader("Profil pelanggan")
    st.caption(
        "Geser nilai di bawah — hasilnya berubah langsung. Model mencari segmen "
        "dengan profil paling mirip, bukan memprediksi churn per orang."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tenure = st.slider("Masa berlangganan (bulan)", 0, 72, 29)
    with c2:
        monthly = st.number_input("Tagihan bulanan ($)", 10.0, 130.0, 70.0, 1.0)
    with c3:
        layanan = st.slider("Jumlah layanan aktif", 0, 8, 3)
    with c4:
        kontrak = st.selectbox("Tipe kontrak", ["Month-to-month", "One year", "Two year"])

    st.caption(
        f"Total pembayaran diperkirakan **${charts.angka(tenure * monthly)}** "
        "(tenure × tagihan bulanan) dan ikut dihitung model sebagai gambaran nilai "
        "pelanggan. Karena itu menaikkan tagihan memengaruhi dua fitur sekaligus."
    )

    segmen, titik, jarak = prediksi(tenure, monthly, layanan, kontrak)
    row = profil.loc[segmen]
    terdekat = float(np.min(jarak))
    ambang = ambang_jarak()

    st.divider()
    a, b, c, d = st.columns([1.2, 1, 1, 1])
    a.metric("Segmen terdekat", segmen)
    b.metric("Churn rate segmen", charts.persen(row["churn_rate"]))
    c.metric("Ukuran segmen", f"{charts.angka(row['jumlah'])} pelanggan")
    d.metric("Lift", f"{charts.angka(row['lift'], 2)}×",
             help="Berapa kali lebih sering churn dibanding rata-rata")

    if row["lift"] > 1:
        st.warning(
            f"Di atas rata-rata: {charts.persen(row['churn_rate'])} vs "
            f"{charts.persen(churn_global)}. Masuk prioritas retensi."
        )
    else:
        st.success(
            f"Di bawah rata-rata: {charts.persen(row['churn_rate'])} vs "
            f"{charts.persen(churn_global)}. Tidak perlu intervensi agresif."
        )

    if terdekat > ambang:
        st.error(
            f"Profil ini **tidak mirip segmen mana pun** (jarak {charts.angka(terdekat, 2)}, "
            f"batas wajar {charts.angka(ambang, 2)}). Anggap hasil ini tebakan "
            "terdekat, bukan pengelompokan yang yakin."
        )
    else:
        st.caption(
            f"Jarak ke pusat segmen {charts.angka(terdekat, 2)} — masih dalam "
            f"batas wajar {charts.angka(ambang, 2)} (95% pelanggan asli lebih dekat)."
        )

    st.markdown(f"**Ciri khas:** {info[sid[segmen]]['deskripsi']}")

    kiri, kanan = st.columns([1.1, 1], gap="large")
    with kiri:
        st.markdown("**Posisi di antara empat segmen (PCA)**")
        titik_2d = bundle["pca"].transform(
            pd.DataFrame([titik], columns=FITUR))[0]
        tampilkan(
            charts.pca_dengan_pusat(koordinat_pca(), pusat_pca(), labels, sid,
                                    URUT, WARNA, variansi, titik=titik_2d),
            alt="Sebaran pelanggan dalam dua komponen utama, tanda X pusat segmen, bintang input pengguna",
        )
        st.caption(
            "Bintang hitam = pelanggan yang Anda masukkan, tanda X = pusat tiap "
            "segmen. PCA hanya untuk menggambar; pengelompokan dihitung di 5 "
            "dimensi, bukan 2. Titik yang jauh dari semua pusat berarti profilnya "
            "tidak biasa."
        )
    with kanan:
        st.markdown("**Seberapa dekat ke tiap segmen?**")
        tampilkan(
            charts.jarak_centroid([nama[i] for i in range(len(nama))], jarak, WARNA,
                                  ambang, terpilih=segmen),
            alt="Jarak profil input ke pusat tiap segmen",
        )
        st.caption(
            "Makin pendek batang, makin mirip; batang segmen terpilih ditebalkan. "
            "Kalau semua batang panjang, profil ini di luar pengalaman data."
        )

    st.markdown("**Rekomendasi**")
    for saran in info[sid[segmen]]["rekomendasi"]:
        st.write(f"- {saran}")

    st.caption(
        f"Hasil untuk input saat ini: tenure {tenure} bulan, "
        f"${charts.angka(monthly)}/bulan, {layanan} layanan, kontrak {kontrak}. "
        "Segmentasi bersifat deskriptif — churn rate adalah rata-rata kelompok, "
        "bukan ramalan untuk individu ini."
    )

# ---------------------------------------------------------------------------
# Tab 4 — Metode & kualitas
# ---------------------------------------------------------------------------
with tab_metode:
    st.subheader("Boleh dipercaya sampai mana?")
    st.caption(
        "Bagian ini untuk yang bertanya 'kok yakin empat segmen, bukan dua atau lima?' "
        "Semua angka dihitung pada data yang sama yang membentuk segmen."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah segmen (k)", metrik["k"])
    m2.metric("Silhouette", f"{metrik['silhouette']:.3f}",
              help="0,37 = struktur sedang: kelompok terpisah, tapi ada pelanggan di perbatasan")
    m3.metric("Davies–Bouldin", f"{metrik['davies_bouldin']:.3f}",
              help="Makin kecil makin baik")
    m4.metric("PCA 2 komponen", charts.persen(metrik["pca_variance"]),
              help="Dua dimensi pertama sudah mewakili sebagian besar variasi data")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("ARI vs label churn", f"{metrik['ari_churn']:.3f}",
              help="Rendah itu wajar: cluster tidak meniru label per orang")
    m6.metric("ARI tanpa TotalCharges", f"{metrik['ari_tanpa_total']:.3f}",
              help="Pembagian tetap mirip walau satu fitur dibuang")
    m7.metric("Data uji", "tidak ada",
              help="Semua metrik dihitung pada data yang membentuk segmen (in-sample), jadi cenderung optimistis")
    m8.metric("Stabilitas antar seed", f"{min(v for _, v in uji_stabilitas()):.3f}",
              help="ARI terendah dari empat seed berbeda")

    st.divider()
    st.markdown("**Kenapa k=4, padahal silhouette tertinggi di k=2?**")
    tampilkan(
        charts.elbow(bundle["tabel_k"], metrik["k"]),
        alt="Grafik elbow dan silhouette terhadap jumlah segmen, dengan penanda k=2 dan k=4",
    )
    st.caption(
        f"Silhouette memang memuncak di k={int(bundle['tabel_k']['silhouette'].idxmax())}, "
        "tetapi pembagian itu hanya memisahkan pelanggan lama vs baru dan "
        "menggabungkan dua kelompok berisiko yang butuh strategi berbeda. Elbow "
        "paling jelas di k=4 dan silhouette 0,371 masih tergolong struktur wajar."
    )

    st.divider()
    st.markdown("**Apakah cluster ini kebetulan?**")
    tampilkan(
        charts.stabilitas(uji_stabilitas()),
        alt="Tingkat kesamaan pembagian segmen untuk empat seed berbeda",
    )
    st.caption(
        "Model dilatih ulang dengan empat seed berbeda. ARI hampir 1,000 berarti "
        "pembagian segmennya sama — bukan hasil kebetulan satu inisialisasi."
    )

    with st.expander("Keterbatasan yang perlu dibaca sebelum memakai angka ini"):
        st.markdown(
            "- **Deskriptif, bukan prediktif.** Tidak ada akurasi per individu; "
            "churn rate adalah rata-rata kelompok.\n"
            "- **ARI terhadap label churn hanya 0,017.** Cluster tidak meniru label "
            "per orang. Nilainya ada pada perbedaan risiko antar kelompok "
            "(2,1%–41,1%) — bukan pada ketepatan menebak siapa yang pergi.\n"
            "- **Silhouette dihitung in-sample** dan tanpa data uji, jadi cenderung "
            "lebih bagus daripada performa pada pelanggan baru.\n"
            "- **Fitur saling berkorelasi.** `TotalCharges` ≈ tenure × tagihan "
            "bulanan, sehingga sumbu 'lama & nilai' berbobot lebih besar daripada "
            "tipe kontrak dalam jarak Euclidean. Diuji tanpa fitur itu: ARI 0,83, "
            "jadi kesimpulan tidak rapuh — tapi bobotnya tidak seimbang.\n"
            "- **Validasi agak sirkular.** Fitur dipilih dengan intuisi churn "
            "(tenure, kontrak), jadi pemisahan churn sebagian sudah 'terbawa'.\n"
            "- **Data satu titik waktu.** Tidak ada informasi kapan pelanggan pergi."
        )

    with st.expander("Keputusan teknis"):
        st.markdown(
            "- **K-Means, k=4, n_init=10, random_state=42** — dipilih setelah "
            "membandingkan Agglomerative dan DBSCAN (DBSCAN menandai 4–329 "
            "pelanggan sebagai noise).\n"
            "- **5 fitur**: tenure, tagihan bulanan, total pembayaran, jumlah "
            "layanan aktif, kontrak (ordinal 0/1/2). Kategori lain tidak di-one-hot "
            "supaya jarak tidak didominasi puluhan kolom 0/1.\n"
            "- **StandardScaler** pada semua fitur; tanpa itu jarak hampir "
            "seluruhnya ditentukan total tagihan.\n"
            "- **Tanpa train/test split** — tidak ada label yang dipelajari, semua "
            "pelanggan memang membentuk segmen.\n"
            "- **Churn hanya untuk validasi**, dibaca setelah segmen jadi.\n"
            "- **Grafik memakai Plotly** supaya bisa di-zoom, difilter lewat legenda, "
            "dan menampilkan detail saat kursor diarahkan."
        )

# ---------------------------------------------------------------------------
# Tab 5 — Data
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Data dengan label segmen")
    st.caption(
        f"{charts.angka(len(df))} pelanggan · sumber: `data/clean/churn_segmented.csv` · "
        "label `Churn` hanya untuk validasi, tidak dipakai membentuk segmen."
    )

    pilih = st.multiselect("Filter segmen", URUT, default=URUT)
    tampil = df[df["segmen_nama"].isin(pilih)].copy()
    tampil["_urut"] = tampil["segmen_nama"].map({s: i for i, s in enumerate(URUT)})
    tampil = tampil.sort_values(["_urut", "Churn"], ascending=[True, False])

    kolom = ["segmen_nama", "tenure", "Contract", "InternetService",
             "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]
    st.dataframe(
        tampil[kolom].head(400).rename(columns={"segmen_nama": "segmen"}),
        width="stretch", height=430, hide_index=True,
    )
    st.download_button(
        "Unduh CSV",
        tampil[kolom].to_csv(index=False).encode("utf-8"),
        file_name="churn_segmented.csv",
        mime="text/csv",
    )
    st.caption(
        f"Menampilkan maksimal 400 baris, diurutkan dari segmen paling berisiko. "
        f"Total baris terfilter: {charts.angka(len(tampil))}."
    )

st.divider()
st.caption(
    "Segmentasi menjelaskan **tipe** pelanggan, bukan menilai satu orang. "
    "Angka churn di sini adalah rata-rata kelompok pada data historis."
)

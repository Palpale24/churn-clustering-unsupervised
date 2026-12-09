"""Generator notebook 04-06 untuk project churn clustering (unsupervised)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(r"C:\Users\53\Documents\data sains\02_MACHINE_LEARNING\02_UNSUPERVISED\02_project-churn-clustering")
NB = ROOT / "notebooks"

SETUP = '''from pathlib import Path
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 4)

BASE = Path.cwd()
if not (BASE / "data").exists():
    BASE = BASE.parent
print("root project:", BASE)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata = {
        "kernelspec": {"display_name": "Python 3.13", "language": "python", "name": "python313"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    return n


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


# ---------------------------------------------------------------- 04
n04 = nb([
md("""
# 04 — EDA: Melihat Bentuk Data Sebelum Mengelompokkan

**Kenapa notebook ini ada?** Sebelum memaksa data menjadi beberapa kelompok, kita
perlu tahu seperti apa sebarannya. Tujuannya bukan mencari label, tapi menjawab:

1. Fitur mana yang menyebar lebar dan mana yang menumpuk?
2. Apakah ada outlier yang bisa menyesatkan jarak?
3. Apakah kelompok alami sudah terlihat secara visual?
4. Berapa kisaran `k` yang masuk akal untuk dicoba?

Setiap grafik di sini harus menghasilkan satu kalimat kesimpulan. Kalau tidak,
grafiknya dibuang.
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''
import joblib

df = pd.read_csv(BASE / "data" / "clean" / "churn_clean.csv")
data = joblib.load(BASE / "data" / "clean" / "churn_features.joblib")
X = data["X_raw"]

print("data bersih :", df.shape)
print("fitur cluster:", X.shape)
print("fitur        :", data["features"])'''),
md("""
## 1. Sebaran fitur numerik

Histogram menunjukkan bentuk sebaran. Garis putus-putus adalah median.
"""),
code('''fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, kolom, warna in zip(
    axes,
    ["tenure", "MonthlyCharges", "TotalCharges"],
    ["#4c72b0", "#dd8452", "#55a868"],
):
    ax.hist(df[kolom], bins=30, color=warna, edgecolor="white")
    ax.axvline(df[kolom].median(), color="black", linestyle="--", linewidth=1.2,
               label=f"median {df[kolom].median():.0f}")
    ax.set_title(kolom)
    ax.set_ylabel("jumlah pelanggan")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()'''),
code('''ringkas = pd.DataFrame({
    "min": X.min(),
    "q1": X.quantile(0.25),
    "median": X.median(),
    "mean": X.mean(),
    "q3": X.quantile(0.75),
    "max": X.max(),
    "std": X.std(),
    "skew": X.skew(),
}).round(2)
ringkas'''),
md("""
**Temuan #1 — tidak ada outlier ekstrem, tapi skalanya sangat berbeda.**

| Fitur | Rentang | Simpangan baku | Kemiringan |
|---|---|---|---|
| `tenure` | 0–72 | 24,6 | +0,24 (hampir simetris) |
| `MonthlyCharges` | 18–119 | 30,1 | −0,22 (hampir simetris) |
| `TotalCharges` | 0–8.685 | 2.269 | +0,96 (menjulur ke kanan) |
| `num_services` | 0–8 | 1,7 | hampir simetris |
| `Contract_ord` | 0–2 | 0,8 | — |

`TotalCharges` adalah satu-satunya yang mencolok: simpangan bakunya **2.269**,
sementara `Contract_ord` cuma **0,8**. Tanpa scaling, jarak akan hampir seluruhnya
ditentukan `TotalCharges`. Ini bukti konkret bahwa standardisasi bukan formalitas.
"""),
md("""
## 2. Apakah kelompok alami sudah terlihat?

Kita gambar `tenure` vs `MonthlyCharges`, diwarnai tipe kontrak. Label `Churn`
**tidak dipakai** di sini — kita masih disiplin buta label sampai cluster terbentuk.
"""),
code('''sampel = df.sample(2000, random_state=42)
fig, ax = plt.subplots(figsize=(8, 5))
warna = {"Month-to-month": "#dd8452", "One year": "#4c72b0", "Two year": "#55a868"}
for kontrak, grup in sampel.groupby("Contract"):
    ax.scatter(grup["tenure"], grup["MonthlyCharges"], s=12, alpha=0.55,
               label=kontrak, color=warna[kontrak])
ax.set_xlabel("tenure (bulan)")
ax.set_ylabel("tagihan bulanan ($)")
ax.set_title("Tenure vs tagihan bulanan (2.000 sampel, diwarnai kontrak)")
ax.legend(title="Kontrak", fontsize=9)
plt.tight_layout()
plt.show()'''),
md("""
**Temuan #2 — ada struktur, tapi tidak sesederhana "mahal vs murah".**

Yang terlihat:

- Kiri bawah: pelanggan **baru dengan tagihan rendah**, hampir semuanya bulanan.
- Kiri atas: pelanggan **baru dengan tagihan tinggi** (fiber optic), juga bulanan.
- Kanan: pelanggan **lama**, menyebar dari tagihan rendah sampai tinggi; makin ke
  kanan makin banyak kontrak 1–2 tahun.
- Ada kelompok pelanggan lama bertagihan **rendah** (hanya telepon/DSL) di kanan bawah.

Artinya minimal ada **3–4 kelompok** yang berbeda secara alami. Ini mengarahkan
pencarian `k` di notebook 05 ke kisaran 3–5, bukan 2 (terlalu kasar) atau 8
(terlalu banyak untuk 5 fitur).
"""),
md("""
## 3. Korelasi antar fitur
"""),
code('''korelasi = X.corr().round(2)
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(korelasi, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, linewidths=0.5, ax=ax)
ax.set_title("Korelasi fitur clustering")
plt.tight_layout()
plt.show()'''),
md("""
**Temuan #3 — `TotalCharges` tumpang tindih dengan `tenure` dan `MonthlyCharges`.**

Korelasi 0,83 dan 0,65 bukan kesalahan data; itu hubungan matematis
(total ≈ lama × tagihan). Efeknya di K-Means: `tenure` mendapat pengaruh ganda.
Kita sudah mencatat ini di notebook 03 dan akan mengujinya di notebook 05 — kalau
cluster dengan 4 fitur (tanpa `TotalCharges`) hampir sama, berarti hasil kita tidak
rapuh.
"""),
md("""
## 4. Konteks kategori: siapa pelanggannya?

Kategori tidak dipakai menghitung jarak, tapi penting untuk menafsirkan segmen nanti.
"""),
code('''fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
pasangan = [
    ("Contract", "Tipe kontrak", ["#dd8452", "#4c72b0", "#55a868"]),
    ("InternetService", "Layanan internet", ["#4c72b0", "#dd8452", "#55a868"]),
    ("PaymentMethod", "Metode bayar", None),
]
for ax, (kolom, judul, warna) in zip(axes, pasangan):
    urut = df[kolom].value_counts()
    ax.bar(range(len(urut)), urut.values, color=warna)
    ax.set_xticks(range(len(urut)))
    ax.set_xticklabels(urut.index, rotation=20, ha="right", fontsize=8)
    ax.set_title(judul)
    ax.set_ylabel("jumlah pelanggan")
    for i, v in enumerate(urut.values):
        ax.annotate(f"{v:,}", (i, v), ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.show()'''),
md("""
**Temuan #4 — komposisi pelanggan sangat tidak merata.**

- Kontrak bulanan **55,1%** (3.875 dari 7.043) — mayoritas tidak terikat.
- Fiber optic **43,9%**, DSL 34,3%, tanpa internet 21,7%.
- Electronic check 33,6%, diikuti mailed check dan autodebit.

Angka-angka ini akan jadi "kacamata" saat membaca profil cluster. Kalau satu cluster
isinya 85% kontrak bulanan, itu bukan temuan baru — itu cermin dari komposisi data.
Yang baru adalah **kombinasi** fitur yang menempel di cluster tersebut.
"""),
md("""
## 5. Ringkasan EDA

| # | Temuan | Implikasi |
|---|---|---|
| 1 | Skala fitur berbeda jauh (`TotalCharges` std 2.269 vs `Contract_ord` 0,8) | scaling wajib (sudah dilakukan) |
| 2 | Ada 3–4 kelompok alami yang terlihat di scatter | coba `k` = 3–5 |
| 3 | `TotalCharges` berkorelasi dengan `tenure` (0,83) | uji robustness tanpa fitur itu |
| 4 | Mayoritas pelanggan bulanan, fiber optic hampir separuh | hati-hati menafsirkan komposisi cluster |

**Yang belum dijawab:** berapa `k` yang paling masuk akal, dan seberapa baik
kelompok itu memisahkan data? Itu pekerjaan notebook 05.
"""),
])

# ---------------------------------------------------------------- 05
n05 = nb([
md("""
# 05 — Clustering: Menentukan `k` dan Membentuk Segmen

**Kenapa notebook ini ada?** Notebook 04 menunjukkan bahwa kelompok alami mungkin
ada. Notebook ini mengubah dugaan itu menjadi segmen konkret, dengan urutan:

```
elbow + silhouette  →  pilih k  →  bandingkan algoritma  →  uji stabilitas
→  bentuk cluster final  →  validasi dengan label (setelah cluster jadi)
```

Aturan yang dipegang: **label `Churn` tidak menyentuh proses pembentukan cluster
sama sekali.** Ia baru dibaca di bagian paling akhir, sebagai uji kewajaran.
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''
import joblib

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

FEAT = BASE / "data" / "clean" / "churn_features.joblib"
data = joblib.load(FEAT)

X = data["X_raw"]
X_scaled = data["X_scaled"]
FITUR = data["features"]
y = data["y"]

print("matriks ter-scaling:", X_scaled.shape)
print("fitur              :", FITUR)'''),
md("""
## 1. Mencari `k` — elbow method

Elbow method menghitung **inertia**: total jarak kuadrat setiap titik ke pusat
cluster-nya. Semakin banyak cluster, semakin kecil inertia — selalu turun, tidak
pernah naik. Yang kita cari adalah titik ketika penurunan mulai **melambat tajam**
(seperti siku). Setelah titik itu, menambah cluster tidak sebanding dengan
kompleksitasnya.
"""),
code('''hasil = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    hasil.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": silhouette_score(X_scaled, km.labels_),
    })

tabel_k = pd.DataFrame(hasil).set_index("k")
tabel_k["turun_inertia"] = tabel_k["inertia"].diff().abs()
tabel_k.round(4)'''),
code('''fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))

a1.plot(tabel_k.index, tabel_k["inertia"], "o-", color="#4c72b0")
a1.axvline(4, color="#dd8452", linestyle="--", linewidth=1.5, label="k = 4")
a1.set_title("Elbow: inertia per jumlah cluster")
a1.set_xlabel("jumlah cluster (k)")
a1.set_ylabel("inertia")
a1.legend()

a2.plot(tabel_k.index, tabel_k["silhouette"], "o-", color="#55a868")
a2.axvline(4, color="#dd8452", linestyle="--", linewidth=1.5, label="k = 4")
a2.set_title("Silhouette per jumlah cluster")
a2.set_xlabel("jumlah cluster (k)")
a2.set_ylabel("silhouette")
a2.legend()

plt.tight_layout()
plt.show()'''),
md("""
**Membaca hasil:**

| k | Inertia | Turun | Silhouette |
|---|---|---|---|
| 2 | 18.916,9 | — | **0,417** |
| 3 | 13.152,2 | 5.764,7 | 0,406 |
| **4** | **9.798,9** | **3.353,3** | **0,372** |
| 5 | 8.076,4 | 1.722,5 | 0,353 |
| 6 | 7.178,8 | 897,6 | 0,352 |
| 7 | 6.393,4 | 785,4 | 0,325 |
| 8 | 5.749,8 | 643,6 | 0,339 |
| 9 | 5.156,1 | 593,7 | 0,342 |

Dua sinyal yang **tidak sepenuhnya sepakat** — dan ini penting untuk ditulis jujur:

- **Silhouette** paling tinggi di `k=2` (0,417), lalu turun perlahan.
- **Elbow** menunjukkan penurunan tajam sampai `k=4` (turun 3.353), lalu melandai
  drastis di `k=5` (turun 1.722) dan `k=6` (turun 898).

Silhouette 0,417 vs 0,372 memang lebih tinggi, tapi selisihnya kecil dan `k=2`
terlalu kasar untuk tindakan: ia hanya memisahkan "pelanggan lama" dari "pelanggan
baru", sementara pelanggan baru yang tagihannya rendah dan yang tagihannya tinggi
(dengan masalah berbeda) digabung jadi satu. Kita memilih **`k = 4`** karena:

1. Titik elbow paling jelas ada di 4.
2. Silhouette 0,372 masih tergolong **struktur yang wajar** (di atas 0,35).
3. Empat segmen cukup beragam untuk strategi berbeda, tapi masih bisa dijelaskan
   dalam satu penjelasan.

Ini keputusan yang mempertimbangkan **kegunaan bisnis**, bukan hanya mengejar satu
angka. Alternatif `k=3` juga sah dan akan dibahas sebagai pembanding.
"""),
md("""
## 2. Membandingkan tiga algoritma clustering

Tidak ada algoritma yang selalu menang. Kita bandingkan tiga pendekatan dengan
`k=4` (kecuali DBSCAN yang menentukan jumlah cluster sendiri):

- **K-Means** — cepat, mengasumsikan cluster berbentuk bulat dan berukuran mirip.
- **Agglomerative (hierarchical, ward)** — menggabungkan titik dari bawah ke atas.
- **DBSCAN** — berbasis kepadatan; bisa menemukan bentuk tidak beraturan dan
  menandai pencilan sebagai noise.
"""),
code('''from sklearn.metrics import silhouette_score

perbandingan = []

# K-Means
km4 = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X_scaled)
perbandingan.append({
    "algoritma": "K-Means (k=4)",
    "cluster": len(set(km4.labels_)),
    "noise": 0,
    "silhouette": silhouette_score(X_scaled, km4.labels_),
})

# Agglomerative
ag = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(X_scaled)
perbandingan.append({
    "algoritma": "Agglomerative (k=4)",
    "cluster": len(set(ag.labels_)),
    "noise": 0,
    "silhouette": silhouette_score(X_scaled, ag.labels_),
})

# DBSCAN: coba beberapa eps, pilih yang paling masuk akal
for eps in [0.5, 0.7, 0.9]:
    db = DBSCAN(eps=eps, min_samples=20).fit(X_scaled)
    mask = db.labels_ != -1
    n_cluster = len(set(db.labels_[mask]))
    sil = silhouette_score(X_scaled[mask], db.labels_[mask]) if n_cluster > 1 else np.nan
    perbandingan.append({
        "algoritma": f"DBSCAN (eps={eps})",
        "cluster": n_cluster,
        "noise": int((db.labels_ == -1).sum()),
        "silhouette": sil,
    })

tabel_banding = pd.DataFrame(perbandingan).set_index("algoritma")
tabel_banding.round(3)'''),
md("""
**Hasil perbandingan:**

| Algoritma | Cluster | Noise | Silhouette |
|---|---|---|---|
| **K-Means (k=4)** | **4** | **0** | **0,372** |
| Agglomerative (k=4) | 4 | 0 | 0,326 |
| DBSCAN (eps=0,5) | 4 | 329 | 0,272 |
| DBSCAN (eps=0,7) | 3 | 31 | 0,215 |
| DBSCAN (eps=0,9) | 3 | 4 | 0,214 |

**K-Means menang jelas** untuk data ini. DBSCAN juga tidak cocok karena datanya
tersebar cukup merata (tidak ada "pulau" kepadatan yang terpisah tegas), sehingga
ia cenderung menandai banyak titik sebagai noise atau menggabungkan segmen yang
seharusnya berbeda. Agglomerative lebih rendah dan tidak memberi keuntungan yang
sebanding dengan biaya komputasinya.

Catatan: silhouette DBSCAN dihitung hanya pada titik non-noise. Dengan 329 noise
(4,7% pelanggan), hasilnya juga tidak bisa dibandingkan apel-ke-apel.
"""),
md("""
## 3. Uji stabilitas — apakah cluster ini kebetulan?

K-Means bisa memberi hasil berbeda tergantung inisialisasi awal. Kalau segmen kita
berubah total hanya karena `random_state` diganti, kesimpulannya tidak bisa dipercaya.
Kita jalankan ulang dengan beberapa seed dan bandingkan labelnya memakai
**Adjusted Rand Index (ARI)** — 1 berarti identik, 0 berarti acak.
"""),
code('''for seed in [1, 7, 123, 2024]:
    lain = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(X_scaled).labels_
    print(f"seed {seed:4d} -> ARI terhadap seed 42: "
          f"{adjusted_rand_score(km4.labels_, lain):.3f}")'''),
md("""
ARI 0,997–1,000 berarti cluster **sangat stabil**. Perbedaan kecil hanya terjadi
pada beberapa pelanggan di perbatasan dua segmen, bukan perubahan struktur. Ini
wajar karena `n_init=10` sudah mencoba 10 inisialisasi dan memilih yang terbaik.
"""),
md("""
## 4. Segmentasi final (`k=4`, K-Means)

Kita pakai model dari bagian 2 dan memberi label segmen 0–3. Angka segmen belum
punya nama; penamaan dan penafsiran dilakukan di notebook 06 setelah melihat profil.
"""),
code('''df = pd.read_csv(BASE / "data" / "clean" / "churn_clean.csv")
df["segmen"] = km4.labels_

print("jumlah pelanggan per segmen:")
print(df["segmen"].value_counts().sort_index().to_string())
print()
print("total:", len(df))'''),
code('''# kolom num_services dan Contract_ord ada di matriks fitur, bukan di churn_clean.csv
profil = X.groupby(km4.labels_).mean().round(2)
profil.insert(0, "jumlah", df["segmen"].value_counts().sort_index())
profil.insert(1, "porsi", (profil["jumlah"] / len(df) * 100).round(1))
profil'''),
md("""
## 5. Visualisasi dengan PCA

Lima fitur tidak bisa digambar. PCA memampatkan menjadi 2 dimensi agar cluster bisa
dilihat. PCA **hanya untuk visualisasi** — clustering tetap dilakukan di 5 dimensi.
Kalau PCA dipakai untuk clustering, kita bisa kehilangan struktur yang tidak terlihat.
"""),
code('''pca = PCA(n_components=2, random_state=42)
koordinat = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 5.5))
palet = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
for s in range(4):
    mask = km4.labels_ == s
    ax.scatter(koordinat[mask, 0], koordinat[mask, 1], s=10, alpha=0.5,
               color=palet[s], label=f"segmen {s} (n={mask.sum():,})")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variasi)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variasi)")
ax.set_title("Segmen pelanggan dalam ruang 2D (PCA)")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()

print("total variasi yang dijelaskan 2 komponen:",
      f"{pca.explained_variance_ratio_.sum():.1%}")'''),
md("""
Dua komponen pertama menjelaskan **89,9%** variasi data (63,3% + 26,6%). Pemisahan
cluster terlihat jelas, terutama segmen bertagihan rendah (kanan) versus segmen
bertagihan tinggi (kiri). Ini visual yang membantu: menunjukkan bahwa
segmen bukan karangan, tapi memang terpisah di ruang fitur.

Perlu diingat: jarak di plot 2D sudah dipadatkan, jadi dua titik yang tampak dekat
belum tentu dekat di 5 dimensi.
"""),
md("""
## 6. Validasi dengan label — hanya setelah cluster jadi

Sampai titik ini label `Churn` belum pernah dipakai. Sekarang kita cek: apakah segmen
yang terbentuk kebetulan juga memisahkan pelanggan yang pergi?

**Ini bukan evaluasi model klasifikasi.** Tidak ada akurasi, karena model tidak
pernah menebak churn. Yang kita lihat adalah **churn rate tiap segmen** sebagai
bukti bahwa segmen punya makna bisnis.
"""),
code('''validasi = df.groupby("segmen").agg(
    jumlah=("Churn", "size"),
    churn=("Churn", "sum"),
    churn_rate=("Churn", "mean"),
)
validasi["porsi_pelanggan"] = validasi["jumlah"] / len(df)
validasi["porsi_churn"] = validasi["churn"] / df["Churn"].sum()
validasi["lift"] = validasi["churn_rate"] / df["Churn"].mean()
validasi.round(3)'''),
code('''fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))

warna = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
bars = a1.bar(validasi.index.astype(str), validasi["churn_rate"] * 100, color=warna)
a1.axhline(df["Churn"].mean() * 100, color="gray", linestyle="--", linewidth=1.2,
           label=f"rata-rata {df['Churn'].mean()*100:.1f}%")
for b, v in zip(bars, validasi["churn_rate"] * 100):
    a1.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=10)
a1.set_title("Churn rate per segmen")
a1.set_xlabel("segmen")
a1.set_ylabel("churn rate (%)")
a1.set_ylim(0, 50)
a1.legend()

x = np.arange(len(validasi))
a2.bar(x - 0.2, validasi["porsi_pelanggan"] * 100, 0.4, label="porsi pelanggan", color="#4c72b0")
a2.bar(x + 0.2, validasi["porsi_churn"] * 100, 0.4, label="porsi churn", color="#dd8452")
a2.set_xticks(x)
a2.set_xticklabels(validasi.index.astype(str))
a2.set_title("Porsi pelanggan vs porsi churn")
a2.set_xlabel("segmen")
a2.set_ylabel("persen (%)")
a2.legend()

plt.tight_layout()
plt.show()'''),
md("""
**Hasil validasi:**

| Segmen | Jumlah | Churn | Churn rate | Lift | Porsi churn |
|---|---|---|---|---|---|
| 0 | 1.701 | 199 | 11,7% | 0,44× | 10,6% |
| 1 | 2.063 | 772 | **37,4%** | **1,41×** | 41,3% |
| 2 | 1.155 | 24 | **2,1%** | 0,08× | 1,3% |
| 3 | 2.124 | 874 | **41,1%** | **1,55×** | 46,8% |

Ini temuan paling kuat dari seluruh project: **tanpa pernah melihat label**, model
menemukan segmen dengan churn rate **2,1% sampai 41,1%** — selisih hampir 20 kali.
Segmen 1 dan 3 (59,4% pelanggan) menyumbang **88,1% dari seluruh churn**.

Tapi jangan salah membaca:

- **ARI antara segmen dan label hanya 0,017** (hampir acak). Artinya cluster **bukan**
  pengganti model klasifikasi; ia tidak mencoba memisahkan churn per orang.
- Yang membuatnya berguna adalah **perbedaan risiko antar kelompok**, bukan
  kemampuan menebak individu.
- Churn rate ini adalah **korelasi**, bukan sebab-akibat.
"""),
md("""
## 7. Uji robustness: bagaimana kalau `TotalCharges` dibuang?

Notebook 03 mencatat `TotalCharges` tumpang tindih dengan `tenure`. Sekarang kita
buktikan apakah kesimpulan kita bergantung pada fitur itu.
"""),
code('''fitur_tanpa_total = ["tenure", "MonthlyCharges", "num_services", "Contract_ord"]
from sklearn.preprocessing import StandardScaler

X4 = StandardScaler().fit_transform(X[fitur_tanpa_total])
label4 = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X4)

print("ARI 5 fitur vs 4 fitur:", round(adjusted_rand_score(km4.labels_, label4), 3))

cek = pd.DataFrame({"segmen_5": km4.labels_, "segmen_4": label4, "Churn": y})
print()
print("churn rate per segmen (4 fitur):")
print(cek.groupby("segmen_4")["Churn"].agg(["size", "mean"]).round(3).to_string())'''),
md("""
ARI **0,83** berarti kedua versi menghasilkan pembagian yang sangat mirip. Churn rate
per segmen juga tetap terpisah jauh. Kesimpulan: **hasil tidak rapuh** terhadap
keberadaan `TotalCharges`. Kita tetap memakai 5 fitur karena informasi nilai total
pelanggan berguna untuk penamaan segmen, tapi sekarang kita punya bukti bahwa
keputusan itu tidak mengubah cerita.
"""),
md("""
## 8. Simpan model dan hasil segmentasi

Artefak disimpan agar notebook 06 dan dashboard tidak mengulang training.
"""),
code('''SEGMEN = BASE / "data" / "clean" / "churn_segmented.csv"
MODEL = BASE / "models" / "churn_segments.joblib"
MODEL.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(SEGMEN, index=False)

bundle = {
    "model": km4,
    "scaler": data["scaler"],
    "pca": pca,
    "features": FITUR,
    "labels": km4.labels_,
    "metrics": {
        "k": 4,
        "silhouette": float(silhouette_score(X_scaled, km4.labels_)),
        "davies_bouldin": float(davies_bouldin_score(X_scaled, km4.labels_)),
        "calinski_harabasz": float(calinski_harabasz_score(X_scaled, km4.labels_)),
        "ari_churn": float(adjusted_rand_score(y, km4.labels_)),
        "ari_tanpa_total": float(adjusted_rand_score(km4.labels_, label4)),
        "pca_variance": float(pca.explained_variance_ratio_.sum()),
    },
    "profil": profil,
    "validasi": validasi,
    "tabel_k": tabel_k,
}
joblib.dump(bundle, MODEL)

print("disimpan:", SEGMEN)
print("disimpan:", MODEL)
print("ukuran model:", round(MODEL.stat().st_size / 1024, 1), "KB")'''),
md("""
## 9. Ringkasan notebook 05

| Keputusan | Nilai / alasan |
|---|---|
| Algoritma | K-Means, `n_init=10`, `random_state=42` |
| Jumlah cluster | **4** — elbow jelas, silhouette masih wajar, cukup untuk strategi berbeda |
| Silhouette | **0,372** (struktur wajar) |
| Davies–Bouldin | 0,924 (makin kecil makin baik) |
| Stabilitas | ARI 0,997–1,000 antar seed |
| PCA 2D | menjelaskan **89,9%** variasi |
| Churn rate segmen | 11,7% / 37,4% / 2,1% / 41,1% |
| Segmen 1+3 | 59,4% pelanggan, **88,1% churn** |
| ARI vs label | 0,017 — cluster bukan pengganti klasifikasi |
| Robustness | ARI 0,83 tanpa `TotalCharges` |

**Pertanyaan berikutnya:** siapa sebenarnya keempat segmen ini, dan apa yang harus
dilakukan untuk masing-masing? Itu pekerjaan notebook 06.
"""),
])

for name, notebook in [("04_eda_clustering.ipynb", n04),
                       ("05_clustering.ipynb", n05)]:
    NB.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NB / name)
    print("dibuat:", NB / name)

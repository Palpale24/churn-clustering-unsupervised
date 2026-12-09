"""Generator notebook 06 untuk project churn clustering (unsupervised)."""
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


n06 = nb([
md("""
# 06 — Dari Cluster ke Keputusan

**Kenapa notebook ini ada?** Notebook 05 menghasilkan empat kelompok angka. Angka
belum berguna sampai kita bisa menjawab tiga pertanyaan:

1. **Siapa** keempat segmen ini? (beri nama yang bisa diingat)
2. **Apa** yang membedakan mereka?
3. **Apa** yang harus dilakukan untuk masing-masing?

Notebook ini menjawab ketiganya: memberi nama, menjelaskan profil, dan menyusun
rekomendasi yang bisa dieksekusi.
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''
import joblib

MODEL = BASE / "models" / "churn_segments.joblib"
FEAT = BASE / "data" / "clean" / "churn_features.joblib"

bundle = joblib.load(MODEL)
data = joblib.load(FEAT)

df = pd.read_csv(BASE / "data" / "clean" / "churn_segmented.csv")
X = data["X_raw"]
FITUR = data["features"]

print("model  :", MODEL.name)
print("segmen :", bundle["metrics"]["k"])
print("silhouette:", round(bundle["metrics"]["silhouette"], 3))'''),
md("""
## 1. Profil tiap segmen

Kita ringkas lima fitur clustering plus churn rate. Kolom `porsi_churn` menunjukkan
berapa persen dari seluruh churn berasal dari segmen itu — berbeda dari `churn_rate`
yang menunjukkan risiko **per orang**.
"""),
code('''seg = X.copy()
seg["segmen"] = bundle["labels"]
seg["Churn"] = data["y"].values

profil = seg.groupby("segmen").agg(
    jumlah=("Churn", "size"),
    churn_n=("Churn", "sum"),
    churn_rate=("Churn", "mean"),
    tenure=("tenure", "mean"),
    monthly=("MonthlyCharges", "mean"),
    total=("TotalCharges", "mean"),
    layanan=("num_services", "mean"),
    kontrak=("Contract_ord", "mean"),
)
profil["porsi_pelanggan"] = profil["jumlah"] / len(seg)
profil["porsi_churn"] = profil["churn_n"] / seg["Churn"].sum()
profil["lift"] = profil["churn_rate"] / seg["Churn"].mean()

tampil = profil.copy()
for c in ["churn_rate", "porsi_pelanggan", "porsi_churn"]:
    tampil[c] = (tampil[c] * 100).round(1)
tampil[["tenure", "monthly", "total", "layanan", "kontrak", "lift"]] = \\
    tampil[["tenure", "monthly", "total", "layanan", "kontrak", "lift"]].round(2)
tampil'''),
md("""
**Membaca tabel:**

| Segmen | Ciri utama | Churn rate |
|---|---|---|
| 0 | Lama (62 bln), tagihan tinggi ($93), 6 layanan, kontrak panjang | 11,7% |
| 1 | Baru (9 bln), tagihan rendah ($44), 1,5 layanan, hampir semua bulanan | 37,4% |
| 2 | Lama (47 bln), tagihan sangat rendah ($28), 1,7 layanan, kontrak panjang | 2,1% |
| 3 | Menengah (24 bln), tagihan tinggi ($83), 4 layanan, mayoritas bulanan | 41,1% |

Ada pola yang langsung terlihat: **bukan tagihan tinggi atau rendah yang menentukan
risiko, tapi kombinasi tagihan + kontrak + masa berlangganan.** Segmen 0 dan 3
sama-sama bertagihan tinggi, tapi churn-nya 11,7% vs 41,1%. Pembedanya: kontrak.
"""),
md("""
## 2. Memberi nama yang bisa diingat

Nama harus membantu orang mengingat **profil**, bukan menambah istilah baru. Kita
pakai empat nama yang masing-masing langsung menjelaskan dua hal: posisi nilai dan
tingkat keterikatan.
"""),
code('''nama = {
    0: "Premium Setia",
    1: "Baru Rentan",
    2: "Hemat Setia",
    3: "Boros Bulanan",
}
warna = {
    0: "#4c72b0",
    1: "#dd8452",
    2: "#55a868",
    3: "#c44e52",
}
profil["nama"] = profil.index.map(nama)
profil[["nama", "jumlah", "churn_rate", "tenure", "monthly", "layanan"]]'''),
code('''# heatmap: seberapa tinggi/kecil ciri segmen dibanding rata-rata keseluruhan
kolom_profil = ["tenure", "monthly", "total", "layanan", "kontrak"]
z = (profil[kolom_profil].rename(columns={
        "monthly": "MonthlyCharges",
        "total": "TotalCharges",
        "layanan": "num_services",
        "kontrak": "Contract_ord",
    }) - X.mean()) / X.std()
z.index = profil["nama"]

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.heatmap(z, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            linewidths=0.5, ax=ax, cbar_kws={"label": "simpangan baku dari rata-rata"})
ax.set_title("Ciri khas tiap segmen (relatif terhadap rata-rata pelanggan)")
ax.set_xlabel("")
ax.set_ylabel("")
plt.tight_layout()
plt.show()'''),
md("""
Cara membaca heatmap: **merah = di atas rata-rata, biru = di bawah rata-rata.**
Contoh:

- **Premium Setia**: merah di semua fitur positif — lama, mahal, banyak layanan,
  kontrak panjang. Ini pelanggan "matang" yang sudah terikat.
- **Baru Rentan**: biru di tenure dan layanan, tapi kontrak juga biru (bulanan).
  Tagihannya rendah karena sedikit layanan.
- **Hemat Setia**: merah di tenure dan kontrak, biru di tagihan dan layanan.
  Pelanggan lama yang puas dengan paket dasar.
- **Boros Bulanan**: merah di tagihan dan layanan, biru di tenure dan kontrak.
  Pelanggan yang membayar banyak tapi belum terikat.

**Insight yang muncul:** "mahal" bukan penyebab churn. **"Mahal tanpa ikatan"** yang
berbahaya.
"""),
md("""
## 3. Komposisi kategori tiap segmen

Angka rata-rata menyembunyikan detail. Kita lihat komposisi kontrak, internet, dan
metode bayar per segmen.
"""),
code('''df["segmen_nama"] = df["segmen"].map(nama)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, kolom in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
    komposisi = (df.groupby(["segmen_nama", kolom]).size()
                 .unstack(fill_value=0))
    komposisi = komposisi.div(komposisi.sum(axis=1), axis=0) * 100
    komposisi = komposisi.loc[[nama[i] for i in range(4)]]
    komposisi.plot(kind="bar", stacked=True, ax=ax, colormap="tab20", width=0.75)
    ax.set_title(kolom)
    ax.set_xlabel("")
    ax.set_ylabel("persen (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, title=None, loc="upper right")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()'''),
md("""
**Detail yang memperkuat cerita:**

| Segmen | Kontrak bulanan | Fiber optic | Electronic check |
|---|---|---|---|
| Premium Setia | 12,6% | 62,9% | 25,4% |
| Baru Rentan | **90,5%** | 24,2% | 37,3% |
| Hemat Setia | **0,4%** | 0,5% | 7,6% |
| Boros Bulanan | **84,2%** | **71,6%** | **50,6%** |

\\* dua segmen dengan churn rendah ini didominasi autodebit (Premium 67,0%,
Hemat 58,0%), bukan electronic check.

Pola "Boros Bulanan" sangat konsisten: fiber optic + electronic check + kontrak
bulanan. Tiga hal yang di EDA supervised juga muncul sebagai penanda risiko. Tapi
perhatikan bedanya: di sini kita **tidak menebak churn per orang**; kita menemukan
bahwa ketiga ciri itu **cenderung muncul bersamaan** pada satu tipe pelanggan.
"""),
md("""
## 4. Peta risiko: mana yang paling mendesak?

Churn rate tinggi belum tentu prioritas utama kalau jumlah pelanggannya sedikit.
Kita gabungkan **risiko per orang** (churn rate) dengan **dampak volume** (jumlah
churn).
"""),
code('''fig, ax = plt.subplots(figsize=(8.5, 5.5))
for s in range(4):
    row = profil.loc[s]
    ax.scatter(row["porsi_pelanggan"] * 100, row["churn_rate"] * 100,
               s=row["churn_n"] * 2.2, color=warna[s], alpha=0.75,
               edgecolor="white", linewidth=1.5)
    ax.annotate(f"{row['nama']}\\n{row['churn_rate']*100:.1f}% · {int(row['churn_n'])} churn",
                (row["porsi_pelanggan"] * 100, row["churn_rate"] * 100),
                xytext=(0, 16), textcoords="offset points", ha="center", fontsize=9)

ax.axhline(seg["Churn"].mean() * 100, color="gray", linestyle="--", linewidth=1.2,
           label=f"churn rata-rata {seg['Churn'].mean()*100:.1f}%")
ax.set_xlabel("porsi pelanggan (%)")
ax.set_ylabel("churn rate (%)")
ax.set_title("Peta risiko: ukuran lingkaran = jumlah pelanggan churn")
ax.set_xlim(10, 36)
ax.set_ylim(0, 50)
ax.legend()
plt.tight_layout()
plt.show()'''),
md("""
**Kesimpulan peta risiko:**

- **Boros Bulanan** (kanan atas): risiko tertinggi **dan** volume terbesar →
  prioritas #1.
- **Baru Rentan** (kiri atas): risiko tinggi, volume besar → prioritas #2, tapi
  pendekatannya berbeda (onboarding, bukan diskon).
- **Premium Setia** (kanan bawah): banyak pelanggan, risiko sedang → jaga, jangan
  intervensi berlebihan.
- **Hemat Setia** (kiri bawah): risiko sangat rendah → biarkan, jangan buang budget.

Dua segmen berisiko (Baru Rentan + Boros Bulanan) adalah **59,4% pelanggan** tapi
menyumbang **88,1% churn**. Ini temuan inti segmentasi.
"""),
md("""
## 5. Rekomendasi per segmen

Rekomendasi harus **spesifik dan bisa dieksekusi**, bukan "tingkatkan loyalitas".
"""),
code('''rekomendasi = pd.DataFrame([
    {
        "segmen": "Boros Bulanan",
        "prioritas": "1 — tertinggi",
        "masalah": "Bayar mahal ($83), banyak layanan, tapi bulanan dan belum terikat",
        "tindakan": "Tawarkan upgrade kontrak 1 tahun + autodebit; audit nilai fiber optic",
        "target": "Turunkan churn 41% -> 30% dalam 6 bulan",
    },
    {
        "segmen": "Baru Rentan",
        "prioritas": "2 — tinggi",
        "masalah": "Baru 9 bulan, layanan sedikit, 90% bulanan; belum sempat merasa untung",
        "tindakan": "Onboarding 90 hari, edukasi layanan, dorong kontrak awal + tech support",
        "target": "Naikkan konversi kontrak tahun pertama",
    },
    {
        "segmen": "Premium Setia",
        "prioritas": "3 — jaga",
        "masalah": "Risiko rendah, tapi nilai tinggi; jangan sampai kehilangan",
        "tindakan": "Program loyalitas, prioritas dukungan, upsell layanan baru",
        "target": "Pertahankan churn < 12%",
    },
    {
        "segmen": "Hemat Setia",
        "prioritas": "4 — biarkan",
        "masalah": "Sangat loyal, sensitif harga, paket dasar",
        "tindakan": "Jaga stabilitas harga; jangan kirim diskon agresif yang menggerus margin",
        "target": "Pertahankan churn < 3%",
    },
])
rekomendasi'''),
md("""
Logika alokasi budget retensi:

```
Budget retensi  ->  Boros Bulanan (volume + risiko)
                ->  Baru Rentan (risiko tinggi, biaya intervensi murah)
                ->  Premium Setia (jaga, bukan kampanye besar)
                ->  Hemat Setia (hampir tidak perlu)
```

Ini berbeda dari model supervised yang memberi skor per orang. Di sini keputusan
diambil **per tipe pelanggan**, sehingga kampanye bisa dirancang sekali untuk satu
segmen, bukan satu per satu.
"""),
md("""
## 6. Keterbatasan

1. **Deskriptif, bukan prediktif.** Segmentasi menjelaskan tipe pelanggan; ia tidak
   memberi skor risiko per individu.
2. **K-Means punya asumsi.** Cluster dianggap bulat dan berukuran mirip. Data nyata
   tidak selalu begitu.
3. **Pilihan fitur subjektif.** Kami memilih 5 fitur dan membuang demografi serta
   metode bayar dari perhitungan jarak. Pilihan lain bisa menghasilkan segmen lain.
4. **`k` ditentukan manusia.** Silhouette dan elbow membantu, tapi keputusan akhir
   mempertimbangkan kegunaan bisnis.
5. **`TotalCharges` tumpang tindih dengan `tenure`.** Sudah diuji: tanpa fitur itu,
   ARI 0,83 — hasil tidak rapuh, tapi tetap dicatat.
6. **Validasi churn bersifat post-hoc.** Churn rate berbeda jauh antar segmen, tapi
   itu korelasi, bukan sebab-akibat. Tidak ada A/B test.
7. **Satu perusahaan, satu periode.** Belum tentu berlaku di tempat lain.
8. **Tidak ada data kompetitor atau alasan berhenti.** Segmen tidak bisa menjelaskan
   *mengapa* pelanggan pergi, hanya *siapa* yang mirip.
"""),
md("""
## 7. Menyimpan nama dan rekomendasi ke artefak

Dashboard butuh nama segmen, deskripsi, dan rekomendasi. Kita simpan ke bundle yang
sama agar tidak ada logika bisnis yang terduplikasi di dua tempat.
"""),
code('''info = {
    0: {
        "nama": "Premium Setia",
        "deskripsi": "Pelanggan lama (62 bulan), tagihan tinggi ($93), 6 layanan aktif, mayoritas kontrak 1-2 tahun.",
        "rekomendasi": [
            "Program loyalitas dan prioritas dukungan.",
            "Upsell layanan baru yang relevan.",
            "Jangan beri diskon agresif; margin sudah sehat.",
        ],
    },
    1: {
        "nama": "Baru Rentan",
        "deskripsi": "Pelanggan baru (9 bulan), tagihan rendah ($44), 1,5 layanan, 90,5% kontrak bulanan.",
        "rekomendasi": [
            "Onboarding 90 hari dengan edukasi layanan.",
            "Dorong kontrak 1 tahun sejak awal.",
            "Tawarkan tech support untuk menambah keterikatan.",
        ],
    },
    2: {
        "nama": "Hemat Setia",
        "deskripsi": "Pelanggan lama (47 bulan), tagihan sangat rendah ($28), paket dasar, 99,6% kontrak 1-2 tahun.",
        "rekomendasi": [
            "Jaga stabilitas harga paket dasar.",
            "Jangan buang budget retensi agresif.",
            "Pantau lewat program loyalitas rutin.",
        ],
    },
    3: {
        "nama": "Boros Bulanan",
        "deskripsi": "Pelanggan menengah (24 bulan), tagihan tinggi ($83), 4 layanan, 84,2% bulanan dan 71,6% fiber optic.",
        "rekomendasi": [
            "Prioritas retensi: tawarkan upgrade kontrak 1 tahun.",
            "Dorong autodebit untuk mengurangi friksi pembayaran.",
            "Audit nilai layanan fiber optic; pastikan sebanding dengan harga.",
        ],
    },
}

bundle["segment_names"] = {i: info[i]["nama"] for i in info}
bundle["segment_info"] = info
joblib.dump(bundle, MODEL)
print("bundle diperbarui dengan nama & rekomendasi:", MODEL.name)'''),
code('''df["segmen_nama"] = df["segmen"].map(bundle["segment_names"])
df.to_csv(BASE / "data" / "clean" / "churn_segmented.csv", index=False)

# metrics.json untuk dokumentasi & dashboard
import json
ringkas = {
    "n_pelanggan": int(len(df)),
    "churn_rate": round(float(df["Churn"].mean()), 4),
    "cluster": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                for k, v in bundle["metrics"].items()},
    "segmen": {},
}
for s in range(4):
    row = profil.loc[s]
    ringkas["segmen"][info[s]["nama"]] = {
        "jumlah": int(row["jumlah"]),
        "porsi_pelanggan": round(float(row["porsi_pelanggan"]), 4),
        "churn_n": int(row["churn_n"]),
        "churn_rate": round(float(row["churn_rate"]), 4),
        "porsi_churn": round(float(row["porsi_churn"]), 4),
        "tenure": round(float(row["tenure"]), 2),
        "monthly": round(float(row["monthly"]), 2),
        "total": round(float(row["total"]), 2),
        "layanan": round(float(row["layanan"]), 2),
    }

BUILD = BASE / "build"
BUILD.mkdir(exist_ok=True)
with open(BUILD / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(ringkas, f, ensure_ascii=False, indent=2)

print("disimpan:", BASE / "data" / "clean" / "churn_segmented.csv")
print("disimpan:", BUILD / "metrics.json")'''),
md("""
## 8. Ringkasan project

| Aspek | Hasil |
|---|---|
| Data | 7.043 pelanggan, 5 fitur perilaku |
| Metode | K-Means, `k=4`, standardisasi |
| Silhouette | 0,372 (struktur wajar) |
| Stabilitas | ARI 0,997–1,000 antar seed |
| Segmen | Premium Setia, Baru Rentan, Hemat Setia, Boros Bulanan |
| Churn rate | 11,7% / 37,4% / 2,1% / 41,1% |
| Konsentrasi churn | 2 segmen = 59,4% pelanggan, **88,1% churn** |
| Keterbatasan utama | deskriptif, bukan prediktif; korelasi, bukan sebab-akibat |

**Kesimpulan:**

> "Model supervised menjawab *siapa yang akan pergi*. Segmentasi ini menjawab
> *pelanggan seperti apa yang kita miliki*. Yang pertama untuk menentukan prioritas
> individu; yang kedua untuk merancang strategi. Dua-duanya dibutuhkan."
"""),
])

NB.mkdir(parents=True, exist_ok=True)
nbf.write(n06, NB / "06_profiling_segmen.ipynb")
print("dibuat:", NB / "06_profiling_segmen.ipynb")

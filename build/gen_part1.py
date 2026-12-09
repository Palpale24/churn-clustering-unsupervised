"""Generator notebook 01-03 untuk project churn clustering (unsupervised)."""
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

# notebook dijalankan dari folder notebooks/, jadi naik satu level ke root project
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


# ---------------------------------------------------------------- 01
n01 = nb([
md("""
# 01 — Data Understanding (Unsupervised)

**Kenapa notebook ini ada?** Project ini memakai dataset yang **sama** dengan project
supervised: Telco Customer Churn, 7.043 pelanggan. Bedanya ada di pertanyaannya.

| | Project supervised | Project unsupervised ini |
|---|---|---|
| Pertanyaan | "Apakah pelanggan ini akan churn?" | "Ada kelompok pelanggan seperti apa di data ini?" |
| Label `Churn` | dipakai untuk melatih | **disembunyikan** saat melatih |
| Output | satu angka risiko per orang | segmen + karakter tiap segmen |
| Cara menilai | recall, precision, ROC-AUC | silhouette, elbow, dan apakah segmen masuk akal |

Kunci mental modelnya: **di sini kita pura-pura tidak punya kolom `Churn`.** Model
hanya melihat perilaku pelanggan (lama berlangganan, tagihan, layanan, kontrak), lalu
mengelompokkan yang mirip. Kolom `Churn` baru dipakai **setelah** segmen terbentuk,
untuk menjawab: *apakah segmen ini kebetulan juga memisahkan pelanggan yang pergi?*

**Lima pertanyaan yang harus dijawab sebelum clustering:**

1. Berapa baris dan kolom? Apa saja isinya?
2. Tipe datanya apa? Mana angka, mana teks?
3. Ada data kotor (kosong, duplikat, tipe salah)?
4. Fitur mana yang layak dipakai menghitung kemiripan?
5. Skala tiap fitur seperti apa? (ini menentukan perlu scaling atau tidak)
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''

RAW = BASE / "data" / "raw" / "telco_churn.csv"
df = pd.read_csv(RAW)
print("file:", RAW.name)'''),
md("""
## 1. Bentuk data
"""),
code('''print("jumlah baris :", df.shape[0])
print("jumlah kolom :", df.shape[1])
print()
print("Daftar kolom:")
for i, c in enumerate(df.columns, 1):
    print(f"  {i:2d}. {c}")'''),
code('''df.head()'''),
md("""
Setiap baris = **satu pelanggan**. Kolom terakhir (`Churn`) adalah label yang akan
kita sembunyikan. Kolom `customerID` hanya kode unik, bukan sifat pelanggan.

Perhatikan sesuatu yang penting untuk unsupervised: **tidak ada kolom target yang
dipakai model.** Yang kita cari adalah struktur alami di dalam 19 kolom perilaku.
"""),
md("""
## 2. Tipe data
"""),
code('''ringkas = df.dtypes.astype(str).value_counts()
print("Ringkasan tipe data:")
print(ringkas.to_string())
print()
print("Kolom numerik :", df.select_dtypes(include=np.number).columns.tolist())
print()
print("Kolom teks    :", df.select_dtypes(include="str").columns.tolist())'''),
md("""
Hanya **4 kolom** yang benar-benar angka: `SeniorCitizen`, `tenure`,
`MonthlyCharges`, dan `TotalCharges` (yang terakhir masih teks — akan diperbaiki di
notebook 02). Sisanya 15 kolom teks.

Untuk clustering, teks tidak bisa dipakai menghitung jarak. Nanti kita pilih
sebagian kecil yang punya makna bisnis dan ubah ke angka secara terkontrol
(notebook 03), bukan meng-encode semuanya menjadi puluhan kolom 0/1.
"""),
md("""
## 3. Kualitas data
"""),
code('''print("Jumlah nilai kosong (NaN) per kolom:")
kosong = df.isna().sum()
print("  total:", int(kosong.sum()))
print()
print("Baris duplikat penuh :", int(df.duplicated().sum()))
print("customerID unik      :", df["customerID"].nunique(), "dari", len(df), "baris")'''),
code('''print("tipe TotalCharges:", df["TotalCharges"].dtype)
print("contoh 5 nilai  :", df["TotalCharges"].head().tolist())

blank = df["TotalCharges"].astype(str).str.strip() == ""
print("\\nTotalCharges yang kosong (isi spasi):", int(blank.sum()))
print("tenure dari baris tersebut:", sorted(df.loc[blank, "tenure"].unique().tolist()))
df.loc[blank, ["tenure", "MonthlyCharges", "TotalCharges"]].head()'''),
md("""
**Tiga masalah ditemukan:**

| # | Masalah | Dampak kalau dibiarkan |
|---|---|---|
| 1 | `TotalCharges` bertipe teks, 11 nilai kosong (spasi) | Error saat scaling / tidak bisa dihitung jaraknya |
| 2 | `customerID` unik untuk setiap baris | Tidak punya makna, hanya noise |
| 3 | `Churn` masih `Yes`/`No` | Tidak dipakai melatih, tapi perlu angka untuk validasi nanti |

Tidak ada NaN asli dan tidak ada duplikat. Cleaning-nya ringan. 11 baris kosong
semuanya `tenure = 0` — pelanggan baru yang belum pernah ditagih.
"""),
md("""
## 4. Label yang disembunyikan: seimbang atau tidak?
"""),
code('''print(df["Churn"].value_counts().to_string())
print()
print((df["Churn"].value_counts(normalize=True) * 100).round(2).to_string(), "%")'''),
code('''ax = sns.countplot(data=df, x="Churn", palette=["#4c72b0", "#dd8452"])
ax.set_title("Churn: label yang TIDAK dipakai untuk clustering")
ax.set_xlabel("")
ax.set_ylabel("jumlah pelanggan")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.show()'''),
md("""
**26,5% churn vs 73,5% bertahan.** Angka ini kita catat sebagai konteks, bukan
sebagai target. Di project supervised, ketidakseimbangan ini membuat accuracy
menipu. Di sini label tidak dipakai sama sekali, jadi imbalance bukan masalah
training — tapi nanti berguna untuk menilai apakah segmen kita punya nilai bisnis.

Cara kita memakai label nanti:

```
cluster dibentuk TANPA Churn  →  setelah jadi, cek churn rate tiap cluster
```

Kalau churn rate antar cluster berbeda jauh, berarti struktur yang ditemukan model
kebetulan sejalan dengan risiko bisnis. Itu **validasi tambahan**, bukan kebocoran
label, karena label tidak pernah masuk ke perhitungan jarak.
"""),
md("""
## 5. Statistik kolom numerik
"""),
code('''df[["SeniorCitizen", "tenure", "MonthlyCharges"]].describe().round(2)'''),
code('''tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Rentang dan skala:")
print(f"  tenure         : {df['tenure'].min()} - {df['tenure'].max()} bulan")
print(f"  MonthlyCharges : {df['MonthlyCharges'].min():.2f} - {df['MonthlyCharges'].max():.2f}")
print(f"  TotalCharges   : {tc.min():.2f} - {tc.max():.2f}")
print()
print("Simpangan baku:")
print(df[["tenure", "MonthlyCharges"]].std().round(2).to_string())
print(f"  TotalCharges   : {tc.std():.2f}")'''),
md("""
Perhatikan skalanya:

- `tenure` puluhan (0–72)
- `MonthlyCharges` puluhan (18–119)
- `TotalCharges` **ribuan** (0–8.685)

Kalau K-Means menghitung jarak apa adanya, `TotalCharges` akan mendominasi mutlak —
selisih 1.000 dolar terasa jauh lebih besar daripada selisih 12 bulan berlangganan,
padahal secara bisnis keduanya sama penting. Ini alasan utama **scaling wajib** di
notebook 03.
"""),
md("""
## 6. Isi kolom teks yang paling relevan
"""),
code('''for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]:
    print(f"{c} ({df[c].nunique()} nilai):")
    for nilai, jumlah in df[c].value_counts().items():
        print(f"   {nilai:30s} {jumlah:,}")
    print()'''),
md("""
Beberapa kolom teks punya nilai **`"No internet service"`** selain `"No"`. Keduanya
berarti tidak punya layanan tersebut. Untuk hitungan "jumlah layanan aktif" nanti,
keduanya sama-sama bukan `"Yes"` — jadi tidak perlu digabung.

Kolom yang paling menarik untuk clustering:

- `Contract` → menunjukkan tingkat komitmen (bulanan / 1 tahun / 2 tahun)
- `InternetService` → menjelaskan kenapa tagihan bisa tinggi
- `PaymentMethod` → sering menjadi penanda kebiasaan pelanggan

Tapi kita belum memasukkannya sekarang. Notebook 03 akan memilih fitur dengan
alasan tertulis, karena **memasukkan semua kolom justru membuat clustering kacau**.
"""),
md("""
## 7. Ringkasan notebook 01

| Fakta | Nilai |
|---|---|
| Bentuk data | 7.043 pelanggan × 21 kolom |
| Kolom numerik asli | 4 (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) |
| Kolom teks | 15 (tanpa `customerID` dan `Churn`) |
| Nilai kosong asli | 0 |
| `TotalCharges` bermasalah | 11 baris berisi spasi, semuanya `tenure = 0` |
| Duplikat | 0 |
| Churn (hanya untuk validasi nanti) | 1.869 (26,54%) |
| Tenure | 0–72 bulan, median 29 |
| Tagihan bulanan | $18,25–$118,75, median $70,35 |
| Skala fitur | sangat berbeda → wajib standardisasi |

**Yang belum terjawab:** kelompok apa yang sebenarnya ada di data ini? Notebook 02
merapikan data, notebook 03 memilih fitur, notebook 04 melihat sebarannya, notebook
05 membentuk segmennya.
"""),
])

# ---------------------------------------------------------------- 02
n02 = nb([
md("""
# 02 — Data Cleaning

**Kenapa notebook ini ada?** Notebook 01 menemukan tiga masalah. Notebook ini
memperbaikinya satu per satu, dengan alasan tertulis. Prinsipnya sama dengan project
supervised: **cleaning hanya memperbaiki yang salah, bukan membuat data jadi
"cantik"**. Setiap baris yang dibuang atau diisi harus bisa dipertanggungjawabkan.
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''

RAW = BASE / "data" / "raw" / "telco_churn.csv"
CLEAN = BASE / "data" / "clean" / "churn_clean.csv"
CLEAN.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)
print("data mentah:", df.shape)'''),
md("""
## 1. Masalah #1 — `TotalCharges` teks dengan 11 nilai kosong

Konversi paksa ke angka dengan `errors="coerce"`. Nilai yang tidak bisa dibaca akan
menjadi `NaN`, sehingga kita bisa melihat persis berapa yang rusak dan siapa mereka.
"""),
code('''df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("jumlah NaN setelah konversi:", int(df["TotalCharges"].isna().sum()))
print()
print("Profil 11 baris tersebut:")
df[df["TotalCharges"].isna()][["tenure", "MonthlyCharges", "TotalCharges", "Contract"]].head(11)'''),
md("""
**Keputusan: isi dengan 0, bukan median.**

11 baris itu semuanya `tenure = 0` — pelanggan baru yang belum pernah ditagih.
Total yang pernah dibayar memang **nol**. Mengisi median akan menciptakan pelanggan
"baru" yang tiba-tiba punya riwayat pembayaran ribuan dolar. Itu data palsu, dan
justru akan menggeser posisi mereka di ruang cluster.

Membuang 11 baris juga sah, tapi kita kehilangan pelanggan paling baru — kelompok
yang nanti terbukti paling berisiko churn.
"""),
code('''df["TotalCharges"] = df["TotalCharges"].fillna(0)
print("NaN tersisa     :", int(df["TotalCharges"].isna().sum()))
print("nilai minimum   :", df["TotalCharges"].min())'''),
md("""
## 2. Masalah #2 — `customerID` bukan fitur

`customerID` unik untuk 7.043 baris. Kalau dipakai menghitung jarak, tidak ada dua
pelanggan yang mirip — semuanya "berbeda". Clustering akan gagal total.
"""),
code('''print("sebelum drop:", df.shape)
df = df.drop(columns=["customerID"])
print("sesudah drop:", df.shape)'''),
md("""
## 3. Masalah #3 — label masih teks

`Yes` → 1, `No` → 0. Kolom ini **tidak dipakai untuk membentuk cluster**, hanya
disimpan untuk validasi di notebook 05–06.
"""),
code('''df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print(df["Churn"].value_counts().to_string())
print()
print("proporsi churn: {:.2%}".format(df["Churn"].mean()))'''),
md("""
## 4. Efek samping: 22 duplikat muncul setelah `customerID` dibuang

Sebelum `customerID` dibuang tidak ada duplikat. Setelah dibuang, muncul 22 baris
identik — karena dua pelanggan **berbeda** bisa punya profil yang sama persis.
Ini konsekuensi wajar, bukan data rusak.

Untuk clustering, duplikat **tidak merusak** apa pun: dua pelanggan identik memang
seharusnya masuk cluster yang sama. Tidak ada data uji yang bisa "bocor" karena
memang tidak ada pembagian data uji di unsupervised.
"""),
code('''duplikat = df[df.duplicated(keep=False)]
print("jumlah baris duplikat:", int(df.duplicated().sum()))
print("baris yang terlibat  :", len(duplikat))
print()
print(duplikat.sort_values(["tenure", "MonthlyCharges"]).head(6)
      [["gender", "tenure", "Contract", "MonthlyCharges", "Churn"]].to_string())'''),
code('''kelompok = df.groupby(list(df.columns), dropna=False)["Churn"].nunique()
print("kelompok duplikat dengan target berbeda:", int((kelompok > 1).sum()))'''),
md("""
**Keputusan: duplikat dibiarkan.** Itu 22 pelanggan sungguhan dengan profil identik.
Membuangnya berarti menghapus pelanggan nyata dari analisis segmentasi. Target
mereka juga seragam, jadi tidak ada kontradiksi.
"""),
md("""
## 5. Verifikasi hasil cleaning
"""),
code('''assert df.isna().sum().sum() == 0, "masih ada nilai kosong"
assert "customerID" not in df.columns, "customerID belum dibuang"
assert set(df["Churn"].unique()) == {0, 1}, "label bukan 0/1"
assert pd.api.types.is_numeric_dtype(df["TotalCharges"]), "TotalCharges masih teks"
assert len(df) == 7043, "jumlah baris berubah — ada data yang hilang"
print("semua pemeriksaan lulus")
print("bentuk akhir:", df.shape)'''),
md("""
## 6. Simpan hasil cleaning

`data/clean/churn_clean.csv` menjadi satu-satunya sumber untuk notebook berikutnya.
Notebook 03 ke atas tidak boleh membaca data mentah.
"""),
code('''df.to_csv(CLEAN, index=False)
print("disimpan ke:", CLEAN)
print("ukuran:", round(CLEAN.stat().st_size / 1024, 1), "KB")'''),
md("""
## 7. Sebelum vs sesudah

| Aspek | Sebelum | Sesudah |
|---|---|---|
| Bentuk | 7.043 × 21 | 7.043 × 20 |
| `TotalCharges` | teks, 11 kosong | angka, 0 kosong |
| `customerID` | ada | dibuang |
| `Churn` | `Yes`/`No` | `1`/`0` (hanya untuk validasi) |
| Duplikat | 0 | 22 (sengaja dibiarkan) |
| Baris hilang | — | **0** |

**Tidak ada satu baris pun yang hilang.** Cleaning memperbaiki tipe data dan membuang
kolom yang salah, bukan memangkas data.
"""),
])

# ---------------------------------------------------------------- 03
n03 = nb([
md("""
# 03 — Feature Engineering

**Kenapa notebook ini ada?** Clustering mengelompokkan data berdasarkan **jarak**.
Jarak hanya masuk akal kalau fitur yang dipakai sudah dipilih dengan sengaja dan
skalanya sebanding. Notebook ini melakukan tiga hal:

1. Memilih fitur yang mewakili perilaku pelanggan
2. Mengubah teks terpilih menjadi angka secara terkontrol
3. Menyamakan skala dengan `StandardScaler`

Ini bagian yang paling menentukan hasil clustering. Model K-Means tidak bisa
"menjelaskan" fitur mana yang penting; **kita** yang menentukan lewat pilihan fitur.
"""),
md("""
## 0. Persiapan
"""),
code(SETUP + '''
import joblib

CLEAN = BASE / "data" / "clean" / "churn_clean.csv"
FEAT = BASE / "data" / "clean" / "churn_features.joblib"

df = pd.read_csv(CLEAN)
print("data bersih:", df.shape)'''),
md("""
## 1. Memilih fitur — dan menjelaskan yang dibuang

Prinsip: **sedikit fitur yang bermakna lebih baik daripada banyak fitur yang ramai.**
K-Means menghitung jarak di semua dimensi; setiap fitur yang tidak relevan
menambah "kebisingan" yang membuat jarak makin tidak bermakna (*curse of
dimensionality*).

| Fitur | Dipakai? | Alasan |
|---|---|---|
| `tenure` | ya | lama berlangganan = kedewasaan hubungan |
| `MonthlyCharges` | ya | besar pengeluaran per bulan |
| `TotalCharges` | ya | nilai total yang sudah dibayar (gambaran nilai pelanggan) |
| `Contract` | ya (ordinal) | tingkat komitmen: bulanan → 1 tahun → 2 tahun |
| jumlah layanan aktif | ya (dibuat) | seberapa "terikat" pelanggan pada produk |
| `Churn` | **tidak** | ini label, dipakai hanya setelah cluster terbentuk |
| `customerID` | tidak | sudah dibuang, hanya kode |
| `gender`, `Partner`, `Dependents` | tidak | informasi demografis, bukan perilaku berlangganan |
| 12 kolom layanan satu per satu | tidak | terlalu banyak kolom 0/1; diringkas jadi `num_services` |
| `PaymentMethod`, `PaperlessBilling` | tidak | berguna untuk menjelaskan segmen, tapi terlalu bising untuk jarak |

Keputusan penting: **kolom kategori tidak di-one-hot semua.** Kalau 15 kolom teks
di-one-hot, kita mendapat ~40 kolom 0/1. Jarak jadi didominasi kombinasi kategori,
dan segmen yang terbentuk hanya mencerminkan "punya layanan X atau tidak", bukan
profil pelanggan secara utuh. Kita merangkum layanan menjadi satu angka dan
mempertahankan `Contract` sebagai ordinal karena urutannya nyata.
"""),
md("""
## 2. Membuat fitur turunan
"""),
code('''# jumlah layanan aktif: hitung kolom layanan yang bernilai "Yes"
kolom_layanan = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
df["num_services"] = (df[kolom_layanan] == "Yes").sum(axis=1)

# kontrak sebagai ordinal: urutannya memang bermakna (komitmen makin panjang)
df["Contract_ord"] = df["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})

print(df["num_services"].value_counts().sort_index().to_string())
print()
print(df.groupby("Contract")["Contract_ord"].first().to_string())'''),
md("""
`num_services` masuk akal secara bisnis: pelanggan dengan 6 layanan aktif jauh lebih
"terikat" daripada pelanggan yang hanya punya telepon. `Contract_ord` memakai urutan
0–1–2 karena memang ada tingkatan komitmen — berbeda dengan `gender` atau
`PaymentMethod` yang urutannya tidak bermakna.
"""),
code('''FITUR = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "Contract_ord"]
X = df[FITUR].copy()
y = df["Churn"].copy()   # disisihkan, TIDAK dipakai membentuk cluster

print("matriks fitur:", X.shape)
print("label disisihkan:", y.shape, "| churn rate:", f"{y.mean():.2%}")
X.describe().round(2)'''),
md("""
## 3. Cek korelasi — sadari fitur yang saling tumpang tindih
"""),
code('''korelasi = X.corr().round(2)
korelasi'''),
code('''fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(korelasi, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, linewidths=0.5, ax=ax)
ax.set_title("Korelasi antar fitur clustering")
plt.tight_layout()
plt.show()'''),
md("""
`TotalCharges` berkorelasi kuat dengan `tenure` (0,83) dan cukup kuat dengan
`MonthlyCharges` (0,65). Ini wajar: total = kira-kira lama berlangganan × tagihan
bulanan.

**Keputusan: tetap dipakai, dengan catatan jujur.**

- Membuang `TotalCharges` menghilangkan informasi nilai pelanggan yang berguna.
- Membiarkannya membuat `tenure` mendapat "bobot ganda" di perhitungan jarak.
- K-Means bukan regresi, jadi multikolinearitas tidak membuat model tidak stabil —
  efeknya hanya pada penekanan jarak.

Kita mengujinya nanti di notebook 05: cluster dengan 4 fitur (tanpa `TotalCharges`)
dibandingkan dengan 5 fitur. Kalau hasilnya hampir sama, berarti kesimpulan kita
tidak bergantung pada fitur yang tumpang tindih itu.
"""),
md("""
## 4. Scaling — menyamakan skala

`StandardScaler` mengubah setiap fitur menjadi rata-rata 0 dan simpangan baku 1.
Ini **wajib** untuk K-Means karena jarak bersifat sensitif terhadap satuan.

Berbeda dengan project supervised, di sini **tidak ada pembagian train/test** dan
tidak ada data leakage, karena tidak ada label yang dipelajari. Semua pelanggan
memang harus ikut membentuk segmen. Yang tetap kita simpan adalah objek `scaler`,
supaya pelanggan baru di dashboard bisa dipetakan ke ruang yang sama.
"""),
code('''from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(X), columns=FITUR, index=X.index
)

print("sebelum scaling:")
print(X.head(3).round(2).to_string())
print()
print("sesudah scaling:")
print(X_scaled.head(3).round(2).to_string())
print()
print("rata-rata setelah scaling:", X_scaled.mean().round(3).tolist())
print("simpangan baku          :", X_scaled.std(ddof=0).round(3).tolist())'''),
md("""
Sekarang semua fitur berada di skala yang sebanding. Selisih 1 unit berarti
"1 simpangan baku", bukan "1 dolar" atau "1 bulan". Inilah yang membuat jarak adil.
"""),
md("""
## 5. Simpan artefak

Satu file `.joblib` berisi matriks mentah, matriks ter-scaling, daftar fitur, dan
scaler. Notebook 05 dan dashboard tidak perlu mengulang langkah ini.
"""),
code('''FEAT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({
    "features": FITUR,
    "X_raw": X,
    "X_scaled": X_scaled,
    "scaler": scaler,
    "y": y,
}, FEAT)

print("disimpan ke:", FEAT)
print("ukuran:", round(FEAT.stat().st_size / 1024, 1), "KB")'''),
md("""
## 6. Ringkasan notebook 03

| Aspek | Hasil |
|---|---|
| Fitur cluster | 5: `tenure`, `MonthlyCharges`, `TotalCharges`, `num_services`, `Contract_ord` |
| Fitur turunan | `num_services` (0–8), `Contract_ord` (0–2) |
| Fitur dibuang | `Churn`, `customerID`, demografi, kategori mentah |
| Scaling | `StandardScaler`, semua fitur |
| Baris | 7.043 (tidak ada yang hilang) |
| Artefak | `data/clean/churn_features.joblib` |

**Pertanyaan berikutnya:** dengan 5 fitur ini, berapa kelompok yang paling masuk
akal? Itu tugas notebook 04 (melihat sebaran) dan notebook 05 (menentukan `k`).
"""),
])

for name, notebook in [("01_data_understanding.ipynb", n01),
                       ("02_data_cleaning.ipynb", n02),
                       ("03_feature_engineering.ipynb", n03)]:
    NB.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NB / name)
    print("dibuat:", NB / name)

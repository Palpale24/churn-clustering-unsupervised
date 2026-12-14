# Churn Telco — Segmentasi Pelanggan (Machine Learning Unsupervised)

https://churn-clustering-unsupervised-dhaval.streamlit.app/

Project ini memakai dataset **yang sama** dengan project supervised: Telco Customer
Churn, 7.043 pelanggan, 21 kolom. Bedanya ada di pertanyaannya.

| | Supervised (`01_SUPERVISED/07_project-churn`) | Unsupervised (project ini) |
|---|---|---|
| Pertanyaan | "Apakah pelanggan ini akan churn?" | "Ada tipe pelanggan seperti apa di data ini?" |
| Label `Churn` | dipakai melatih | **disembunyikan** saat membentuk cluster |
| Output | skor risiko per orang | 4 segmen + karakter & strategi |
| Evaluasi | recall, precision, ROC-AUC | silhouette, elbow, churn rate per segmen |

Kalimat inti project: **model supervised menjawab "siapa yang akan pergi";
segmentasi menjawab "pelanggan seperti apa yang kita miliki".**

## Hasil utama

K-Means dengan **k = 4** menemukan empat segmen:

| Segmen | Pelanggan | Churn rate | Ciri utama |
|---|---|---|---|
| **Premium Setia** | 1.701 (24,2%) | 11,7% | Lama 62 bln, tagihan $93, 6 layanan, kontrak 1–2 tahun |
| **Baru Rentan** | 2.063 (29,3%) | **37,4%** | Baru 9 bln, tagihan $44, 1,5 layanan, 90,5% bulanan |
| **Hemat Setia** | 1.155 (16,4%) | **2,1%** | Lama 47 bln, tagihan $28, paket dasar, 99,6% kontrak panjang |
| **Boros Bulanan** | 2.124 (30,2%) | **41,1%** | 24 bln, tagihan $83, 4 layanan, 84,2% bulanan, 71,6% fiber |

**Temuan paling kuat:** dua segmen berisiko (Baru Rentan + Boros Bulanan) adalah
**59,4% pelanggan** tetapi menyumbang **88,1% dari seluruh churn**. Tanpa pernah
melihat label, model menemukan kelompok dengan churn rate 2,1%–41,1% — selisih
hampir 20 kali.

Tiga insight utama:

1. **Churn tidak merata.** 59,4% pelanggan menyumbang 88,1% churn → retensi bisa
   difokuskan.
2. **Mahal bukan masalah; mahal tanpa ikatan yang masalah.** Premium Setia ($93,
   churn 11,7%) vs Boros Bulanan ($83, churn 41,1%) — bedanya kontrak.
3. **Pelanggan hemat bisa sangat setia.** Hemat Setia ($28, churn 2,1%) membuktikan
   nilai pelanggan bukan hanya besar tagihan.

## Alur pengerjaan

| # | Notebook | Isi |
|---|---|---|
| 1 | `notebooks/01_data_understanding.ipynb` | Bentuk data, tipe kolom, kualitas data, label yang disembunyikan, skala fitur |
| 2 | `notebooks/02_data_cleaning.ipynb` | `TotalCharges` → angka (isi 0), buang `customerID`, label → 0/1, 22 duplikat dijelaskan |
| 3 | `notebooks/03_feature_engineering.ipynb` | Pilih 5 fitur, buat `num_services` & `Contract_ord`, scaling, simpan artefak |
| 4 | `notebooks/04_eda_clustering.ipynb` | Sebaran fitur, korelasi, struktur alami, konteks kategori |
| 5 | `notebooks/05_clustering.ipynb` | Elbow + silhouette, bandingkan K-Means/Agglomerative/DBSCAN, stabilitas, PCA, validasi churn |
| 6 | `notebooks/06_profiling_segmen.ipynb` | Profil & nama segmen, komposisi kategori, peta risiko, rekomendasi |
| 7 | `app/app.py` + `app/charts.py` | Dashboard Streamlit: 5 tab (ringkasan, profil, cari segmen, metode, data) |

## Struktur

```
project churn clustering/
├── data/
│   ├── raw/telco_churn.csv                     # data asli (read-only)
│   └── clean/
│       ├── churn_clean.csv                     # output notebook 02
│       ├── churn_features.joblib               # output notebook 03 (X, scaling, scaler, y)
│       └── churn_segmented.csv                 # output notebook 05-06 (data + segmen)
├── models/
│   └── churn_segments.joblib                   # model + metrik + profil + nama + rekomendasi
├── notebooks/                                  # 6 notebook berurutan, sudah dieksekusi
│   └── html/                                   # ekspor HTML untuk dibaca tanpa Jupyter
├── app/app.py                                  # dashboard (hanya baca artefak)
├── build/                                      # generator notebook + metrics.json
├── docs/plan.md                                # keputusan & catatan verifikasi
├── .streamlit/config.toml
├── run_dashboard.bat                           # klik dua kali untuk buka dashboard
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
# 1. Pastikan Python 3.13 dengan library terpasang
python -c "import pandas, sklearn, streamlit; print('siap')"

# 2. Jalankan notebook 01 → 06 berurutan dari folder notebooks/
#    Notebook 03 membuat churn_features.joblib
#    Notebook 05 membuat churn_segments.joblib
#    Notebook 06 menambahkan nama segmen & rekomendasi

# 3. Dashboard (opsional), dari folder root project
streamlit run app/app.py

# Atau klik dua kali run_dashboard.bat (Windows)
# Config memakai headless = true (syarat deploy); run_dashboard.bat membuka
# browser sendiri setelah 5 detik. Tanpa .bat: buka http://localhost:8501
```

Dashboard membaca `models/churn_segments.joblib`. Kalau nama segmen belum ada,
jalankan notebook 06 lebih dulu.

Isi dashboard, berurutan sesuai alur berpikir audiens non-teknis:

| Tab | Isi |
|---|---|
| **Ringkasan** | 4 kartu segmen, peta risiko (porsi pelanggan × churn rate), churn rate + selang kepercayaan, churn dalam jumlah orang vs jumlah uang, tabel lift |
| **Profil Segmen** | heatmap 5 fitur (z-score, anotasi nilai asli), boxplot tenure & tagihan, komposisi kontrak/internet/pembayaran |
| **Cari Segmen** | form profil, posisi pelanggan di peta PCA, jarak ke 4 pusat segmen + peringatan bila profil di luar pengalaman data |
| **Metode** | elbow + silhouette (kenapa k=4, bukan k=2), uji stabilitas antar seed, daftar keterbatasan |
| **Data** | grid data + unduh CSV |

Semua grafik dibuat di `app/charts.py` (tanpa Streamlit) supaya bisa dirender
dan diuji terpisah. Grafik memakai **Plotly**, jadi bisa di-hover (angka detail),
di-zoom, dan difilter dengan klik legenda — tanpa menjalankan ulang model.

## Keputusan penting (kenapa begitu)

- **Label `Churn` tidak dipakai membentuk cluster.** Ia dibaca hanya setelah segmen
  jadi, untuk validasi. Ini yang membedakan project ini dari supervised.
- **`k = 4`, walaupun silhouette `k = 2` lebih tinggi (0,417 vs 0,371).** `k = 2`
  hanya memisahkan pelanggan lama vs baru; dua kelompok berisiko dengan kebutuhan
  berbeda (baru & hemat vs mapan & boros) malah digabung. Elbow paling jelas di 4,
  dan silhouette 0,371 masih tergolong struktur wajar.
- **Hanya 5 fitur, bukan one-hot semua kategori.** Kalau 15 kolom teks di-one-hot,
  jarak didominasi puluhan kolom 0/1 dan segmen hanya mencerminkan "punya layanan X".
  Layanan diringkas jadi `num_services`; `Contract` dijadikan ordinal karena
  urutannya nyata.
- **Tidak ada train/test split.** Tidak ada label yang dipelajari, jadi tidak ada
  data leakage. Semua pelanggan memang harus ikut membentuk segmen.
- **`StandardScaler` wajib.** `TotalCharges` punya simpangan baku 2.269, sementara
  `Contract_ord` 0,8. Tanpa scaling, jarak hampir seluruhnya ditentukan total tagihan.
- **K-Means, bukan DBSCAN.** Data tersebar merata; DBSCAN menandai 4–329 pelanggan
  sebagai noise dan silhouette-nya lebih rendah (0,21–0,27).
- **`TotalCharges` dipertahankan meski berkorelasi dengan `tenure` (0,83).** Diuji
  ulang tanpa fitur itu: ARI 0,83 → hasil tidak rapuh, jadi informasi nilai pelanggan
  tetap dipakai.
- **Duplikat dibiarkan (22 baris).** Itu pelanggan berbeda dengan profil identik.
  Untuk clustering, duplikat justru seharusnya masuk segmen yang sama.
- **`TotalCharges` kosong diisi 0, bukan median.** 11 baris itu semuanya `tenure = 0`
  (belum pernah ditagih).

## Kenapa unsupervised kalau labelnya sudah ada?

Karena tujuannya berbeda. Label churn menjawab "siapa yang berisiko", tapi tidak
menjawab "kelompok pelanggan seperti apa yang kita punya". Segmentasi berguna ketika
kita perlu merancang **satu strategi untuk satu tipe pelanggan**, bukan satu intervensi
per orang.

Cara memakai keduanya:

1. Segmentasi (project ini) → tentukan **tipe** pelanggan dan strategi per tipe.
2. Model supervised → beri **skor risiko** per individu di dalam tipe tersebut.
3. Gabungkan: prioritas = segmen berisiko tinggi × skor churn tinggi.

## Keterbatasan

- **Deskriptif, bukan prediktif.** Tidak ada akurasi karena tidak ada prediksi individu.
- **ARI terhadap label hanya 0,017.** Cluster tidak meniru label churn per orang;
  nilainya ada pada perbedaan churn **antar kelompok**.
- **K-Means punya asumsi** cluster bulat dan berukuran mirip.
- **Pilihan fitur subjektif.** Demografi dan metode bayar sengaja tidak masuk jarak.
- **`k` ditentukan manusia**, dengan bantuan elbow & silhouette.
- **Validasi churn bersifat post-hoc** — korelasi, bukan sebab-akibat. Tidak ada A/B test.
- **Satu perusahaan, satu periode.** Belum tentu berlaku di provider lain.
- **Tidak ada data kompetitor atau alasan pelanggan berhenti.**

## Verifikasi

1. Notebook 01–06 dieksekusi berurutan dengan `jupyter nbconvert --execute`, tanpa error.
2. Assert kunci lulus: tidak ada NaN, `customerID` dibuang, label 0/1, 7.043 baris utuh.
3. Artefak dapat dimuat ulang: `churn_features.joblib`, `churn_segments.joblib` berisi
   model, scaler, PCA, metrik, profil, nama, dan rekomendasi.
4. Stabilitas cluster diuji dengan 4 random seed (ARI 0,997–1,000).
5. Dashboard diuji headless dengan `streamlit.testing.v1.AppTest`: 5 tab tampil,
   0 exception, tombol "Cari segmen" bekerja (termasuk kasus input di luar
   jangkauan data yang memunculkan peringatan).
6. Ekspor HTML tersedia di `notebooks/html/` untuk dibaca tanpa Jupyter.

## Teknologi

pandas 3 · numpy · matplotlib · seaborn (notebook) · scikit-learn (K-Means, PCA,
metrik) · joblib (artefak) · **streamlit** (dashboard) · **plotly** (grafik
interaktif)

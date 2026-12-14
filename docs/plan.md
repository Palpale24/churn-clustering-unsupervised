# Plan: Mini Project Machine Learning Unsupervised — Segmentasi Churn Telco

Dokumen ini menyimpan konteks, keputusan, dan catatan verifikasi.
Status: **selesai dikerjakan dan diverifikasi**.

## Konteks

Tugas lanjutan setelah project supervised churn. User meminta project unsupervised
dengan **dataset yang sama** (Telco Customer Churn) dan cara pengerjaan yang sama
seperti project supervised: folder `raw`/`clean`, notebook berurutan, README dengan
bagian "Keputusan penting" dan "Keterbatasan", serta dashboard sebagai artefak
pendukung.

Perbedaan mendasar yang disepakati:

1. Label `Churn` **tidak dipakai** membentuk cluster, hanya untuk validasi setelahnya.
2. Output berupa **segmen pelanggan**, bukan skor per individu.
3. Evaluasi memakai **silhouette, elbow, dan churn rate per segmen** — bukan recall.

## Strategi

```
pahami data  ->  pilih fitur perilaku  ->  cari k  ->  bentuk cluster
->  profil & beri nama  ->  validasi dengan label (post-hoc)  ->  rekomendasi
```

Prinsip yang dipegang: **segmentasi harus bisa ditindaklanjuti**, bukan hanya
menghasilkan angka silhouette yang bagus. Karena itu pemilihan `k` dan fitur
mempertimbangkan makna bisnis, dan setiap keputusan ditulis alasannya.

## Struktur akhir

```
project churn clustering/
├── data/raw/telco_churn.csv
├── data/clean/{churn_clean.csv, churn_features.joblib, churn_segmented.csv}
├── models/churn_segments.joblib
├── notebooks/01..06 (sudah dieksekusi) + notebooks/html/
├── app/app.py + .streamlit/config.toml
├── run_dashboard.bat
├── build/{gen_part1.py, gen_part2.py, gen_part3.py, metrics.json}
├── docs/plan.md
├── README.md
└── requirements.txt
```

## Keputusan teknis

| Keputusan | Alasan |
|---|---|
| 5 fitur: `tenure`, `MonthlyCharges`, `TotalCharges`, `num_services`, `Contract_ord` | Mewakili nilai, loyalitas, dan keterikatan; menghindari puluhan kolom one-hot |
| `num_services` = jumlah layanan bernilai `Yes` | Merangkum 8 kolom layanan jadi satu angka yang bermakna |
| `Contract` ordinal 0/1/2 | Urutan komitmen nyata, berbeda dengan kategori nominal |
| `StandardScaler` di semua fitur | Skala berbeda jauh (`TotalCharges` std 2.269 vs `Contract_ord` 0,8) |
| Tanpa train/test split | Tidak ada label yang dipelajari; semua pelanggan membentuk segmen |
| K-Means `n_init=10`, `random_state=42` | Reproducible dan stabil |
| `k=4` | Elbow paling jelas; silhouette masih wajar; cukup beragam untuk strategi berbeda |
| Label hanya untuk validasi | Menjaga integritas unsupervised; mencegah klaim "prediksi" |
| PCA hanya untuk visualisasi | Clustering tetap di 5 dimensi agar tidak kehilangan struktur |

## Temuan yang mengubah rencana

**1. Silhouette dan elbow tidak sepakat.**
Silhouette tertinggi di `k=2` (0,417), sedangkan elbow paling jelas di `k=4`.
Setelah diperiksa, `k=2` hanya memisahkan pelanggan lama vs baru dan menggabungkan
dua kelompok berisiko yang butuh strategi berbeda. Keputusan: **`k=4`**, dengan
alasan bisnis ditulis eksplisit di notebook 05 dan README.

**2. DBSCAN tidak cocok.**
Dengan `eps` 0,5–0,9, DBSCAN menghasilkan 3–4 cluster tetapi menandai 4–329 pelanggan
sebagai noise, dengan silhouette 0,21–0,27. Data tersebar merata, tidak ada "pulau"
kepadatan yang tegas. K-Means tetap pilihan terbaik (0,371, tanpa noise).

**3. `TotalCharges` tumpang tindih dengan `tenure`.**
Korelasi 0,83. Diuji ulang dengan 4 fitur (tanpa `TotalCharges`): ARI 0,83 dan churn
rate per segmen tetap terpisah jauh. Hasil tidak rapuh; fitur tetap dipakai karena
informasi nilai pelanggan berguna untuk penamaan.

**4. Validasi label memberi hasil yang kuat, tapi ARI rendah.**
Churn rate per segmen 2,1%–41,1%, dan dua segmen menyumbang 88,1% churn. Namun ARI
terhadap label hanya 0,017. Ini bukan kontradiksi: ARI mengukur kesamaan pembagian
**per individu**, sedangkan nilai segmentasi ada pada perbedaan risiko **antar
kelompok**. Nuansa ini ditulis di notebook 05 dan 06 agar tidak salah klaim.

## Bug yang ditemukan & diperbaiki saat verifikasi

**Bug:** notebook 06 gagal dengan `KeyError: ['MonthlyCharges', 'TotalCharges',
'num_services', 'Contract_ord'] not in index` di sel heatmap.

**Akar masalah:** tabel `profil` dibuat dengan nama kolom pendek (`monthly`, `total`,
`layanan`, `kontrak`), lalu kode heatmap mencoba memakai daftar `FITUR` dengan nama
asli.

**Perbaikan:** kolom profil di-`rename` ke nama fitur asli sebelum dikurangi rata-rata
dan dibagi simpangan baku. Notebook 06 dijalankan ulang sampai selesai.

## Angka kunci (untuk reproduksi)

| Metrik | Nilai |
|---|---|
| Baris × kolom | 7.043 × 21 |
| Churn (hanya validasi) | 1.869 (26,54%) |
| Fitur cluster | 5 |
| `k` | 4 |
| Silhouette | 0,371 |
| Davies–Bouldin | 0,924 |
| Calinski–Harabasz | 6.085,9 |
| Stabilitas antar seed (ARI) | 0,997–1,000 |
| PCA 2 komponen | 89,9% variasi |
| ARI cluster vs churn | 0,017 |
| ARI 5 fitur vs 4 fitur | 0,830 |
| Premium Setia | 1.701 · churn 11,7% |
| Baru Rentan | 2.063 · churn 37,4% |
| Hemat Setia | 1.155 · churn 2,1% |
| Boros Bulanan | 2.124 · churn 41,1% |
| Segmen berisiko (1+3) | 59,4% pelanggan · 88,1% churn |

## Verifikasi (sudah dijalankan)

1. Notebook 01–06 dieksekusi berurutan dengan `jupyter nbconvert --execute`,
   **tanpa error**, seluruh grafik tersimpan di dalam notebook.
2. Assert kunci lulus: tidak ada NaN, `customerID` tidak ada, label 0/1,
   `TotalCharges` numerik, jumlah baris tetap 7.043.
3. Artefak dapat dimuat ulang: `churn_features.joblib` (5 fitur, 7.043 baris) dan
   `churn_segments.joblib` (model, scaler, PCA, metrik, profil, nama, rekomendasi).
4. Stabilitas cluster diuji dengan seed 1, 7, 123, 2024 (ARI 0,997–1,000).
5. Dashboard diuji headless dengan `streamlit.testing.v1.AppTest`: 3 tab tampil,
   0 exception, tombol "Cari segmen" bekerja.
6. Ekspor HTML dibuat untuk semua notebook di `notebooks/html/`.

## Perombakan dashboard (14 Des 2026)

Dashboard awal hanya punya 3 grafik, semuanya di tab kedua. Tiga masalah utama
yang diperbaiki:

1. **Tidak ada bukti "kenapa segmen ini berbeda".** Heatmap profil fitur
   (z-score + nilai asli) dan boxplot tenure/tagihan dipindah dari notebook 06
   ke dashboard, plus komposisi kontrak/internet/pembayaran.
2. **Urutan tab salah untuk audiens non-teknis.** Form interaktif muncul
   pertama, insight tersembunyi di tab kedua. Sekarang: Ringkasan → Profil →
   Cari Segmen → Metode → Data.
3. **Beberapa elemen menyesatkan.** `st.progress(churn_rate/0,5)` diganti kartu
   metrik; grouped bar "porsi pelanggan vs porsi churn" diganti peta risiko
   (bubble) + kolom lift; angka hardcoded ("2 dari 4", "59,4%/88,1%") diganti
   hitungan runtime dari `bundle["validasi"]`.

Tambahan: MRR berisiko per segmen ($139.131/bulan, 55,2% di Boros Bulanan),
jarak profil ke pusat segmen + peringatan bila di luar jangkauan data
(persentil 95 = 1,84), selang kepercayaan 95% pada churn rate, bukti pemilihan
k (elbow + silhouette + stabilitas antar seed), dan daftar keterbatasan.

Semua grafik dipindah ke `app/charts.py` (tanpa import streamlit) supaya bisa
dirender ke PNG dan diperiksa terpisah dari server. Angka memakai format
Indonesia; label sumbu diberi `automargin` agar tidak terpotong.

**Migrasi ke Plotly (14 Des 2026).** Semua grafik kini interaktif: hover berisi
angka lengkap, klik legenda menyembunyikan segmen, dan area bisa di-zoom. Dua
tambahan dari interaktivitas: tombol "ukuran lingkaran" di peta risiko (jumlah
churner vs porsi nilai tagihan) dan selectbox fitur pada boxplot. Ukuran bubble
memakai akar kuadrat — versi awal membuat segmen 55% nilai jadi lingkaran yang
menutupi seluruh plot. Nama segmen dipindah ke luar lingkaran karena dua segmen
berisiko memang berpusat berdekatan dan saling menimpa.

Verifikasi: `AppTest` 0 exception (termasuk klik tombol dan input ekstrem
tenure 0 / $130 / 8 layanan yang memunculkan peringatan "tidak mirip segmen
mana pun"), 11 grafik dirender ke PNG dan diperiksa manual, server headless
kembali `healthz 200`.

## Opsi lanjutan (belum dikerjakan)
- [ ] Bandingkan dengan Gaussian Mixture Model (soft clustering, probabilitas segmen)
- [ ] Uji stabilitas pada potongan data per tahun
- [ ] Tambahkan analisis nilai pelanggan (CLV) per segmen
- [ ] Gabungkan skor supervised + segmen menjadi prioritas retensi
- [ ] Deploy dashboard ke Streamlit Community Cloud untuk portofolio

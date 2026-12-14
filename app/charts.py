"""
Pembuat grafik dashboard segmentasi churn.

Sengaja dipisah dari app.py dan tanpa import streamlit supaya setiap grafik
bisa dirender/diuji sendiri (mis. ekspor PNG saat QA) tanpa menjalankan server.

Aturan yang dipakai di semua grafik:
- urutan segmen selalu sama (urut = risiko menurun) dan warna segmen konsisten
- bar horizontal untuk kategori bernama panjang (label tidak perlu diputar)
- layout="constrained" supaya label tidak terpotong
- angka memakai format Indonesia: ribuan "." dan desimal ","
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ABU = "#6b7280"
ABU_MUDA = "#cbd0d6"
TINTA = "#1f2937"

# Warna kategori untuk grafik komposisi (Okabe-Ito, aman untuk buta warna).
WARNA_KATEGORI = {
    "Contract": {
        "Month-to-month": "#D55E00",
        "One year": "#E69F00",
        "Two year": "#0072B2",
    },
    "InternetService": {
        "Fiber optic": "#CC79A7",
        "DSL": "#56B4E9",
        "No": "#9ca3af",
    },
    "PaymentMethod": {
        "Electronic check": "#D55E00",
        "Mailed check": "#E69F00",
        "Bank transfer (automatic)": "#0072B2",
        "Credit card (automatic)": "#56B4E9",
    },
}

LABEL_KOLOM = {
    "Contract": "Tipe kontrak",
    "InternetService": "Layanan internet",
    "PaymentMethod": "Metode pembayaran",
}


# ---------------------------------------------------------------------------
# Format angka (Indonesia)
# ---------------------------------------------------------------------------
def angka(x: float, dec: int = 0) -> str:
    teks = f"{x:,.{dec}f}"
    if dec:
        teks = teks.replace(",", "_").replace(".", ",").replace("_", ".")
    else:
        teks = teks.replace(",", ".")
    return teks


def persen(x: float, dec: int = 1) -> str:
    return f"{angka(x * 100, dec)}%"


def _rapikan(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color(ABU_MUDA)
    ax.tick_params(colors="#374151", labelsize=9)


# ---------------------------------------------------------------------------
# 1. Churn rate per segmen + interval kepercayaan 95%
# ---------------------------------------------------------------------------
def churn_rate(profil: pd.DataFrame, urut: list[str], warna: dict, rata_rata: float):
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")

    nilai = profil.loc[urut, "churn_rate"] * 100
    jumlah = profil.loc[urut, "churn"]
    galat = 1.96 * np.sqrt(nilai / 100 * (1 - nilai / 100) / jumlah) * 100
    y = np.arange(len(urut))

    ax.barh(y, nilai.values, xerr=galat.values, height=0.62,
            color=[warna[s] for s in urut], edgecolor="none",
            error_kw=dict(ecolor=ABU, elinewidth=1.1, capsize=3))
    ax.axvline(rata_rata * 100, color=ABU, linestyle="--", linewidth=1.2,
               label=f"rata-rata {persen(rata_rata)}")

    for yi, s in zip(y, urut):
        ax.text(nilai[s] + galat[s] + 1.4, yi,
                persen(profil.loc[s, "churn_rate"]),
                va="center", fontsize=9, color=TINTA, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} ({angka(jumlah[s])})" for s in urut], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("churn rate (%) · jumlah churner dalam tanda kurung")
    ax.set_xlim(0, max(nilai + galat) * 1.28)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _rapikan(ax, "x")
    return fig


# ---------------------------------------------------------------------------
# 2. Peta risiko: porsi pelanggan x churn rate, ukuran = jumlah churner
# ---------------------------------------------------------------------------
def peta_risiko(profil: pd.DataFrame, urut: list[str], warna: dict, rata_rata: float):
    fig, ax = plt.subplots(figsize=(7.0, 4.6), layout="constrained")

    x = profil.loc[urut, "porsi_pelanggan"] * 100
    y = profil.loc[urut, "churn_rate"] * 100
    n = profil.loc[urut, "churn"]

    for s in urut:
        ax.scatter(x[s], y[s], s=45 + n[s] * 0.9, color=warna[s], alpha=0.82,
                   edgecolor="white", linewidth=1.5, zorder=3)

    # Label diletakkan di luar gelembung, dengan garis penunjuk tipis.
    geser = {0: (0, 26), 1: (0, -32), 2: (0, 20), 3: (0, 20)}
    for i, s in enumerate(urut):
        ax.annotate(
            f"{s} — {persen(profil.loc[s, 'churn_rate'])} · {angka(n[s])}",
            (x[s], y[s]), xytext=geser.get(i, (0, 18)), textcoords="offset points",
            ha="center", fontsize=8.5, color=TINTA, zorder=6,
            arrowprops=dict(arrowstyle="-", color=ABU, linewidth=0.8,
                            shrinkA=0, shrinkB=6),
        )

    rataan_porsi = x.mean()
    ax.axhline(rata_rata * 100, color=ABU, linestyle="--", linewidth=1.1)
    ax.axvline(rataan_porsi, color=ABU_MUDA, linestyle=":", linewidth=1.2)

    # Legenda ukuran gelembung (jumlah churner).
    for ref in (100, 400, 800):
        ax.scatter([], [], s=45 + ref * 0.9, facecolor="none", edgecolor=ABU,
                   linewidth=1, label=f"{angka(ref)} churner")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9,
              borderpad=0.7, title="ukuran lingkaran", title_fontsize=7.5)

    ax.set_xlabel("porsi pelanggan (%)")
    ax.set_ylabel("churn rate (%)")
    ax.set_xlim(x.min() - 6, x.max() + 6)
    ax.set_ylim(0, max(y) * 1.32)

    # Label garis acuan ditaruh setelah limit pasti, supaya tidak terpotong.
    ax.text(ax.get_xlim()[1] - 0.4, rata_rata * 100 + 0.9,
            f"churn rata-rata {persen(rata_rata)}", ha="right", fontsize=7.5,
            color=ABU)
    ax.text(rataan_porsi + 0.35, ax.get_ylim()[1] * 0.97,
            "porsi pelanggan rata-rata", fontsize=7.5, color=ABU,
            rotation=90, va="top", ha="left")
    _rapikan(ax, "both")
    return fig


# ---------------------------------------------------------------------------
# 3. Porsi churner vs porsi nilai tagihan yang berisiko
# ---------------------------------------------------------------------------
def porsi_nilai(profil: pd.DataFrame, porsi_mrr: pd.Series, urut: list[str],
                total_mrr: float):
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")

    orang = profil.loc[urut, "porsi_churn"] * 100
    uang = porsi_mrr.loc[urut] * 100
    y = np.arange(len(urut))

    ax.barh(y - 0.19, orang.values, height=0.34, color=ABU_MUDA,
            label="porsi jumlah churner")
    ax.barh(y + 0.19, uang.values, height=0.34, color="#0072B2",
            label="porsi nilai tagihan churner")

    for yi, s in zip(y, urut):
        ax.text(orang[s] + 1.0, yi - 0.19, persen(profil.loc[s, "porsi_churn"]),
                va="center", fontsize=8, color="#4b5563")
        ax.text(uang[s] + 1.0, yi + 0.19, persen(porsi_mrr[s]),
                va="center", fontsize=8, color="#0072B2")

    ax.set_yticks(y)
    ax.set_yticklabels(urut)
    ax.invert_yaxis()
    ax.set_xlabel("persen dari total (%)")
    ax.set_xlim(0, max(orang.max(), uang.max()) * 1.28)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _rapikan(ax, "x")
    ax.set_title(f"total tagihan pelanggan churn: ${angka(total_mrr)} per bulan",
                 fontsize=8.5, color=ABU, loc="left")
    return fig


# ---------------------------------------------------------------------------
# 4. Heatmap profil fitur (z-score, anotasi nilai asli)
# ---------------------------------------------------------------------------
def heatmap_profil(baris: list[dict], urut: list[str]):
    nilai = np.array([[b["nilai"][s] for s in urut] for b in baris], dtype=float)
    rata = np.array([b["rata"] for b in baris], dtype=float)[:, None]
    simpangan = np.array([b["sd"] for b in baris], dtype=float)[:, None]
    z = (nilai - rata) / simpangan

    batas = max(0.8, float(np.nanmax(np.abs(z))))
    fig, ax = plt.subplots(figsize=(8.2, 3.9), layout="constrained")
    im = ax.imshow(z, cmap="RdBu_r", vmin=-batas, vmax=batas, aspect="auto")

    for i, b in enumerate(baris):
        for j, s in enumerate(urut):
            gelap = abs(z[i, j]) > batas * 0.62
            ax.text(j, i, b["fmt"](nilai[i, j]), ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="white" if gelap else TINTA)

    ax.set_xticks(range(len(urut)))
    ax.set_xticklabels(urut, fontsize=9)
    ax.set_yticks(range(len(baris)))
    ax.set_yticklabels([b["label"] for b in baris], fontsize=8.8)
    ax.set_xticks(np.arange(-0.5, len(urut), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(baris), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.015)
    cbar.set_label("dibanding rata-rata (z)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 1)))
    cbar.outline.set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# 5. Distribusi tenure & tagihan per segmen
# ---------------------------------------------------------------------------
def distribusi(x_raw: pd.DataFrame, labels: np.ndarray, sid: dict,
               urut: list[str], warna: dict):
    panel = [("tenure", "Tenure (bulan)"), ("MonthlyCharges", "Tagihan bulanan ($)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), layout="constrained")

    for ax, (kolom, judul) in zip(axes, panel):
        data = [x_raw[kolom].to_numpy()[labels == sid[s]] for s in urut]
        kotak = ax.boxplot(
            data, orientation="horizontal", widths=0.62, patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111827", linewidth=1.4),
            whiskerprops=dict(color=ABU, linewidth=1),
            capprops=dict(color=ABU, linewidth=1),
        )
        for patch, s in zip(kotak["boxes"], urut):
            patch.set_facecolor(warna[s])
            patch.set_alpha(0.85)
            patch.set_edgecolor("none")

        ax.set_yticks(range(1, len(urut) + 1))
        ax.set_yticklabels(urut, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(judul)
        _rapikan(ax, "x")
    return fig


# ---------------------------------------------------------------------------
# 6. Komposisi kategori per segmen (100% stacked)
# ---------------------------------------------------------------------------
def komposisi(df: pd.DataFrame, urut: list[str], kolom: str):
    """Satu panel 100% stacked per dimensi kategori (legenda di bawah)."""
    fig, ax = plt.subplots(figsize=(9.4, 2.6), layout="constrained")

    tabel = df.groupby(["segmen_nama", kolom]).size().unstack(fill_value=0)
    tabel = tabel.reindex(urut).fillna(0)
    urutan_kategori = [k for k in WARNA_KATEGORI[kolom] if k in tabel.columns]
    tabel = tabel[urutan_kategori]
    komposisi_pct = tabel.div(tabel.sum(axis=1), axis=0) * 100

    kiri = np.zeros(len(urut))
    for kategori in urutan_kategori:
        nilai = komposisi_pct[kategori].to_numpy()
        ax.barh(np.arange(len(urut)), nilai, left=kiri, height=0.66,
                color=WARNA_KATEGORI[kolom][kategori], edgecolor="white",
                linewidth=0.8, label=kategori)
        for i, v in enumerate(nilai):
            if v >= 9:
                ax.text(kiri[i] + v / 2, i, f"{angka(v, 0)}%", ha="center",
                        va="center", fontsize=7.5, color="white",
                        fontweight="bold")
        kiri += nilai

    ax.set_yticks(np.arange(len(urut)))
    ax.set_yticklabels(urut, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("persen pelanggan dalam segmen (%)")
    fig.legend(loc="outside lower center", ncol=4, fontsize=7.2, frameon=False)
    _rapikan(ax, "x")
    return fig


# ---------------------------------------------------------------------------
# 7. Peta PCA (dipakai di Ringkasan & Cari Segmen)
# ---------------------------------------------------------------------------
def pca_scatter(koord: np.ndarray, labels: np.ndarray, sid: dict,
                urut: list[str], warna: dict, variansi: np.ndarray,
                titik: np.ndarray | None = None):
    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")

    for s in urut:
        mask = labels == sid[s]
        ax.scatter(koord[mask, 0], koord[mask, 1], s=5, alpha=0.45,
                   color=warna[s], linewidths=0, label=f"{s} ({angka(mask.sum())})")

    var1, var2 = variansi[0] * 100, variansi[1] * 100
    ax.set_xlabel(f"PC1 ({angka(var1)}% variasi)")
    ax.set_ylabel(f"PC2 ({angka(var2)}% variasi)")

    if titik is not None:
        ax.scatter(titik[0], titik[1], marker="*", s=340, color="#111827",
                   edgecolor="white", linewidth=1.2, zorder=6,
                   label="pelanggan yang dicari")

    _legenda_pca(fig, ax, ncol=3)
    _rapikan(ax, "both")
    return fig


def _legenda_pca(fig, ax, ncol: int = 3):
    """Legenda di luar sumbu supaya tidak menutupi titik data."""
    handles, label = ax.get_legend_handles_labels()
    fig.legend(handles, label, loc="outside lower center", ncol=ncol,
               fontsize=7.5, frameon=False, markerscale=3)


def pca_dengan_pusat(koord: np.ndarray, pusat: np.ndarray, labels: np.ndarray,
                     sid: dict, urut: list[str], warna: dict, variansi: np.ndarray):
    fig = pca_scatter(koord, labels, sid, urut, warna, variansi)
    ax = fig.axes[0]
    fig.legends.clear()
    ax.scatter(pusat[:, 0], pusat[:, 1], marker="X", s=150, c="white",
               edgecolor="#111827", linewidth=1.3, zorder=7, label="pusat segmen")
    _legenda_pca(fig, ax, ncol=3)
    return fig


# ---------------------------------------------------------------------------
# 8. Jarak profil ke pusat tiap segmen
# ---------------------------------------------------------------------------
def jarak_centroid(nama_list: list[str], jarak: np.ndarray, warna: dict,
                   ambang: float):
    urut = np.argsort(jarak)
    fig, ax = plt.subplots(figsize=(6.4, 2.9), layout="constrained")

    y = np.arange(len(jarak))
    ax.barh(y, jarak[urut], height=0.6,
            color=[warna[nama_list[i]] for i in urut], edgecolor="none")
    for yi, i in zip(y, urut):
        ax.text(jarak[i] + ambang * 0.03, yi, angka(jarak[i], 2),
                va="center", fontsize=8.5, color=TINTA)

    ax.axvline(ambang, color=ABU, linestyle="--", linewidth=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([nama_list[i] for i in urut], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_ylim(len(jarak) - 0.2, -0.6)
    ax.text(ambang + 0.04, len(jarak) - 0.45,
            f"batas wajar {angka(ambang, 2)}", fontsize=7.5, color=ABU,
            ha="left", va="center")
    ax.set_xlabel("jarak profil ke pusat segmen (satuan standar deviasi)")
    ax.set_xlim(0, max(jarak.max(), ambang) * 1.22)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v)))
    _rapikan(ax, "x")
    return fig


# ---------------------------------------------------------------------------
# 9. Bukti pemilihan k: elbow + silhouette
# ---------------------------------------------------------------------------
def elbow(tabel_k: pd.DataFrame, k_pilih: int):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.3), layout="constrained")
    k = tabel_k.index.to_numpy()

    axes[0].plot(k, tabel_k["inertia"], "o-", color="#0072B2", linewidth=1.6,
                 markersize=5)
    axes[0].axvline(k_pilih, color="#D55E00", linestyle="--", linewidth=1.2)
    axes[0].set_title("Elbow: penurunan tajam berhenti di k=4",
                      fontsize=9, loc="left", color=TINTA)
    axes[0].set_xlabel("jumlah segmen (k)")
    axes[0].set_ylabel("inertia (makin kecil makin rapat)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v)))

    axes[1].plot(k, tabel_k["silhouette"], "o-", color="#009E73", linewidth=1.6,
                 markersize=5)
    puncak = int(tabel_k["silhouette"].idxmax())
    axes[1].axvline(k_pilih, color="#D55E00", linestyle="--", linewidth=1.2,
                    label=f"k={k_pilih} dipakai")
    axes[1].axvline(puncak, color=ABU, linestyle=":", linewidth=1.2,
                    label=f"k={puncak} nilai tertinggi")
    axes[1].annotate(angka(tabel_k.loc[puncak, "silhouette"], 3),
                     (puncak, tabel_k.loc[puncak, "silhouette"]),
                     xytext=(7, 6), textcoords="offset points", fontsize=8, color=ABU)
    axes[1].annotate(angka(tabel_k.loc[k_pilih, "silhouette"], 3),
                     (k_pilih, tabel_k.loc[k_pilih, "silhouette"]),
                     xytext=(7, -14), textcoords="offset points", fontsize=8,
                     color="#D55E00")
    axes[1].set_title("Silhouette: puncak di k=2", fontsize=9, loc="left",
                      color=TINTA)
    axes[1].set_xlabel("jumlah segmen (k)")
    axes[1].set_ylabel("silhouette (makin tinggi makin terpisah)")
    axes[1].legend(loc="upper right", fontsize=7.5, frameon=False)

    for ax in axes:
        _rapikan(ax, "both")
    return fig


# ---------------------------------------------------------------------------
# 10. Stabilitas antar seed
# ---------------------------------------------------------------------------
def stabilitas(hasil: list[tuple[int, float]]):
    fig, ax = plt.subplots(figsize=(6.6, 2.9), layout="constrained")

    seed = [str(s) for s, _ in hasil]
    nilai = np.array([v for _, v in hasil])
    y = np.arange(len(nilai))

    ax.hlines(y, 0.95, nilai, color=ABU_MUDA, linewidth=1.6)
    ax.scatter(nilai, y, s=80, color="#009E73", zorder=3, edgecolor="white",
               linewidth=1.2)
    for yi, v in zip(y, nilai):
        ax.text(v - 0.0014, yi, angka(v, 4), va="center", ha="right",
                fontsize=8, color=TINTA,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    ax.axvline(0.90, color=ABU, linestyle="--", linewidth=1.1)
    ax.text(0.9035, (len(nilai) - 1) / 2, "batas stabil 0,90", rotation=90,
            ha="left", va="center", fontsize=7.5, color=ABU)

    ax.set_yticks(y)
    ax.set_yticklabels([f"seed {s}" for s in seed], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.895, 1.004)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 2)))
    ax.set_xlabel("kesamaan pembagian segmen dengan model utama (ARI)")
    _rapikan(ax, "x")
    return fig

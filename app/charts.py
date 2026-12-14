"""
Pembuat grafik dashboard segmentasi churn — versi Plotly (interaktif).

Sengaja dipisah dari app.py dan tanpa import streamlit supaya setiap grafik
bisa dibangun/diuji sendiri (mis. ekspor HTML saat QA) tanpa menjalankan server.

Aturan yang dipakai di semua grafik:
- urutan segmen selalu sama (urut = risiko menurun) dan warna segmen konsisten
- bar horizontal untuk kategori bernama panjang
- angka di hover/label sudah diformat Indonesia (ribuan ".", desimal ","
  lewat helper), karena format angka Plotly selalu memakai titik
- legenda horizontal di atas plot supaya tidak menutupi data
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ABU = "#6b7280"
ABU_MUDA = "#cbd0d6"
TINTA = "#1f2937"
AKSEN = "#0072B2"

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

LABEL_FITUR = {
    "tenure": "Tenure (bulan)",
    "MonthlyCharges": "Tagihan bulanan ($)",
    "TotalCharges": "Total pembayaran ($)",
    "num_services": "Jumlah layanan aktif",
    "Contract_ord": "Kontrak (0 bulanan → 2 dua tahun)",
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


def _pudar(warna_hex: str, putih: float = 0.55) -> str:
    """Campur warna dengan putih supaya elemen sekunder tetap terbaca."""
    r, g, b = (int(warna_hex[i:i + 2], 16) for i in (1, 3, 5))

    def campur(c: int) -> int:
        return round(c + (255 - c) * putih)

    return f"rgb({campur(r)},{campur(g)},{campur(b)})"


def _dasar(fig: go.Figure, tinggi: int = 340, legenda: bool = False) -> go.Figure:
    """Gaya dasar yang sama untuk semua grafik dashboard."""
    fig.update_layout(
        template="plotly_white",
        height=tinggi,
        margin=dict(l=6, r=6, t=34 if legenda else 14, b=6),
        font=dict(family="Source Sans Pro, sans-serif", size=12, color=TINTA),
        hoverlabel=dict(bgcolor="white", font=dict(size=12), bordercolor=ABU_MUDA),
        showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11), bgcolor="rgba(255,255,255,0.85)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e5e7eb", zeroline=False,
                     linecolor=ABU_MUDA, ticks="outside", tickcolor=ABU_MUDA,
                     automargin=True)
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=ABU_MUDA,
                     ticks="outside", tickcolor=ABU_MUDA, automargin=True)
    return fig


# ---------------------------------------------------------------------------
# 1. Churn rate per segmen + interval kepercayaan 95%
# ---------------------------------------------------------------------------
def churn_rate(profil: pd.DataFrame, urut: list[str], warna: dict, rata_rata: float):
    nilai = profil.loc[urut, "churn_rate"] * 100
    n_churn = profil.loc[urut, "churn"]
    n_total = profil.loc[urut, "jumlah"]
    # Selang kepercayaan proporsi memakai jumlah pelanggan di segmen (bukan
    # jumlah churner) sebagai ukuran sampel.
    galat = 1.96 * np.sqrt((nilai / 100) * (1 - nilai / 100) / n_total) * 100

    fig = go.Figure(go.Bar(
        x=nilai.values,
        y=[f"{s} ({angka(n_total[s])})" for s in urut],
        orientation="h",
        marker_color=[warna[s] for s in urut],
        marker_line_width=0,
        error_x=dict(type="data", array=galat.values, visible=True,
                     color=ABU, thickness=1.2, width=4),
        customdata=np.stack([nilai.map(lambda v: persen(v / 100)),
                             galat.map(lambda v: f"± {angka(v, 1)} pp"),
                             n_churn.map(angka),
                             n_total.map(angka)], axis=-1),
        hovertemplate=("<b>%{y}</b><br>churn rate %{customdata[0]} "
                       "%{customdata[1]}<br>%{customdata[2]} dari %{customdata[3]} "
                       "pelanggan pergi<extra></extra>"),
    ))

    # Angka diletakkan setelah ujung selang kepercayaan, bukan setelah batang,
    # supaya tidak tertimpa garis error.
    for i, s in enumerate(urut):
        fig.add_annotation(x=nilai[s] + galat[s] + 1.6, y=i,
                           text=persen(profil.loc[s, "churn_rate"]),
                           showarrow=False, xanchor="left", yanchor="middle",
                           font=dict(size=12, color=TINTA))

    fig.add_vline(x=rata_rata * 100, line_dash="dash", line_color=ABU, line_width=1.2)
    fig.add_annotation(x=rata_rata * 100, y=1.01, xref="x", yref="paper",
                       text=f"rata-rata {persen(rata_rata)}", showarrow=False,
                       xanchor="center", yanchor="bottom",
                       font=dict(size=11, color=ABU))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="churn rate (%) · jumlah pelanggan dalam tanda kurung",
                     range=[0, max(nilai + galat) + 8])
    fig = _dasar(fig, 330)
    fig.update_layout(margin=dict(t=36))
    return fig


# ---------------------------------------------------------------------------
# 2. Peta risiko: porsi pelanggan x churn rate, ukuran = churner / tagihan
# ---------------------------------------------------------------------------
def peta_risiko(profil: pd.DataFrame, urut: list[str], warna: dict,
                rata_rata: float, mrr: pd.Series, ukuran: str = "churner"):
    x = profil.loc[urut, "porsi_pelanggan"] * 100
    y = profil.loc[urut, "churn_rate"] * 100
    n = profil.loc[urut, "churn"]
    porsi_mrr = mrr / mrr.sum() * 100

    if ukuran == "tagihan":
        judul_ukuran = "porsi nilai tagihan"
        # Akar kuadrat: tanpa ini segmen 55% nilai jadi lingkaran raksasa.
        skala = 12 + np.sqrt(porsi_mrr) * 6.5
    else:
        judul_ukuran = "jumlah churner"
        skala = 14 + np.sqrt(n) * 2.0

    fig = go.Figure()
    for s in urut:
        fig.add_trace(go.Scatter(
            x=[x[s]], y=[y[s]], mode="markers",
            marker=dict(size=float(skala[s]), color=warna[s], opacity=0.85,
                        line=dict(width=2, color="white")),
            customdata=[[persen(profil.loc[s, "churn_rate"]), angka(n[s]),
                         persen(profil.loc[s, "porsi_pelanggan"]),
                         persen(profil.loc[s, "porsi_churn"]),
                         f"{angka(profil.loc[s, 'lift'], 2)}×",
                         f"${angka(mrr[s])}"]],
            hovertemplate=(f"<b>{s}</b><br>churn rate %{{customdata[0]}} "
                           "(%{customdata[1]} orang)<br>porsi pelanggan "
                           "%{customdata[2]} · porsi churn %{customdata[3]}"
                           "<br>lift %{customdata[4]} · tagihan churn "
                           "%{customdata[5]}/bln<extra></extra>"),
            name=s, showlegend=False,
        ))

    # Nama segmen diletakkan di luar lingkaran; di dalam selalu tertimpa
    # karena dua segmen berisiko memang berdekatan.
    for peringkat, s in enumerate(urut):
        radius = float(skala[s]) / 2 + 12
        if peringkat == 0:
            xshift, yshift, xanchor, yanchor = 0, radius, "center", "bottom"
        elif peringkat == 1:
            xshift, yshift, xanchor, yanchor = -radius, 0, "right", "middle"
        else:
            xshift, yshift, xanchor, yanchor = radius, 0, "left", "middle"
        fig.add_annotation(x=x[s], y=y[s], text=s, showarrow=False,
                           xshift=xshift, yshift=yshift,
                           xanchor=xanchor, yanchor=yanchor,
                           bgcolor="rgba(255,255,255,0.82)", borderpad=2,
                           font=dict(size=11, color=warna[s]))

    fig.add_hline(y=rata_rata * 100, line_dash="dash", line_color=ABU, line_width=1.2,
                  annotation_text=f"churn rata-rata {persen(rata_rata)}",
                  annotation_position="top right",
                  annotation_font=dict(size=11, color=ABU))
    # Empat segmen berarti "merata" = 25% pelanggan, bukan rata-rata porsi segmen.
    acuan = 100 / len(urut)
    fig.add_vline(x=acuan, line_dash="dot", line_color=ABU_MUDA, line_width=1.2,
                  annotation_text=f"ukuran merata {angka(acuan)}%",
                  annotation_position="bottom left",
                  annotation_font=dict(size=10, color=ABU))

    fig.update_xaxes(title="porsi pelanggan (%)",
                     range=[x.min() - 7, x.max() + 9])
    fig.update_yaxes(title="churn rate (%)", range=[-1.5, y.max() * 1.34],
                     tickvals=[0, 10, 20, 30, 40, 50])
    fig = _dasar(fig, 420)
    fig.update_layout(margin=dict(t=30, b=6))
    fig.add_annotation(x=1, y=1.06, xref="paper", yref="paper", showarrow=False,
                       text=f"ukuran lingkaran = {judul_ukuran}", xanchor="right",
                       font=dict(size=11, color=ABU))
    return fig


# ---------------------------------------------------------------------------
# 3. Porsi churner vs porsi nilai tagihan yang berisiko
# ---------------------------------------------------------------------------
def porsi_nilai(profil: pd.DataFrame, mrr: pd.Series, urut: list[str]):
    orang = profil.loc[urut, "porsi_churn"] * 100
    uang = (mrr / mrr.sum() * 100).loc[urut]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=orang.values, y=urut, orientation="h", name="porsi jumlah churner",
        marker_color=ABU_MUDA, marker_line_width=0,
        text=[persen(v / 100) for v in orang], textposition="outside",
        textfont=dict(size=11, color="#4b5563"),
        customdata=np.stack([profil.loc[urut, "churn"].map(angka)], axis=-1),
        hovertemplate=("<b>%{y}</b><br>porsi churner %{x:.1f}% "
                       "(%{customdata[0]} orang)<extra></extra>"),
    ))
    fig.add_trace(go.Bar(
        x=uang.values, y=urut, orientation="h", name="porsi nilai tagihan churner",
        marker_color=AKSEN, marker_line_width=0,
        text=[persen(v / 100) for v in uang], textposition="outside",
        textfont=dict(size=11, color=AKSEN),
        customdata=np.stack([[f"${angka(v)}" for v in mrr.loc[urut]]], axis=-1),
        hovertemplate=("<b>%{y}</b><br>porsi nilai tagihan %{x:.1f}% "
                       "(%{customdata[0]}/bulan)<extra></extra>"),
    ))
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed")
    fig = _dasar(fig, 350, legenda=True)
    fig.update_layout(margin=dict(t=44))
    fig.update_xaxes(title="persen dari total (%)", showgrid=False,
                     range=[0, max(orang.max(), uang.max()) * 1.25])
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
    teks = [[b["fmt"](nilai[i, j]) for j in range(len(urut))]
            for i, b in enumerate(baris)]

    fig = go.Figure(go.Heatmap(
        z=z, x=urut, y=[b["label"] for b in baris],
        colorscale=[[0, "#4393c3"], [0.5, "#f7f7f7"], [1, "#d6604d"]],
        zmid=0, zmin=-batas, zmax=batas,
        text=teks, texttemplate="%{text}",
        textfont=dict(size=12, color=TINTA),
        xgap=3, ygap=3,
        colorbar=dict(title=dict(text="dibanding rata-rata (z)", side="right",
                                 font=dict(size=10)),
                      thickness=12, len=0.75, tickfont=dict(size=10),
                      tickvals=[-batas, 0, batas],
                      ticktext=[angka(-batas, 1), "0", angka(batas, 1)]),
        customdata=np.dstack([nilai, z]),
        hovertemplate=("<b>%{y}</b><br>%{x}<br>nilai %{text} · "
                       "%{customdata[1]:.2f} simpangan di atas/bawah rata-rata"
                       "<extra></extra>"),
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return _dasar(fig, 400)


# ---------------------------------------------------------------------------
# 5. Distribusi satu fitur per segmen
# ---------------------------------------------------------------------------
def distribusi(x_raw: pd.DataFrame, labels: np.ndarray, sid: dict,
               urut: list[str], warna: dict, kolom: str = "tenure"):
    label_kolom = LABEL_FITUR.get(kolom, kolom)
    fig = go.Figure()
    for s in urut:
        data = x_raw[kolom].to_numpy()[labels == sid[s]]
        fig.add_trace(go.Box(
            x=data, name=s, orientation="h",
            fillcolor=_pudar(warna[s], 0.55),
            line=dict(width=1.4, color=warna[s]),
            marker=dict(color=warna[s]),
            boxpoints=False, whiskerwidth=0.6, width=0.55,
            hovertemplate=(f"<b>{s}</b><br>{label_kolom}<br>"
                           "median %{median}<br>Q1 %{q1} · Q3 %{q3}<extra></extra>"),
        ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=label_kolom, zeroline=False)
    return _dasar(fig, 330, legenda=True)


# ---------------------------------------------------------------------------
# 6. Komposisi kategori per segmen (100% stacked)
# ---------------------------------------------------------------------------
def komposisi(df: pd.DataFrame, urut: list[str], kolom: str):
    tabel = df.groupby(["segmen_nama", kolom]).size().unstack(fill_value=0)
    tabel = tabel.reindex(urut).fillna(0)
    urutan_kategori = [k for k in WARNA_KATEGORI[kolom] if k in tabel.columns]
    tabel = tabel[urutan_kategori]
    komposisi_pct = tabel.div(tabel.sum(axis=1), axis=0) * 100
    total = tabel.sum(axis=1)

    fig = go.Figure()
    for kategori in urutan_kategori:
        nilai = komposisi_pct[kategori]
        jumlah = tabel[kategori]
        fig.add_trace(go.Bar(
            x=nilai.values, y=urut, orientation="h", name=kategori,
            marker_color=WARNA_KATEGORI[kolom][kategori], marker_line_width=0,
            text=[f"{angka(v, 0)}%" if v >= 9 else "" for v in nilai],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(size=11, color="white"),
            customdata=np.stack([jumlah.map(angka), total.map(angka)], axis=-1),
            hovertemplate=("<b>%{y}</b><br>" + kategori +
                           ": %{x:.1f}% (%{customdata[0]} dari "
                           "%{customdata[1]} pelanggan)<extra></extra>"),
        ))
    fig.update_layout(barmode="stack", bargap=0.32)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="persen pelanggan dalam segmen (%)", range=[0, 100])
    return _dasar(fig, 300, legenda=True)


# ---------------------------------------------------------------------------
# 7. Peta PCA
# ---------------------------------------------------------------------------
def pca_scatter(koord: np.ndarray, labels: np.ndarray, sid: dict,
                urut: list[str], warna: dict, variansi: np.ndarray,
                titik: np.ndarray | None = None):
    fig = go.Figure()
    for s in urut:
        mask = labels == sid[s]
        fig.add_trace(go.Scattergl(
            x=koord[mask, 0], y=koord[mask, 1], mode="markers", name=s,
            marker=dict(size=4, color=warna[s], opacity=0.45),
            text=[s] * int(mask.sum()),
            hovertemplate="%{text}<extra></extra>",
        ))

    if titik is not None:
        fig.add_trace(go.Scattergl(
            x=[titik[0]], y=[titik[1]], mode="markers",
            name="pelanggan yang dicari",
            marker=dict(symbol="star", size=16, color="#111827",
                        line=dict(width=1.5, color="white")),
            hovertemplate="pelanggan yang dicari<extra></extra>",
        ))

    fig.update_xaxes(title=f"PC1 ({angka(variansi[0] * 100)}% variasi)")
    fig.update_yaxes(title=f"PC2 ({angka(variansi[1] * 100)}% variasi)")
    return _dasar(fig, 420, legenda=True)


def pca_dengan_pusat(koord: np.ndarray, pusat: np.ndarray, labels: np.ndarray,
                     sid: dict, urut: list[str], warna: dict, variansi: np.ndarray,
                     titik: np.ndarray | None = None):
    fig = pca_scatter(koord, labels, sid, urut, warna, variansi, titik=titik)
    fig.add_trace(go.Scattergl(
        x=pusat[:, 0], y=pusat[:, 1], mode="markers", name="pusat segmen",
        marker=dict(symbol="x", size=13, color="#111827",
                    line=dict(width=2, color="white")),
        hovertemplate="pusat segmen<extra></extra>",
    ))
    return fig


# ---------------------------------------------------------------------------
# 8. Jarak profil ke pusat tiap segmen
# ---------------------------------------------------------------------------
def jarak_centroid(nama_list: list[str], jarak: np.ndarray, warna: dict,
                   ambang: float, terpilih: str | None = None):
    order = np.argsort(jarak)
    nama_urut = [nama_list[i] for i in order]
    nilai = jarak[order]
    warna_bar = [warna[n] if (terpilih is None or n == terpilih)
                 else _pudar(warna[n], 0.62) for n in nama_urut]

    fig = go.Figure(go.Bar(
        x=nilai, y=nama_urut, orientation="h",
        marker=dict(color=warna_bar, line_width=0),
        text=[angka(v, 2) for v in nilai], textposition="outside",
        textfont=dict(size=11, color=TINTA),
        hovertemplate="<b>%{y}</b><br>jarak %{text} satuan standar deviasi<extra></extra>",
    ))
    fig.add_vline(x=ambang, line_dash="dash", line_color=ABU, line_width=1.2)
    fig.add_annotation(x=ambang, y=1.0, xref="x", yref="paper", yanchor="bottom",
                       text=f"batas wajar {angka(ambang, 2)}", showarrow=False,
                       xanchor="left", font=dict(size=10, color=ABU))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="jarak profil ke pusat segmen (satuan standar deviasi)",
                     range=[0, max(nilai.max(), ambang) * 1.22])
    fig = _dasar(fig, 300)
    fig.update_layout(margin=dict(t=32))
    return fig


# ---------------------------------------------------------------------------
# 9. Bukti pemilihan k: elbow + silhouette
# ---------------------------------------------------------------------------
def elbow(tabel_k: pd.DataFrame, k_pilih: int):
    k = tabel_k.index.to_numpy()
    puncak = int(tabel_k["silhouette"].idxmax())

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("Elbow: penurunan tajam berhenti di k=4",
                                        "Silhouette: puncak di k=2"))

    fig.add_trace(go.Scatter(
        x=k, y=tabel_k["inertia"], mode="lines+markers", name="inertia",
        line=dict(color=AKSEN, width=2), marker=dict(size=7),
        hovertemplate="k=%{x}<br>inertia %{customdata[0]}<extra></extra>",
        customdata=[[angka(v)] for v in tabel_k["inertia"]],
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=k, y=tabel_k["silhouette"], mode="lines+markers", name="silhouette",
        line=dict(color="#009E73", width=2), marker=dict(size=7),
        hovertemplate="k=%{x}<br>silhouette %{customdata[0]}<extra></extra>",
        customdata=[[angka(v, 3)] for v in tabel_k["silhouette"]],
    ), row=1, col=2)

    for kol in (1, 2):
        fig.add_vline(x=k_pilih, line_dash="dash", line_color="#D55E00",
                      line_width=1.3, row=1, col=kol)
    fig.add_vline(x=puncak, line_dash="dot", line_color=ABU, line_width=1.2,
                  row=1, col=2)

    lo, hi = float(tabel_k["inertia"].min()), float(tabel_k["inertia"].max())
    langkah = 2000
    tick = np.arange(np.ceil(lo / langkah) * langkah, hi + langkah, langkah)
    fig.update_yaxes(title_text="inertia", tickvals=tick,
                     ticktext=[angka(v) for v in tick], row=1, col=1)

    s_lo = np.floor(float(tabel_k["silhouette"].min()) * 100) / 100
    s_hi = np.ceil(float(tabel_k["silhouette"].max()) * 100) / 100
    tick_s = np.round(np.arange(s_lo, s_hi + 0.005, 0.02), 2)
    fig.update_yaxes(title_text="silhouette", tickvals=tick_s,
                     ticktext=[angka(v, 2) for v in tick_s], row=1, col=2)

    fig.update_xaxes(title_text="jumlah segmen (k)", dtick=1)
    fig = _dasar(fig, 340)
    fig.update_layout(margin=dict(t=52, b=6, l=6, r=6))
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = TINTA
        ann.xanchor = "left"
        ann.x = ann.x - 0.02
    return fig


# ---------------------------------------------------------------------------
# 10. Stabilitas antar seed
# ---------------------------------------------------------------------------
def stabilitas(hasil: list[tuple[int, float]]):
    seed = [f"seed {s}" for s, _ in hasil]
    nilai = np.array([v for _, v in hasil])

    fig = go.Figure()
    for i, v in enumerate(nilai):
        fig.add_shape(type="line", x0=0.95, x1=v, y0=i, y1=i,
                      line=dict(color=ABU_MUDA, width=2))
    fig.add_trace(go.Scatter(
        x=nilai, y=seed, mode="markers",
        marker=dict(size=11, color="#009E73", line=dict(width=2, color="white")),
        hovertemplate="<b>%{y}</b><br>ARI %{customdata[0]}<extra></extra>",
        customdata=[[angka(v, 4)] for v in nilai],
        showlegend=False,
    ))
    for i, v in enumerate(nilai):
        fig.add_annotation(x=v + 0.0024, y=i, text=angka(v, 4), showarrow=False,
                           xanchor="left", yanchor="middle",
                           font=dict(size=11, color=TINTA))
    fig.add_vline(x=0.90, line_dash="dash", line_color=ABU, line_width=1.2,
                  annotation_text="batas stabil 0,90",
                  annotation_position="bottom left",
                  annotation_font=dict(size=10, color=ABU))
    tick = [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
    fig.update_xaxes(title="kesamaan pembagian segmen dengan model utama (ARI)",
                     range=[0.895, 1.014], tickvals=tick,
                     ticktext=[angka(v, 2) for v in tick])
    fig.update_yaxes(autorange="reversed")
    return _dasar(fig, 300)

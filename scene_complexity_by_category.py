#!/usr/bin/env python3
"""
Misura la COMPLESSITA' della scena per ogni patch e confronta le categorie
(solo_anysat / anysat_manca / facile_tutti / ...).
 
Verifica l'ipotesi: "AnySat vince sulle scene piu' eterogenee".
Metriche per patch (dalle RGB gia' generate):
  - entropy : entropia di Shannon dei toni di grigio  -> diversita' visiva
  - std     : deviazione standard dei pixel            -> variazione globale
  - edges   : densita' media del gradiente             -> texture/frammentazione
 
Esegue un test di Mann-Whitney (non parametrico) tra solo_anysat e le altre
categorie, e salva un boxplot per categoria.
 
Uso:
    conda activate embeddingprojector
    python scene_complexity_by_category.py
"""
 
import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
# ============================================================
RGB_DIR  = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"
COMP_CSV = "per_sample_comparison.csv"
OUT_CSV  = "scene_complexity.csv"
OUT_FIG  = "scene_complexity_boxplots.png"
NODATA_THR = 12          # pixel con tutti i canali < soglia = no-data (bordi neri)
# ============================================================
 
 
def metrics(png_path):
    """Ritorna (entropy, std, edges, frac_nodata) per una RGB."""
    arr = np.asarray(Image.open(png_path).convert("RGB")).astype(np.float32)
    valid = ~np.all(arr < NODATA_THR, axis=2)          # esclude i bordi neri
    frac_nodata = 1.0 - valid.mean()
    gray = arr.mean(axis=2)
    v = gray[valid]
    if v.size < 50:
        return np.nan, np.nan, np.nan, frac_nodata
    # entropia di Shannon (256 bin) sui pixel validi
    hist, _ = np.histogram(v, bins=256, range=(0, 255), density=True)
    p = hist[hist > 0]; p = p / p.sum()
    entropy = float(-(p * np.log2(p)).sum())
    std = float(v.std())
    # gradiente (texture): magnitudine media sui pixel validi
    gy, gx = np.gradient(gray)
    gmag = np.sqrt(gx**2 + gy**2)
    edges = float(gmag[valid].mean())
    return entropy, std, edges, frac_nodata
 
 
df = pd.read_csv(COMP_CSV)
rows = []
for _, r in df.iterrows():
    png = os.path.join(RGB_DIR, r["stem"] + ".png")
    if not os.path.exists(png):
        continue
    e, s, g, nd = metrics(png)
    rows.append({"stem": r["stem"], "categoria": r["categoria"],
                 "entropy": e, "std": s, "edges": g, "frac_nodata": nd})
 
M = pd.DataFrame(rows).dropna(subset=["entropy"])
M.to_csv(OUT_CSV, index=False)
print(f"Calcolate metriche su {len(M)} patch -> {OUT_CSV}\n")
 
# --- Riepilogo per categoria ---
print("=== Mediana per categoria ===")
summary = M.groupby("categoria")[["entropy", "std", "edges", "frac_nodata"]].median()
counts = M["categoria"].value_counts()
summary["n"] = counts
print(summary.round(3).to_string())
 
# --- Test statistici: solo_anysat vs le altre ---
print("\n=== Mann-Whitney U (solo_anysat vs altra categoria) ===")
print("p < 0.05 = differenza significativa\n")
base = "solo_anysat"
for metric in ["entropy", "std", "edges"]:
    a = M.loc[M.categoria == base, metric].values
    if len(a) < 3:
        continue
    print(f"[{metric}]  mediana solo_anysat = {np.median(a):.3f}")
    for cat in M["categoria"].unique():
        if cat == base:
            continue
        b = M.loc[M.categoria == cat, metric].values
        if len(b) < 3:
            print(f"    vs {cat:15s}: n={len(b)} troppo piccolo, salto")
            continue
        try:
            u, pval = mannwhitneyu(a, b, alternative="two-sided")
            direction = "MAGGIORE" if np.median(a) > np.median(b) else "minore"
            sig = " *" if pval < 0.05 else ""
            print(f"    vs {cat:15s}: mediana={np.median(b):.3f}  "
                  f"(solo_anysat {direction})  p={pval:.4f}{sig}")
        except Exception as ex:
            print(f"    vs {cat}: errore {ex}")
    print()
 
# --- Boxplot ---
order = [c for c in ["facile_tutti", "solo_anysat", "mista", "anysat_manca",
                     "nessuno_becca"] if c in M["categoria"].unique()]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metric in zip(axes, ["entropy", "std", "edges"]):
    data = [M.loc[M.categoria == c, metric].values for c in order]
    ax.boxplot(data, labels=order, showfliers=False)
    ax.set_title(metric)
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("Complessita' della scena per categoria", fontsize=13)
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=150)
print(f"Boxplot salvato -> {OUT_FIG}")
 
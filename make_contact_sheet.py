#!/usr/bin/env python3
"""
Crea dei "mosaici" (contact sheet) delle anomalie per categoria, partendo dal
CSV del confronto per-campione e dalle RGB gia' generate.
 
Per ogni categoria salva UN'immagine con tutte le patch affiancate, ciascuna
con sotto lo stem e i percentili dei tre backbone. Cosi' guardi tutte le
anomalie "vinte solo da AnySat" in un colpo solo e cerchi il pattern comune.
 
Uso:
    conda activate embeddingprojector
    python make_contact_sheets.py
"""
 
import os
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
 
# ============================================================
# CONFIG
# ============================================================
RGB_DIR  = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"
COMP_CSV = "per_sample_comparison.csv"          # output dello script di confronto
OUT_DIR  = "contact_sheets"
NCOLS    = 6                                    # colonne nella griglia
 
# categorie da mosaicare (devono esistere nella colonna 'categoria')
CATEGORIES = ["solo_anysat", "anysat_manca", "nessuno_becca"]
 
os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(COMP_CSV)
pct_cols = [c for c in df.columns if c.startswith("pct_")]
backbones = [c.replace("pct_", "") for c in pct_cols]
 
 
def caption(row):
    parts = [f"{b[:3]}={row[f'pct_{b}']:.2f}" for b in backbones]
    return row["stem"] + "\n" + "  ".join(parts)
 
 
def build_sheet(sub, cat):
    n = len(sub)
    if n == 0:
        print(f"[{cat}] nessun caso, salto.")
        return
    ncols = min(NCOLS, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.9))
    axes = [axes] if n == 1 else axes.ravel()
 
    found = 0
    for ax in axes:
        ax.axis("off")
    for ax, (_, row) in zip(axes, sub.iterrows()):
        png = os.path.join(RGB_DIR, row["stem"] + ".png")
        if os.path.exists(png):
            ax.imshow(Image.open(png))
            found += 1
        else:
            ax.text(0.5, 0.5, "PNG\nmancante", ha="center", va="center", fontsize=8)
        ax.set_title(caption(row), fontsize=6.5)
 
    fig.suptitle(f"{cat}  (n={n})", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(OUT_DIR, f"mosaico_{cat}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[{cat}] salvato {out}  ({found}/{n} immagini trovate)")
 
 
for cat in CATEGORIES:
    sub = df[df["categoria"] == cat].sort_values("delta_anysat", ascending=False)
    build_sheet(sub, cat)
 
print(f"\nFatto. I mosaici sono in: {OUT_DIR}/")
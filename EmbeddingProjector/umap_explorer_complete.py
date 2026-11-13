#!/usr/bin/env python3
"""
UMAP Embedding Explorer — CON heatmap (anomaly score PatchCore)

Uso:
    conda activate embeddingprojector
    streamlit run umap_explorer_complete.py

METODO HEATMAP (come il codice del predecessore)
------------------------------------------------
Le heatmap NON si ricostruiscono dalle feature: i punteggi per-patch sono gia'
salvati in un CSV di risultati PatchCore con colonne:
    image_name , patch_index , patch_score
La heatmap si genera al volo:
    filtra per image_name  ->  normalizza patch_score  ->  ordina per patch_index
    ->  reshape a griglia (sqrt(N) x sqrt(N))  ->  colormap.

Serve un CSV PatchCore PER OGNI backbone/variante: vedi PATCH_CSVS sotto.
Il match e':   image_name  ==  <label>.pt   (es. floga_00123_post.pt)
"""

import os
import sys
from io import BytesIO
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib
matplotlib.use("Agg")          # backend non interattivo, sicuro dentro Streamlit
import matplotlib.pyplot as plt
from PIL import Image
from streamlit_plotly_events2 import plotly_events

# Riusa DIRETTAMENTE (stesso file, stesso codice, non una riscrittura) la
# funzione di upsampling di patchcore_localization_figures.py, cosi' la
# heatmap e' numericamente identica a quella dello script di riferimento.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchcore_localization_figures import (  # noqa: E402
    upsample_scoremap, load_activefire_mask, load_activefire_baby_mask,
)
# ActiveFire_baby usa maschere .bin (via manifest.csv), NON i .tif multi-
# annotatore del vecchio ActiveFire: riusa load_manifest da pixel_level_metrics.py
# (stessa fonte usata per le metriche pixel-level gia' calcolate).
from pixel_level_metrics import load_manifest  # noqa: E402

# ============================================================
# CONFIG
# ============================================================

# Tutto e' annidato per DATASET ("floga" / "activefire"): stessi 4 backbone,
# ma UniverSat su ActiveFire ha per ora SOLO "frozen" (il finetuning sono
# ancora esperimenti in corso, non pronti).
UMAP_CSVS = {
    "floga": {
        "anysat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_finetuned.csv",
        },
        "hyperfree": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_finetuned.csv",
        },
        "copernicus": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_finetuned.csv",
        },
        "universat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_floga_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_floga_finetuned.csv",
        },
    },
    "activefire": {
        "anysat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_finetuned.csv",
        },
        "hyperfree": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_finetuned.csv",
        },
        "copernicus": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_finetuned.csv",
        },
        "universat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_finetuned.csv",
        },
    },
    # ActiveFire_baby: hyperfree e copernicus hanno frozen+finetuned; UniverSat
    # per ora solo "frozen" (l'unico pronto su questo dataset). Niente AnySat
    # per ora (non richiesto). Generati da generate_umap_frozen.py --dataset activefire_baby.
    "activefire_baby": {
        "anysat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_baby_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_baby_finetuned.csv",
        },
        "hyperfree": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_baby_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_baby_finetuned.csv",
        },
        "copernicus": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_baby_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_baby_finetuned.csv",
        },
        "universat": {
            "frozen":    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_baby_frozen.csv",
            "finetuned": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_baby_finetuned.csv",
        },
    },
}

# --- CSV PatchCore con i punteggi per-patch (i file *_patches.csv dentro random/)
#     UNO per dataset/backbone/variante. Metti None se non disponibile.
#     Nota: copernicus frozen e hyperfree finetuned (floga): verifica il path
#     se la heatmap non appare (ci sono piu' cartelle risultati simili).
PATCH_CSVS = {
    "floga": {
        "anysat": {
            "frozen":    "/home/ndepalma/anysat_results/flogatest_anysat_baseline/random/0.1_patches.csv",
            "finetuned": "/home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1_patches.csv",
        },
        "hyperfree": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree/random/0.1_patches.csv",
        },
        "copernicus": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/copernicusfm/baseline_copernicus_floga/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1_patches.csv",
        },
        "universat": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/universat_frozen/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/universat_finetuned/random/0.1_patches.csv",
        },
    },
    "activefire": {
        "anysat": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/activefire_frozen_anysat/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_anysat/random/0.1_patches.csv",
        },
        "hyperfree": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/activefire_frozen/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_finetuned/random/0.1_patches.csv",
        },
        "copernicus": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/activefire_frozen_copernicus/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_copernicus/random/0.1_patches.csv",
        },
        "universat": {
            "frozen":    "/data/datasets/ndepalma/patchcore/results/activefire_frozen_universat/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_universat_sep13/random/0.1_patches.csv",
        },
    },
    "activefire_baby": {
        "anysat": {
            # nuovo backbone su questo dataset: entrambi generati direttamente col fix layout .bin (hwc).
            "frozen":    "/data/datasets/ndepalma/patchcore/results/anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_anysat_l8_256_hwc/random/0.1_patches.csv",
        },
        "hyperfree": {
            # frozen rigenerato dopo fix layout .bin (hwc); vecchio path "activefire_baby_frozen_hyperfree" obsoleto.
            "frozen":    "/data/datasets/ndepalma/patchcore/results/hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_hyperfree/random/0.1_patches.csv",
        },
        "copernicus": {
            # frozen rigenerato dopo fix layout .bin (hwc); vecchio path "activefire_baby_frozen_copernicus" obsoleto.
            "frozen":    "/data/datasets/ndepalma/patchcore/results/copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_copernicus/random/0.1_patches.csv",
        },
        "universat": {
            # entrambe rigenerate dopo fix layout .bin (hwc); vecchi path "activefire_baby_frozen_universat"
            # e "activefire_baby_universat_finetuned" obsoleti.
            "frozen":    "/data/datasets/ndepalma/patchcore/results/universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc/random/0.1_patches.csv",
            "finetuned": "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_universat_hwc/random/0.1_patches.csv",
        },
    },
}
HEATMAP_CMAP = "inferno"  # stessa colormap di patchcore_localization_figures.py

RGB_DIRS = {
    "floga":            "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga",
    "activefire":       "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire",
    "activefire_baby":  "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire_baby",
}
MASK_ROOT = "/data/datasets/FLOGA/FLOGA_GT"  # solo FLOGA; ActiveFire usa load_activefire_mask

# ActiveFire_baby: maschere .bin (256x256 float32) indicizzate da manifest.csv,
# NON i .tif multi-annotatore del vecchio ActiveFire (vedi get_mask()).
MANIFEST_CSV_ACTIVEFIRE_BABY = "/data/datasets/ActiveFire_baby/manifest.csv"
DATASET_ROOT_ACTIVEFIRE_BABY = "/data/datasets/ActiveFire_baby"

DATASET_LABELS = {"floga": "FLOGA", "activefire": "ActiveFire", "activefire_baby": "ActiveFire_baby"}

# Colori per la visualizzazione "memory bank" (richiesta dalle prof): i PRE
# sono il riferimento "normale" usato da PatchCore per costruire la memory
# bank, quindi vanno mostrati come una nuvola di sfondo grigia/leggera; i
# POST normali e anomali restano blu/rosso come nello schema precedente.
GROUP_COLORS = {
    "Memory Bank (PRE)":  "#9E9E9E",
    "Normale (POST)":     "#2196F3",
    "Anomalo (POST)":     "#F44336",
    "POST (sconosciuto)": "#9C27B0",
}
GROUP_ORDER = ["Memory Bank (PRE)", "Normale (POST)", "POST (sconosciuto)", "Anomalo (POST)"]

# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(layout="wide", page_title="FLOGA UMAP Explorer")
st.title("FLOGA — UMAP Feature Space Explorer")
st.caption("Analisi comparativa dei backbone AnySat, Hyperfree, Copernicus-FM e UniverSat — dataset FLOGA, ActiveFire e ActiveFire_baby")

# ============================================================
# LOAD DATA (cached)
# ============================================================

@st.cache_data(show_spinner="Caricamento UMAP embeddings...")
def load_umap(dataset, backbone, variant):
    path = (UMAP_CSVS.get(dataset, {}).get(backbone, {}) or {}).get(variant)
    if not path or not os.path.exists(path):
        return None
    return pd.read_csv(path)


def _norm_name(x):
    """basename senza estensione: 'a/b/floga_1_post.pt' -> 'floga_1_post'."""
    return os.path.splitext(os.path.basename(str(x)))[0]


@st.cache_data(show_spinner="Caricamento patch scores...")
def load_patch_scores(dataset, backbone, variant):
    """Carica il CSV PatchCore con i punteggi per-patch (colonne auto-rilevate).

    Rinomina le colonne a image_name/patch_index/patch_score e aggiunge '_key'
    (nome normalizzato) per un match robusto con le label dell'UMAP.
    """
    path = (PATCH_CSVS.get(dataset, {}).get(backbone, {}) or {}).get(variant)
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)

    def pick(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None

    img = pick(["image_name", "image", "filename", "file", "name", "img", "sample_name"])
    idx = pick(["patch_index", "patch_id", "index", "idx", "patch"])
    sc  = pick(["patch_score", "score", "anomaly_score", "patchscore", "anomaly", "value"])
    if not (img and idx and sc):
        return None
    df = df.rename(columns={img: "image_name", idx: "patch_index", sc: "patch_score"})
    df["_key"] = df["image_name"].map(_norm_name)
    # range GLOBALE robusto (percentili 1-99 su tutto il CSV): serve a normalizzare
    # tutte le heatmap sulla stessa scala, cosi' le zone normali restano scure.
    lo, hi = np.percentile(df["patch_score"].astype(float).values, [1, 99])
    df.attrs["vmin"] = float(lo)
    df.attrs["vmax"] = float(hi)
    return df

# ============================================================
# HELPERS
# ============================================================

@st.cache_data(show_spinner="Caricamento manifest ActiveFire_baby...")
def load_activefire_baby_manifest():
    return load_manifest(Path(MANIFEST_CSV_ACTIVEFIRE_BABY))


def get_rgb(label, dataset):
    rgb_dir = RGB_DIRS.get(dataset, RGB_DIRS["floga"])
    for ext in [".png", ".jpg", ".jpeg"]:
        candidate = os.path.join(rgb_dir, label + ext)
        if os.path.exists(candidate):
            img = Image.open(candidate)
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return img
    return None


def get_mask(base_name, dataset):
    if dataset == "activefire":
        try:
            m = load_activefire_mask(base_name)
        except Exception as e:
            return None, str(e)
        if m is None:
            return None, None
        mask = (m > 0).astype("uint8") * 255
        return mask, f"{base_name} (ActiveFire GT via load_activefire_mask)"

    if dataset == "activefire_baby":
        # Maschere .bin (256x256 float32) indicizzate dal manifest.csv, NON i
        # .tif multi-annotatore del vecchio ActiveFire -- riusa direttamente
        # load_activefire_baby_mask (patchcore_localization_figures.py), che
        # a sua volta usa load_mask (pixel_level_metrics.py): stesso codice
        # gia' usato per generare le metriche pixel-level.
        try:
            manifest = load_activefire_baby_manifest()
            m = load_activefire_baby_mask(base_name, manifest, Path(DATASET_ROOT_ACTIVEFIRE_BABY))
        except Exception as e:
            return None, str(e)
        if m is None:
            return None, None
        mask = (m > 0).astype("uint8") * 255
        return mask, f"{base_name} (ActiveFire_baby GT via manifest.csv)"

    filename = base_name + "_mask.pt"
    full_path = os.path.join(MASK_ROOT, filename)
    if not os.path.exists(full_path):
        return None, None
    try:
        tensor = torch.load(full_path, map_location="cpu", weights_only=False)
        mask = tensor.cpu().numpy()
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        mask = (mask > 0).astype("uint8") * 255
        return mask, filename
    except Exception as e:
        return None, str(e)


def compute_heatmap_grid(df_patch, key):
    """Ritorna (heatmap 2D con valori RAW, stats) per un campione.

    Normalizzazione PER-IMMAGINE (percentili 2-98), stessa formula e stesso
    default (norm_mode="per-image") di patchcore_localization_figures.py.
    """
    sub = df_patch[df_patch["_key"] == key].sort_values("patch_index")
    if sub.empty:
        raise ValueError(f"nessun patch score per: {key}")

    raw = sub["patch_score"].astype(float).values

    lo, hi = np.percentile(raw, [2, 98])
    if hi <= lo:
        lo, hi = float(raw.min()), float(raw.max())

    n = len(raw)
    side = int(np.sqrt(n))
    if side * side != n:
        raise ValueError(f"numero patch {n} non e' un quadrato perfetto")

    # NIENTE riscalatura a 0-1: teniamo i punteggi RAW, come in
    # patchcore_localization_figures.py -> Normalize(vmin=lo, vmax=hi) su dati raw.
    hm = raw.reshape((side, side))

    gvmin = df_patch.attrs.get("vmin")
    gvmax = df_patch.attrs.get("vmax")
    rel_contrast = None
    if gvmin is not None and gvmax is not None and gvmax > gvmin:
        rel_contrast = float((hi - lo) / (gvmax - gvmin))

    stats = {"min": float(raw.min()), "max": float(raw.max()),
             "mean": float(raw.mean()), "std": float(raw.std()),
             "side": side, "n": n, "rel_contrast": rel_contrast,
             "vmin": lo, "vmax": hi,
             "norm": "per-immagine 2-98% (identico a patchcore_localization_figures.py)"}
    return hm, stats


def compute_change_grid(df_patch, base):
    """Mappa del CAMBIAMENTO post - pre (isola il bruciato, toglie il terreno).

    Il terreno immutato ha punteggio simile in pre e post e si cancella; il
    bruciato aumenta solo dopo l'incendio -> resta come differenza positiva.
    Usa le righe '<base>_pre' e '<base>_post' dello stesso CSV (allineate per patch).
    """
    base = str(base)
    p = df_patch[df_patch["_key"] == base + "_post"].sort_values("patch_index")
    if p.empty:
        raise ValueError(f"nessun patch score POST per: {base}")
    post = p.set_index("patch_index")["patch_score"].astype(float)

    q = df_patch[df_patch["_key"] == base + "_pre"].sort_values("patch_index")
    if q.empty:
        diff = post.values
        pre_used = False
    else:
        pre = q.set_index("patch_index")["patch_score"].astype(float)
        common = post.index.intersection(pre.index)
        diff = post.loc[common].values - pre.loc[common].values
        pre_used = True

    diff = np.clip(diff, 0.0, None)   # teniamo solo gli AUMENTI (post-incendio)
    lo, hi = np.percentile(diff, [2, 98])
    if hi <= lo:
        lo, hi = float(diff.min()), float(diff.max())
    denom = (hi - lo) if hi > lo else 1.0
    scores = np.clip((diff - lo) / denom, 0.0, 1.0)

    n = len(scores)
    side = int(np.sqrt(n))
    if side * side != n:
        raise ValueError(f"numero patch {n} non e' un quadrato perfetto")

    hm = scores.reshape((side, side))
    stats = {"min": float(diff.min()), "max": float(diff.max()),
             "mean": float(diff.mean()), "std": float(diff.std()),
             "side": side, "n": n, "rel_contrast": None, "pre_used": pre_used}
    return hm, stats


def render_standalone(hm, key, vmin, vmax, cmap=HEATMAP_CMAP):
    """Heatmap da sola, con colorbar sui valori RAW (usata se manca la RGB)."""
    fig, ax = plt.subplots()
    im = ax.imshow(hm, cmap=cmap, interpolation="bilinear", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(key, fontsize=8)
    ax.axis("off")
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    return buf


def render_overlay(rgb_img, hm, vmin, vmax, cmap=HEATMAP_CMAP, alpha=0.5, mask=None):
    """Heatmap sovrapposta alla RGB post; se passata, disegna il contorno GT.

    Stesso stile di patchcore_localization_figures.py: colormap inferno, valori
    RAW (vmin/vmax = percentili usati per la heatmap standalone), contorno GT
    in verde lime.
    """
    rgb = np.asarray(rgb_img.convert("RGB"))
    H, W = rgb.shape[:2]
    fig, ax = plt.subplots()
    ax.imshow(rgb)
    ax.imshow(hm, cmap=cmap, alpha=alpha, vmin=vmin, vmax=vmax,
              extent=[0, W, H, 0], interpolation="bilinear")
    if mask is not None:
        m = np.asarray(Image.fromarray((mask > 0).astype("uint8") * 255)
                       .resize((W, H), Image.NEAREST))
        if m.max() > 0:
            ax.contour(m, levels=[127], colors="lime", linewidths=1.4)
    ax.axis("off")
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf


def find_heatmap_grid(df_patch, candidates):
    """Prova piu' nomi finche' trova i patch score. Ritorna (hm, stats) o (None, err)."""
    if df_patch is None:
        return None, "CSV patch-score non configurato per questo backbone/variante"
    last_err = None
    for name in candidates:
        try:
            return compute_heatmap_grid(df_patch, _norm_name(name))
        except Exception as e:
            last_err = str(e)
    return None, last_err


def add_gruppo_to_df(df_umap):
    """Aggiunge la colonna 'gruppo' per la visualizzazione memory bank:
    - PRE  -> "Memory Bank (PRE)"   (riferimento normale usato da PatchCore)
    - POST normale (anomaly_label==0) -> "Normale (POST)"
    - POST anomalo (anomaly_label==1) -> "Anomalo (POST)"
    - POST senza anomaly_label disponibile -> "POST (sconosciuto)"
    """
    df_umap = df_umap.copy()
    label = df_umap["label"].astype(str)
    is_pre = label.str.endswith("_pre")

    if "anomaly_label" in df_umap.columns:
        gruppo = np.where(
            is_pre, "Memory Bank (PRE)",
            np.where(df_umap["anomaly_label"] == 1, "Anomalo (POST)", "Normale (POST)"),
        )
    else:
        gruppo = np.where(is_pre, "Memory Bank (PRE)", "POST (sconosciuto)")

    df_umap["gruppo"] = gruppo
    return df_umap

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Controlli")

dataset = st.sidebar.selectbox(
    "Dataset", list(DATASET_LABELS.keys()),
    format_func=lambda d: DATASET_LABELS.get(d, d),
)

backbone = st.sidebar.selectbox("Backbone UMAP", list(UMAP_CSVS[dataset].keys()))

# Solo le varianti effettivamente configurate per questo dataset/backbone
# (es. UniverSat su ActiveFire ha per ora solo "frozen").
available_variants = [v for v in ["finetuned", "frozen"]
                       if v in UMAP_CSVS[dataset].get(backbone, {})]
variant = st.sidebar.radio(
    "Rete",
    available_variants,
    index=0,
    horizontal=True,
)

st.sidebar.markdown("**Punti da mostrare**")
show_memory_bank = st.sidebar.checkbox(
    "⚪ Memory Bank (PRE — riferimento normale)", value=True,
    help="I campioni PRE, usati da PatchCore come riferimento 'normale' per costruire la memory bank.",
)
show_normal = st.sidebar.checkbox("🔵 Normale (POST)", value=True)
show_anomaly = st.sidebar.checkbox("🔴 Anomalo (POST)", value=True)

show_heatmap = True  # heatmap sempre attiva

st.sidebar.markdown("**Heatmap**")
hm_overlay = st.sidebar.checkbox("Sovrapponi alla RGB post", value=True,
                                 help="Heatmap sopra l'immagine post-incendio, con il contorno "
                                      "della GT mask: vedi subito se l'anomalia cade sul bruciato.")
hm_alpha   = st.sidebar.slider("Trasparenza heatmap", 0.0, 1.0, 0.5, 0.05)

# ============================================================
# LOAD
# ============================================================

df_umap  = load_umap(dataset, backbone, variant)
df_patch = load_patch_scores(dataset, backbone, variant)

if df_umap is None:
    st.error(f"CSV UMAP non trovato per {DATASET_LABELS[dataset]} — {backbone} [{variant}].")
    st.stop()

df_umap = add_gruppo_to_df(df_umap)

# Vista "memory bank": i PRE (riferimento normale usato da PatchCore) e i
# POST (colorati per stato Normale/Anomalo) sono filtrati in base alle
# checkbox della sidebar.
selected_groups = []
if show_memory_bank:
    selected_groups.append("Memory Bank (PRE)")
if show_normal:
    selected_groups.extend(["Normale (POST)", "POST (sconosciuto)"])
if show_anomaly:
    selected_groups.append("Anomalo (POST)")
df_vis = df_umap[df_umap["gruppo"].isin(selected_groups)].copy()

# Ordine di disegno: Memory Bank per prima (sotto, sfondo), poi Normale,
# poi Anomalo per ultimo (sopra) -- cosi' si vede la distanza degli
# anomali dalla nuvola della memory bank, come chiesto dalle prof.
_rank = {g: i for i, g in enumerate(GROUP_ORDER)}
df_vis["_rank"] = df_vis["gruppo"].map(_rank).fillna(1)
df_vis = df_vis.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)

# ============================================================
# LAYOUT
# ============================================================

left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader(f"UMAP — {DATASET_LABELS[dataset]} — {backbone} [{variant}]")
    st.caption("I punti grigi (Memory Bank) sono i campioni PRE: il riferimento 'normale' che "
               "PatchCore usa per calcolare la distanza di anomalia. I punti POST sono colorati "
               "per stato: idealmente gli Anomali (rosso) si trovano piu' lontani dalla nuvola "
               "Memory Bank rispetto ai Normali (blu). Clicca un punto per i dettagli.")

    color_col = None
    if df_vis.empty:
        st.warning("Nessun dato con i filtri attuali.")
        selected_points = []
    else:
        color_col = "gruppo" if "gruppo" in df_vis.columns else None
        color_map = GROUP_COLORS if color_col else None

        fig = px.scatter(
            df_vis, x="x", y="y",
            color=color_col,
            color_discrete_map=color_map,
            hover_data=[c for c in ["label", "gruppo"] if c in df_vis.columns],
            opacity=0.6,
            title=f"UMAP — {backbone} [{variant}]",
        )
        fig.update_traces(marker=dict(size=6))

        if color_col == "gruppo":
            # Memory Bank: piccola e trasparente (nuvola di sfondo). Normale:
            # dimensione media. Anomalo: piu' grande e piena -> visivamente
            # "piu' lontana" dalla memory bank, come richiesto dalle prof.
            for tr in fig.data:
                if tr.name == "Memory Bank (PRE)":
                    tr.marker.size = 4
                    tr.marker.opacity = 0.35
                elif tr.name in ("Normale (POST)", "POST (sconosciuto)"):
                    tr.marker.size = 6
                    tr.marker.opacity = 0.7
                elif tr.name == "Anomalo (POST)":
                    tr.marker.size = 10
                    tr.marker.opacity = 1.0

        fig.update_layout(
            height=750,
            yaxis=dict(scaleanchor="x", scaleratio=1),
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="v", x=1.01, y=1),
        )

        selected_points = plotly_events(
            fig, click_event=True, hover_event=False,
            select_event=False, override_height=750,
        )

    if color_col == "gruppo":
        st.caption("**Legenda:** ⚪ Memory Bank (PRE, riferimento normale) · 🔵 Normale (POST) · "
                   "🔴 Anomalo (POST)")

# ============================================================
# PANNELLO DESTRA
# ============================================================

with right_col:
    st.subheader("Dettaglio campione")

    selected_label = None

    if selected_points:
        pt        = selected_points[0]
        curve_idx = pt.get("curveNumber", 0)
        point_idx = pt.get("pointIndex", 0)

        unique_colors = (df_vis[color_col].unique()
                         if color_col in df_vis.columns else [])
        if curve_idx < len(unique_colors):
            color_val = unique_colors[curve_idx]
            subset    = df_vis[df_vis[color_col] == color_val].reset_index(drop=True)
            if point_idx < len(subset):
                selected_label = subset.iloc[point_idx]["label"]

    if selected_label:
        base       = selected_label.replace("_pre", "").replace("_post", "")
        pre_label  = base + "_pre"
        post_label = base + "_post"

        st.markdown(f"**Campione:** `{base}`")

        # Gruppo memory-bank del POST (Normale/Anomalo rispetto al riferimento PRE)
        post_row_all = df_umap[df_umap["label"] == post_label]
        if not post_row_all.empty and "gruppo" in post_row_all.columns:
            g = post_row_all.iloc[0]["gruppo"]
            g_color = GROUP_COLORS.get(g, "#888888")
            st.markdown(
                f"**Gruppo (POST):** <span style='color:{g_color};"
                f"font-weight:bold'>{g}</span>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # --- RGB PRE / POST ---
        st.markdown("#### Immagini RGB")
        col_pre, col_post = st.columns(2)

        pre_img  = get_rgb(pre_label, dataset)
        post_img = get_rgb(post_label, dataset)

        with col_pre:
            st.caption("PRE incendio")
            if pre_img:
                st.image(pre_img, use_container_width=True)
            else:
                st.info("RGB non disponibile")

        with col_post:
            st.caption("POST incendio")
            if post_img:
                st.image(post_img, use_container_width=True)
            else:
                st.info("RGB non disponibile")

        st.markdown("---")

        # --- GROUND TRUTH MASK  +  ANOMALY HEATMAP (affiancate) ---
        st.markdown("#### Ground Truth")
        col_gt, col_hm = st.columns(2)

        with col_gt:
            st.caption("Ground Truth mask")
            mask, mask_file = get_mask(base, dataset)
            if mask is not None:
                st.image(mask.astype("float32") / 255.0,
                         use_container_width=True)
            else:
                st.info("Nessuna mask disponibile")

        with col_hm:
            st.caption(f"Heatmap anomalia post ({backbone} [{variant}])")

            # Come in patchcore_localization_figures.py: la heatmap si mostra
            # SOLO per campioni POST anomali (anomaly_label == 1). Per i normali
            # non c'e' nulla da localizzare, quindi non la calcoliamo nemmeno.
            post_row = df_umap[df_umap["label"] == post_label]
            is_anomalous = (
                not post_row.empty
                and "anomaly_label" in post_row.columns
                and int(post_row.iloc[0]["anomaly_label"]) == 1
            )

            if not is_anomalous:
                st.info(
                    "Nessuna heatmap: campione normale (nessuna anomalia da "
                    "localizzare) — stessa convenzione di patchcore_localization_figures.py."
                )
            else:
                # image_name nel CSV PatchCore = <label>.pt ; provo POST poi label/base
                candidates = [
                    post_label + ".pt", post_label,
                    selected_label + ".pt", selected_label,
                    base + ".pt", base,
                ]
                hm, info = find_heatmap_grid(df_patch, candidates)
                if hm is not None:
                    vmin_plot, vmax_plot = info["vmin"], info["vmax"]
                    # Upsampling della griglia piccola alla risoluzione piena:
                    # STESSA funzione (importata, non riscritta) usata da
                    # patchcore_localization_figures.py.
                    target_hw = mask.shape if mask is not None else (256, 256)
                    heat_full = upsample_scoremap(hm, target_hw, mode="bilinear")
                    if hm_overlay and post_img is not None:
                        buf = render_overlay(post_img, heat_full, vmin_plot, vmax_plot, alpha=hm_alpha, mask=mask)
                    else:
                        buf = render_standalone(heat_full, base, vmin_plot, vmax_plot)
                    st.image(buf, use_container_width=True)
                else:
                    st.warning(f"Heatmap non disponibile: {info}")

    else:
        st.info("👆 Clicca un punto sulla mappa per vedere i dettagli")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

if "gruppo" in df_umap.columns:
    counts_g = df_umap["gruppo"].value_counts()
    present  = [g for g in GROUP_ORDER if g in counts_g.index]
    if present:
        st.markdown(
            f"**Distribuzione gruppi — intero dataset {DATASET_LABELS[dataset]} "
            f"({backbone} [{variant}]):**"
        )
        cols = st.columns(len(present))
        for i, g in enumerate(present):
            n     = int(counts_g[g])
            color = GROUP_COLORS.get(g, "#888")
            cols[i].markdown(
                f"<div style='text-align:center'>"
                f"<span style='color:{color};font-size:1.5em;font-weight:bold'>{n}</span>"
                f"<br><small>{g}</small></div>",
                unsafe_allow_html=True,
            )

# fine file

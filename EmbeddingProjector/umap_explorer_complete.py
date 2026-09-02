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
from io import BytesIO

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

# ============================================================
# CONFIG
# ============================================================

UMAP_CSVS = {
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
}

# --- CSV PatchCore con i punteggi per-patch (i file *_patches.csv dentro random/)
#     UNO per backbone/variante. Metti None se non disponibile.
#     Nota: copernicus frozen e hyperfree finetuned: verifica il path se la
#     heatmap non appare (ci sono piu' cartelle risultati simili).
PATCH_CSVS = {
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
}
HEATMAP_CMAP = "hot"     # prova anche "inferno", "jet", "turbo"

PER_SAMPLE_CSV = "/data/datasets/ndepalma/per_sample_comparison.csv"
RGB_DIR        = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"
MASK_ROOT      = "/data/datasets/FLOGA/FLOGA_GT"

CATEGORY_COLORS = {
    "facile_tutti":  "#2196F3",
    "solo_anysat":   "#4CAF50",
    "anysat_manca":  "#F44336",
    "mista":         "#FF9800",
    "nessuno_becca": "#9C27B0",
}

# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(layout="wide", page_title="FLOGA UMAP Explorer")
st.title("FLOGA — UMAP Feature Space Explorer")
st.caption("Analisi comparativa dei backbone AnySat, Hyperfree e Copernicus-FM")

# ============================================================
# LOAD DATA (cached)
# ============================================================

@st.cache_data(show_spinner="Caricamento UMAP embeddings...")
def load_umap(backbone, variant):
    path = UMAP_CSVS[backbone][variant]
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner="Caricamento categorie per-campione...")
def load_per_sample():
    if not os.path.exists(PER_SAMPLE_CSV):
        return None
    return pd.read_csv(PER_SAMPLE_CSV)


def _norm_name(x):
    """basename senza estensione: 'a/b/floga_1_post.pt' -> 'floga_1_post'."""
    return os.path.splitext(os.path.basename(str(x)))[0]


@st.cache_data(show_spinner="Caricamento patch scores...")
def load_patch_scores(backbone, variant):
    """Carica il CSV PatchCore con i punteggi per-patch (colonne auto-rilevate).

    Rinomina le colonne a image_name/patch_index/patch_score e aggiunge '_key'
    (nome normalizzato) per un match robusto con le label dell'UMAP.
    """
    path = (PATCH_CSVS.get(backbone, {}) or {}).get(variant)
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

def get_rgb(label):
    for ext in [".png", ".jpg", ".jpeg"]:
        candidate = os.path.join(RGB_DIR, label + ext)
        if os.path.exists(candidate):
            img = Image.open(candidate)
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return img
    return None


def get_mask(base_name):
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
    """Ritorna (heatmap 2D normalizzata 0-1, stats) per un campione.

    Normalizzazione PER-IMMAGINE robusta (percentili 2-98): mette in risalto il
    picco di anomalia dentro l'immagine (ideale per vedere DOVE cade), senza farsi
    schiacciare da un singolo patch estremo. Orientamento per righe (verificato).
    """
    sub = df_patch[df_patch["_key"] == key].sort_values("patch_index")
    if sub.empty:
        raise ValueError(f"nessun patch score per: {key}")

    raw = sub["patch_score"].astype(float).values
    lo, hi = np.percentile(raw, [2, 98])
    if hi <= lo:
        lo, hi = float(raw.min()), float(raw.max())
    denom = (hi - lo) if hi > lo else 1.0
    scores = np.clip((raw - lo) / denom, 0.0, 1.0)

    n = len(scores)
    side = int(np.sqrt(n))
    if side * side != n:
        raise ValueError(f"numero patch {n} non e' un quadrato perfetto")

    hm = scores.reshape((side, side))

    # contrasto dell'immagine RISPETTO al dataset: se e' piccolo, la struttura che
    # vedi e' solo rumore stirato dalla normalizzazione per-immagine (es. anysat).
    gvmin = df_patch.attrs.get("vmin")
    gvmax = df_patch.attrs.get("vmax")
    rel_contrast = None
    if gvmin is not None and gvmax is not None and gvmax > gvmin:
        rel_contrast = float((hi - lo) / (gvmax - gvmin))

    stats = {"min": float(raw.min()), "max": float(raw.max()),
             "mean": float(raw.mean()), "std": float(raw.std()),
             "side": side, "n": n, "rel_contrast": rel_contrast}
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


def render_standalone(hm, key, cmap=HEATMAP_CMAP):
    """Heatmap da sola, con colorbar (usata se manca la RGB)."""
    fig, ax = plt.subplots()
    im = ax.imshow(hm, cmap=cmap, interpolation="bilinear", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(key, fontsize=8)
    ax.axis("off")
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    return buf


def render_overlay(rgb_img, hm, cmap="jet", alpha=0.5, mask=None):
    """Heatmap sovrapposta alla RGB post; se passata, disegna il contorno GT."""
    rgb = np.asarray(rgb_img.convert("RGB"))
    H, W = rgb.shape[:2]
    fig, ax = plt.subplots()
    ax.imshow(rgb)
    ax.imshow(hm, cmap=cmap, alpha=alpha, vmin=0, vmax=1,
              extent=[0, W, H, 0], interpolation="bilinear")
    if mask is not None:
        m = np.asarray(Image.fromarray((mask > 0).astype("uint8") * 255)
                       .resize((W, H), Image.NEAREST))
        if m.max() > 0:
            ax.contour(m, levels=[127], colors="cyan", linewidths=1.3)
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


def add_category_to_df(df_umap, df_per_sample):
    if df_per_sample is None or df_umap is None:
        return df_umap

    stem_col = next((c for c in ["stem", "sample_name", "image_name", "label"]
                     if c in df_per_sample.columns), None)
    cat_col  = next((c for c in ["categoria", "category", "group"]
                     if c in df_per_sample.columns), None)

    if stem_col is None or cat_col is None:
        return df_umap

    cat_map = dict(zip(df_per_sample[stem_col].astype(str),
                       df_per_sample[cat_col].astype(str)))

    def get_cat(label):
        base = str(label).replace("_pre", "").replace("_post", "")
        return cat_map.get(base, cat_map.get(str(label), "sconosciuto"))

    df_umap = df_umap.copy()
    df_umap["categoria"] = df_umap["label"].apply(get_cat)
    return df_umap

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Controlli")

backbone = st.sidebar.selectbox("Backbone UMAP", list(UMAP_CSVS.keys()))

variant = st.sidebar.radio(
    "Rete",
    ["finetuned", "frozen"],
    index=0,
    horizontal=True,
)

show_only_anomalies = st.sidebar.checkbox("Mostra solo anomalie", value=False)

show_heatmap = True  # heatmap sempre attiva

st.sidebar.markdown("**Heatmap**")
hm_overlay = st.sidebar.checkbox("Sovrapponi alla RGB post", value=True,
                                 help="Heatmap sopra l'immagine post-incendio, con il contorno "
                                      "della GT mask: vedi subito se l'anomalia cade sul bruciato.")
hm_alpha   = st.sidebar.slider("Trasparenza heatmap", 0.0, 1.0, 0.5, 0.05)

# ============================================================
# LOAD
# ============================================================

df_umap       = load_umap(backbone, variant)
df_per_sample = load_per_sample()
df_patch      = load_patch_scores(backbone, variant)

if df_umap is None:
    st.error(f"CSV UMAP non trovato per {backbone} [{variant}].")
    st.stop()

df_umap = add_category_to_df(df_umap, df_per_sample)

# Filtri
df_vis = df_umap.copy()
if show_only_anomalies and "anomaly_label" in df_vis.columns:
    df_vis = df_vis[df_vis["anomaly_label"] == 1]

# ============================================================
# LAYOUT
# ============================================================

left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader(f"UMAP — {backbone} [{variant}]")

    if df_vis.empty:
        st.warning("Nessun dato con i filtri attuali.")
        selected_points = []
    else:
        if "categoria" in df_vis.columns:
            color_col = "categoria"
            color_map = CATEGORY_COLORS
        elif "anomaly_label" in df_vis.columns:
            # fallback: colora per anomalia (Normale vs Anomalo)
            df_vis["classe"] = df_vis["anomaly_label"].map({0: "Normale", 1: "Anomalo"})
            color_col = "classe"
            color_map = {"Normale": "#2196F3", "Anomalo": "#F44336"}
        else:
            color_col = None
            color_map = None

        if "anomaly_label" in df_vis.columns:
            df_vis = df_vis.sort_values("anomaly_label").reset_index(drop=True)

        fig = px.scatter(
            df_vis, x="x", y="y",
            color=color_col,
            color_discrete_map=color_map,
            hover_data=[c for c in ["label", "categoria", "classe"] if c in df_vis.columns],
            opacity=0.6,
            title=f"UMAP — {backbone} [{variant}] | Categoria PatchCore",
        )
        fig.update_traces(marker=dict(size=5))

        if "anomaly_label" in df_vis.columns:
            for tr in fig.data:
                if tr.name in ["1", "red", "Anomalo", "solo_anysat", "anysat_manca", "nessuno_becca"]:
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

    if df_per_sample is not None:
        st.caption("**Legenda:** 🔵 facile_tutti · 🟢 solo_anysat · 🔴 anysat_manca · 🟠 mista · 🟣 nessuno_becca")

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

        # Categoria
        if "categoria" in df_vis.columns:
            row_cat = df_vis[df_vis["label"] == selected_label]
            if not row_cat.empty:
                cat       = row_cat.iloc[0]["categoria"]
                color_hex = CATEGORY_COLORS.get(cat, "#888888")
                st.markdown(f"**Campione:** `{base}`")
                st.markdown(
                    f"**Categoria:** <span style='color:{color_hex};"
                    f"font-weight:bold'>{cat}</span>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(f"**Campione:** `{base}`")

        st.markdown("---")

        # --- RGB PRE / POST ---
        st.markdown("#### Immagini RGB")
        col_pre, col_post = st.columns(2)

        pre_img  = get_rgb(pre_label)
        post_img = get_rgb(post_label)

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
            mask, mask_file = get_mask(base)
            if mask is not None:
                st.image(mask.astype("float32") / 255.0,
                         use_container_width=True)
            else:
                st.info("Nessuna mask disponibile")

        with col_hm:
            st.caption(f"Heatmap anomalia post ({backbone} [{variant}])")
            # image_name nel CSV PatchCore = <label>.pt ; provo POST poi label/base
            candidates = [
                post_label + ".pt", post_label,
                selected_label + ".pt", selected_label,
                base + ".pt", base,
            ]
            hm, info = find_heatmap_grid(df_patch, candidates)
            if hm is not None:
                if hm_overlay and post_img is not None:
                    buf = render_overlay(post_img, hm, alpha=hm_alpha, mask=mask)
                    cap_extra = "  ·  overlay su RGB post (contorno GT in azzurro)"
                else:
                    buf = render_standalone(hm, base)
                    cap_extra = ""
                st.image(buf, use_container_width=True)
                if isinstance(info, dict):
                    flat = (info["max"] - info["min"]) < 1e-6 or info["std"] < 1e-6
                    rc = info.get("rel_contrast")
                    weak = (rc is not None) and (rc < 0.20)
                    if flat:
                        note = "  ⚠️ quasi uniforme (nessuna anomalia localizzata)"
                    elif weak:
                        note = (f"  ⚠️ contrasto debole vs dataset ({rc*100:.0f}%): "
                                "struttura probabilmente rumore, non anomalia")
                    else:
                        note = cap_extra
                    st.caption(
                        f"score raw — min {info['min']:.3f} · max {info['max']:.3f} · "
                        f"media {info['mean']:.3f} · griglia {info['side']}×{info['side']}"
                        + note
                    )
            else:
                st.warning(f"Heatmap non disponibile: {info}")

    else:
        st.info("👆 Clicca un punto sulla mappa per vedere i dettagli")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
if df_per_sample is not None and "categoria" in df_umap.columns:
    counts = df_umap[df_umap["label"].str.endswith("_post")]["categoria"].value_counts()
    st.markdown("**Distribuzione categorie (POST):**")
    cols = st.columns(len(counts))
    for i, (cat, n) in enumerate(counts.items()):
        color = CATEGORY_COLORS.get(cat, "#888")
        cols[i].markdown(
            f"<div style='text-align:center'>"
            f"<span style='color:{color};font-size:1.5em;font-weight:bold'>{n}</span>"
            f"<br><small>{cat}</small></div>",
            unsafe_allow_html=True,
        )

# fine file

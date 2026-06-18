#!/usr/bin/env python3
"""
UMAP Embedding Explorer — versione senza heatmap, immagini RGB corrette

Uso:
    conda activate embeddingprojector
    streamlit run umap_explorer_complete.py
"""

import os
import torch
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image
from streamlit_plotly_events2 import plotly_events

# ============================================================
# CONFIG
# ============================================================

UMAP_CSVS = {
    "anysat":     "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_finetuned.csv",
    "hyperfree":  "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_finetuned.csv",
    "copernicus": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_finetuned.csv",
}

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
def load_umap(backbone):
    path = UMAP_CSVS[backbone]
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner="Caricamento categorie per-campione...")
def load_per_sample():
    if not os.path.exists(PER_SAMPLE_CSV):
        return None
    return pd.read_csv(PER_SAMPLE_CSV)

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

color_mode = st.sidebar.radio(
    "Colora per",
    ["Categoria PatchCore", "Anomaly label (0/1)"],
    index=0,
)

show_only_post      = st.sidebar.checkbox("Mostra solo immagini POST", value=True)
show_only_anomalies = st.sidebar.checkbox("Mostra solo anomalie", value=False)
search_label        = st.sidebar.text_input("🔍 Cerca per label", value="")

# ============================================================
# LOAD
# ============================================================

df_umap       = load_umap(backbone)
df_per_sample = load_per_sample()

if df_umap is None:
    st.error(f"CSV UMAP non trovato per {backbone}.")
    st.stop()

df_umap = add_category_to_df(df_umap, df_per_sample)

# Filtri
df_vis = df_umap.copy()
if show_only_post:
    df_vis = df_vis[df_vis["label"].str.endswith("_post")]
if show_only_anomalies and "anomaly_label" in df_vis.columns:
    df_vis = df_vis[df_vis["anomaly_label"] == 1]
if search_label:
    df_vis = df_vis[df_vis["label"].str.contains(search_label, case=False, na=False)]

# ============================================================
# LAYOUT
# ============================================================

left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader(f"UMAP — {backbone}")

    if df_vis.empty:
        st.warning("Nessun dato con i filtri attuali.")
        selected_points = []
    else:
        if color_mode == "Categoria PatchCore" and "categoria" in df_vis.columns:
            color_col = "categoria"
            color_map = CATEGORY_COLORS
        else:
            df_vis["anomaly_str"] = (df_vis["anomaly_label"].astype(str)
                                     if "anomaly_label" in df_vis.columns else "?")
            color_col = "anomaly_str"
            color_map = {"0": "lightgray", "1": "red"}

        if "anomaly_label" in df_vis.columns:
            df_vis = df_vis.sort_values("anomaly_label").reset_index(drop=True)

        fig = px.scatter(
            df_vis, x="x", y="y",
            color=color_col,
            color_discrete_map=color_map,
            hover_data=(["label", "categoria"] if "categoria" in df_vis.columns
                        else ["label"]),
            opacity=0.6,
            title=f"UMAP — {backbone} | {color_mode}",
        )
        fig.update_traces(marker=dict(size=5))

        if "anomaly_label" in df_vis.columns:
            for tr in fig.data:
                if tr.name in ["1", "red", "solo_anysat", "anysat_manca", "nessuno_becca"]:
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

    if color_mode == "Categoria PatchCore" and df_per_sample is not None:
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

    if not selected_label and search_label and not df_vis.empty:
        selected_label = df_vis.iloc[0]["label"]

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

        # --- GROUND TRUTH MASK ---
        st.markdown("#### Ground Truth Mask")
        mask, mask_file = get_mask(base)
        if mask is not None:
            st.image(mask.astype("float32") / 255.0,
                     caption=f"GT mask: {mask_file}",
                     use_container_width=True)
        else:
            st.info("Nessuna mask disponibile")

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
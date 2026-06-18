import streamlit as st
import pandas as pd
import plotly.express as px
import os
from PIL import Image
from streamlit_plotly_events2 import plotly_events
from sklearn.metrics import silhouette_score
 
# ============================================================
# CONFIG
# ============================================================
 
CSV_PATHS = {
    "anysat":     "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_finetuned.csv",
    "hyperfree":  "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_finetuned.csv",
    "copernicus": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_finetuned.csv",
}
 
# ============================================================
# PAGE SETUP
# ============================================================
 
st.set_page_config(layout="wide")
st.title("UMAP Embedding Explorer")
 
# ============================================================
# BACKBONE SELECTOR
# ============================================================
 
backbone = st.selectbox("Seleziona Backbone", list(CSV_PATHS.keys()))
csv_path = CSV_PATHS[backbone]
 
if not os.path.exists(csv_path):
    st.error(f"CSV non trovato: {csv_path}\nLancia prima `generate_umap_all_backbones.py`.")
    st.stop()
 
df = pd.read_csv(csv_path)
df["anomaly_label"] = df["anomaly_label"].astype(str)
 
# ============================================================
# SILHOUETTE SCORE
# ============================================================
 
X = df[["x", "y"]].values
y = df["anomaly_label"].astype(int).values
 
# Silhouette requires at least 2 distinct labels and >1 sample per label
unique_labels = df["anomaly_label"].nunique()
if unique_labels >= 2 and len(df) > 1:
    score = silhouette_score(X, y, sample_size=min(5000, len(df)), random_state=42)
    st.metric(
        label="Silhouette Score (anomaly_label)",
        value=f"{score:.4f}",
        help="Più alto è (max 1.0), più separati sono i cluster normali / anomali nello spazio UMAP.",
    )
else:
    st.info("Silhouette Score non calcolabile: serve almeno un campione per classe.")
 
# ============================================================
# LAYOUT: UMAP  |  IMAGE VIEWER
# ============================================================
 
left_col, right_col = st.columns([3, 2])
 
with left_col:
    st.subheader("UMAP Projection")
 
    if not df.empty:
        df["uid"] = df["image_path"]
 
        # Anomali disegnati sopra i normali
        df = df.sort_values("anomaly_label").reset_index(drop=True)
 
        fig = px.scatter(
            df,
            x="x",
            y="y",
            color="anomaly_label",
            hover_data=["label", "split"],
            title=f"UMAP — backbone: {backbone}",
            color_discrete_map={"0": "lightgray", "1": "red"},
            opacity=0.5,
        )
        fig.update_traces(marker=dict(size=4))
        for tr in fig.data:
            if tr.name == "1":
                tr.marker.size = 9
                tr.marker.opacity = 1.0
 
        fig.update_layout(
            height=900,
            width=900,
            yaxis=dict(scaleanchor="x", scaleratio=1),
            margin=dict(l=20, r=20, t=50, b=20),
        )
 
        selected_points = plotly_events(
            fig,
            click_event=True,
            hover_event=False,
            select_event=False,
            override_height=900,
            override_width=900,
        )
    else:
        st.warning("⚠️ Nessun dato da visualizzare. Controlla il CSV.")
        selected_points = []
 
# ============================================================
# SELECTED IMAGE
# ============================================================
 
with right_col:
    st.subheader("Selected Image")
 
    if selected_points:
        pt = selected_points[0]
        point_index = pt["pointIndex"]
        cls = str(pt["curveNumber"])  # "0" = normali, "1" = anomali
 
        subset = df[df["anomaly_label"] == cls].reset_index(drop=True)
        if 0 <= point_index < len(subset):
            selected_row = subset.iloc[point_index]
            image_path = selected_row["image_path"]
            label = selected_row["label"]
            split = selected_row["split"]
 
            if isinstance(image_path, str) and os.path.exists(image_path):
                img = Image.open(image_path)
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                st.image(img, caption=f"{label} ({split})", use_container_width=False)
            else:
                st.info(f"Punto: {label} ({split}) — nessuna RGB disponibile")
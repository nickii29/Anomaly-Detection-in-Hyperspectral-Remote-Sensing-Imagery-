#!/usr/bin/env python3
import os
import torch
import pandas as pd
from tqdm import tqdm
import numpy as np
import umap
from sklearn.preprocessing import StandardScaler
 
# ============================================================
# CONFIGURATION — one entry per backbone
# ============================================================
 
BACKBONE_CONFIGS = [
    {
        "name": "anysat",
        "variants": {
            "frozen": {
                "features_folder": "/home/ndepalma/anysat_feature_frozen/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/home/ndepalma/anysat_features/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_finetuned.csv",
            },
        },
    },
    {
        "name": "hyperfree",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/hyperfree/Extracted_Features/baseline_nuova_proposta_hyperfree",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/hyperfree/Extracted_Features/finetuned_nuova_proposta_hyperfree",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_finetuned.csv",
            },
        },
    },
    {
        "name": "copernicus",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/baseline_copernicus_nuovi_split",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/finetuned_copernicus_margin100",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_finetuned.csv",
            },
        },
    },
]
 
# Shared across all backbones
LABELS_CSV = "/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"
RGB_ROOT = "../../../data/datasets/EmbeddingProjector/RGB"
 
 
# ============================================================
# HELPER
# ============================================================
 
def add_sample_record(records, all_features, split_name, base_name, image_dir, feature_path, anomaly_label=None, event=None):
    """Load one .pt feature and find its RGB, then append to records/all_features."""
    image_path = ""
    for ext in [".png", ".jpg", ".jpeg"]:
        candidate = os.path.join(image_dir, base_name + ext)
        if os.path.exists(candidate):
            image_path = os.path.abspath(candidate)
            break
 
    try:
        tensor = torch.load(feature_path)
        flat = tensor.reshape(-1).numpy().astype(np.float32)
    except Exception as e:
        print(f"⚠️  Could not load {feature_path}: {e}")
        return
 
    rec = {
        "split": split_name,
        "label": base_name,
        "image_path": image_path,
    }
    if event is not None:
        rec["event"] = event
    if anomaly_label is not None:
        rec["anomaly_label"] = int(anomaly_label)
 
    records.append(rec)
    all_features.append(flat)
 
 
def run_umap_pipeline(backbone_name, features_folder, output_csv, labels_csv, rgb_root):
    print(f"\n{'='*60}")
    print(f"  Backbone: {backbone_name.upper()}")
    print(f"{'='*60}")
 
    if not os.path.isdir(features_folder):
        print(f"❌ Features folder not found, skipping: {features_folder}")
        return
    if not os.path.isfile(labels_csv):
        print(f"❌ Labels CSV not found, skipping: {labels_csv}")
        return
 
    df = pd.read_csv(labels_csv)
    expected_cols = {"sample_name", "folder", "label"}
    if not expected_cols.issubset(df.columns):
        print(f"❌ CSV missing columns {sorted(expected_cols)}, found {list(df.columns)}")
        return
 
    print(f"📄 Loaded {len(df)} rows from {labels_csv}")
 
    records = []
    all_features = []
 
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{backbone_name} rows"):
        sample_name = row["sample_name"]
        folder = row["folder"]
        label = int(row["label"])
        base = sample_name
 
        if base.endswith("_pre"):
            event, split_name = "pre", "floga_pre"
        elif base.endswith("_post"):
            event, split_name = "post", "floga_post"
        else:
            event, split_name = "unknown", "floga_unknown"
 
        feature_path = os.path.join(features_folder, base + ".pt")
        if not os.path.exists(feature_path):
            continue
 
        image_dir = os.path.join(rgb_root, folder.lower().capitalize() + "_RGB")
 
        add_sample_record(
            records=records,
            all_features=all_features,
            split_name=split_name,
            base_name=base,
            image_dir=image_dir,
            feature_path=feature_path,
            anomaly_label=label,
            event=event,
        )
 
    if len(all_features) == 0:
        print(f"❌ No features loaded for {backbone_name}. Skipping UMAP.")
        return
 
    feature_matrix = np.stack(all_features).astype(np.float32)
    print(f"✅ Loaded {feature_matrix.shape[0]} vectors (dim={feature_matrix.shape[1]})")
 
    print("🧠 Running UMAP...")
    scaled = StandardScaler().fit_transform(feature_matrix)
    reducer = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(scaled)
    print("✅ UMAP done")
 
    for i, (x, y) in enumerate(embedding):
        records[i]["x"] = float(x)
        records[i]["y"] = float(y)
 
    df_out = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
 
    print(f"✅ Saved → {output_csv}")
    print(f"   Columns : {list(df_out.columns)}")
    print(f"   Samples : {len(df_out)}")
 
 
# ============================================================
# MAIN
# ============================================================
 
if __name__ == "__main__":
    for cfg in BACKBONE_CONFIGS:
        for variant_name, variant_cfg in cfg["variants"].items():
            run_umap_pipeline(
                backbone_name=f"{cfg['name']} [{variant_name}]",
                features_folder=variant_cfg["features_folder"],
                output_csv=variant_cfg["output_csv"],
                labels_csv=LABELS_CSV,
                rgb_root=RGB_ROOT,
            )

    print("\n🎉 All backbones (frozen + finetuned) processed.")
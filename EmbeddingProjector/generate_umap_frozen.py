#!/usr/bin/env python3
"""
generate_umap_frozen.py

Ricostruzione del generatore UMAP (pipeline BACKBONE_CONFIGS) per creare i CSV
mancanti  embedding_metadata_floga_<variant>.csv  usati dall'explorer Streamlit.

Legge i feature .pt di ciascun backbone/variante, calcola l'UMAP 2D e scrive il
CSV con le colonne che l'app si aspetta: split, label, image_path, anomaly_label,
event, x, y.

Uso:
    conda activate embeddingprojector
    # solo la variante che ti manca:
    python generate_umap_frozen.py frozen
    # oppure entrambe:
    python generate_umap_frozen.py frozen finetuned
    # default se non passi argomenti: frozen
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import umap
from sklearn.preprocessing import StandardScaler

# ============================================================
# CONFIG  (identica ai path del tuo BACKBONE_CONFIGS)
# ============================================================
BACKBONE_CONFIGS = [
    {
        "name": "anysat",
        "variants": {
            "frozen": {
                "features_folder": "/home/ndepalma/anysat_features_frozen/patch",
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

LABELS_CSV = "/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"
# path RGB: lo stesso dell'originale (relativo). Se lo lanci da un'altra
# cartella e le RGB non si trovano, e' solo estetico (image_path vuoto),
# l'UMAP viene comunque generato.
RGB_ROOT = "../../../data/datasets/EmbeddingProjector/RGB"


def add_sample_record(records, all_features, split_name, base_name,
                      image_dir, feature_path, anomaly_label=None, event=None):
    image_path = ""
    for ext in (".png", ".jpg", ".jpeg"):
        cand = os.path.join(image_dir, base_name + ext)
        if os.path.exists(cand):
            image_path = os.path.abspath(cand)
            break
    try:
        tensor = torch.load(feature_path, map_location="cpu")
        flat = tensor.reshape(-1).numpy().astype(np.float32)
    except Exception as e:
        print(f"  could not load {feature_path}: {e}")
        return
    rec = {"split": split_name, "label": base_name, "image_path": image_path}
    if event is not None:
        rec["event"] = event
    if anomaly_label is not None:
        rec["anomaly_label"] = int(anomaly_label)
    records.append(rec)
    all_features.append(flat)


def run(backbone_name, features_folder, output_csv, labels_csv, rgb_root):
    print(f"\n{'='*60}\n  {backbone_name.upper()}\n{'='*60}")
    if not os.path.isdir(features_folder):
        print(f"  [SKIP] cartella feature non trovata: {features_folder}")
        return
    if not os.path.isfile(labels_csv):
        print(f"  [SKIP] labels CSV non trovato: {labels_csv}")
        return

    df = pd.read_csv(labels_csv)
    need = {"sample_name", "folder", "label"}
    if not need.issubset(df.columns):
        print(f"  [SKIP] al CSV mancano colonne {sorted(need)}; trovate {list(df.columns)}")
        return
    print(f"  righe nel labels CSV: {len(df)}")

    records, all_features = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  loading"):
        base = str(row["sample_name"])
        folder = row["folder"]
        label = int(row["label"])
        if base.endswith("_pre"):
            event, split_name = "pre", "floga_pre"
        elif base.endswith("_post"):
            event, split_name = "post", "floga_post"
        else:
            event, split_name = "unknown", "floga_unknown"
        fpath = os.path.join(features_folder, base + ".pt")
        if not os.path.exists(fpath):
            continue
        image_dir = os.path.join(rgb_root, str(folder).lower().capitalize() + "_RGB")
        add_sample_record(records, all_features, split_name, base,
                          image_dir, fpath, anomaly_label=label, event=event)

    if not all_features:
        print("  [SKIP] nessun feature .pt caricato: niente CSV. "
              "Controlla che i .pt frozen esistano in features_folder.")
        return

    X = np.stack(all_features).astype(np.float32)
    print(f"  caricati {X.shape[0]} vettori (dim={X.shape[1]}) -> UMAP...")
    Xs = StandardScaler().fit_transform(X)
    emb = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.1,
                    random_state=42).fit_transform(Xs)
    for i, (x, y) in enumerate(emb):
        records[i]["x"], records[i]["y"] = float(x), float(y)

    out = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"  [OK] salvato -> {output_csv}  ({len(out)} righe, colonne: {list(out.columns)})")


if __name__ == "__main__":
    variants = sys.argv[1:] or ["frozen"]
    print("Varianti da generare:", variants)
    for cfg in BACKBONE_CONFIGS:
        for v in variants:
            if v not in cfg["variants"]:
                print(f"[warn] {cfg['name']}: variante '{v}' non configurata, salto")
                continue
            vc = cfg["variants"][v]
            run(f"{cfg['name']} [{v}]", vc["features_folder"],
                vc["output_csv"], LABELS_CSV, RGB_ROOT)
    print("\nFatto.")

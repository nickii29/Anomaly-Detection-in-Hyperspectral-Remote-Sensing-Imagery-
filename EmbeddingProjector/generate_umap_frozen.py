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
FLOGA_BACKBONE_CONFIGS = [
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
    {
        "name": "universat",
        "variants": {
            "frozen": {
                "features_folder": "/home/ndepalma/universat_features/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_floga_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/home/ndepalma/universat_features_finetuned/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_floga_finetuned.csv",
            },
        },
    },
]

LABELS_CSV = "/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"
# path RGB: lo stesso dell'originale (relativo). Se lo lanci da un'altra
# cartella e le RGB non si trovano, e' solo estetico (image_path vuoto),
# l'UMAP viene comunque generato.
RGB_ROOT = "../../../data/datasets/EmbeddingProjector/RGB"

# ============================================================
# CONFIG ActiveFire (stessi 4 backbone di FLOGA; UniverSat ha SOLO "frozen":
# il finetuning sono ancora esperimenti in corso, non pronti)
# ============================================================
ACTIVEFIRE_BACKBONE_CONFIGS = [
    {
        "name": "anysat",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_frozen_anysat/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_finetuned_anysat/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_finetuned.csv",
            },
        },
    },
    {
        "name": "hyperfree",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/hyperfree/Extracted_Features/activefire_frozen",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/hyperfree/Extracted_Features/activefire_finetuned",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_finetuned.csv",
            },
        },
    },
    {
        "name": "copernicus",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_frozen_copernicus",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_finetuned_copernicus",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_finetuned.csv",
            },
        },
    },
    {
        "name": "universat",
        "variants": {
            "frozen": {
                # Nota: cartella "_sep11" confermata come quella usata per i
                # risultati PatchCore gia' registrati (REGISTRY_ACTIVEFIRE).
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_frozen_universat_sep11/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_frozen.csv",
            },
            "finetuned": {
                # 47962 .pt trovati (= righe del labels CSV): estrazione completa.
                # ATTENZIONE: non esiste ancora un CSV PatchCore (0.1_patches.csv)
                # per questa combinazione, quindi l'UMAP si genera ma la heatmap
                # nell'app restera' "non configurata" finche' non lanci PatchCore.
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_finetuned_universat_sep13/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_finetuned.csv",
            },
        },
    },
]

LABELS_CSV_ACTIVEFIRE = "/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"

# ============================================================
# CONFIG ActiveFire_baby (hyperfree e copernicus hanno frozen+finetuned;
# UniverSat per ora solo "frozen" -- e' l'unico pronto su questo dataset).
# Percorsi verificati via find sul server (non indovinati): hyperfree e
# copernicus hanno i .pt FLAT dentro la cartella (niente sottocartella
# "/patch"), UniverSat invece ce l'ha -- stessa asimmetria gia' vista con
# ActiveFire normale.
# ============================================================
ACTIVEFIRE_BABY_BACKBONE_CONFIGS = [
    {
        # Nuovo backbone su questo dataset: entrambe le varianti generate direttamente
        # col fix layout .bin (hwc), nessun path vecchio da sostituire.
        "name": "anysat",
        "variants": {
            "frozen": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_frozen_anysat_l8_256_hwc/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_baby_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_finetuned_anysat_l8_256_hwc/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_activefire_baby_finetuned.csv",
            },
        },
    },
    {
        "name": "hyperfree",
        "variants": {
            "frozen": {
                # Rigenerato dopo la correzione del bug di layout .bin (hwc); vecchia
                # cartella "patchcore/features/activefire_baby_frozen_hyperfree" obsoleta.
                "features_folder": "/data/datasets/ndepalma/hyperfree/Extracted_Features/activefire_baby_frozen_hwc",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_baby_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_finetuned_hyperfree",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_activefire_baby_finetuned.csv",
            },
        },
    },
    {
        "name": "copernicus",
        "variants": {
            "frozen": {
                # Rigenerato dopo la correzione del bug di layout .bin (hwc); vecchia
                # cartella "patchcore/features/activefire_baby_frozen_copernicus" obsoleta.
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_frozen_copernicus_hwc",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_baby_frozen.csv",
            },
            "finetuned": {
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_finetuned_copernicus",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_activefire_baby_finetuned.csv",
            },
        },
    },
    {
        "name": "universat",
        "variants": {
            "frozen": {
                # Rigenerato dopo la correzione del bug di layout .bin (hwc); vecchia
                # cartella "patchcore/features/activefire_baby_frozen_universat" obsoleta.
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_frozen_universat_hwc/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_baby_frozen.csv",
            },
            "finetuned": {
                # Rigenerato dopo la correzione del bug di layout .bin (hwc); vecchia
                # cartella "patchcore/features/activefire_baby_finetuned_universat" obsoleta.
                "features_folder": "/data/datasets/ndepalma/patchcore/features/activefire_baby_finetuned_universat_hwc/patch",
                "output_csv": "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/universat/embedding_metadata_activefire_baby_finetuned.csv",
            },
        },
    },
]

LABELS_CSV_ACTIVEFIRE_BABY = "/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"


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


def run(backbone_name, features_folder, output_csv, labels_csv, rgb_root, dataset_tag="floga"):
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
            event, split_name = "pre", f"{dataset_tag}_pre"
        elif base.endswith("_post"):
            event, split_name = "post", f"{dataset_tag}_post"
        else:
            event, split_name = "unknown", f"{dataset_tag}_unknown"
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

    import gc
    X = np.stack(all_features).astype(np.float32)
    all_features.clear()
    del all_features
    gc.collect()
    print(f"  caricati {X.shape[0]} vettori (dim={X.shape[1]}) -> UMAP...")
    Xs = StandardScaler(copy=False).fit_transform(X)
    del X
    gc.collect()
    emb = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.1,
                    random_state=42, low_memory=True).fit_transform(Xs)
    del Xs
    gc.collect()
    for i, (x, y) in enumerate(emb):
        records[i]["x"], records[i]["y"] = float(x), float(y)

    out = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"  [OK] salvato -> {output_csv}  ({len(out)} righe, colonne: {list(out.columns)})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*", default=["frozen"],
                    help="es. frozen finetuned")
    ap.add_argument("--backbone", default=None,
                    help="Se passato, genera SOLO questo backbone (es. universat) "
                         "senza toccare i CSV degli altri.")
    ap.add_argument("--dataset", choices=["floga", "activefire", "activefire_baby"], default="floga",
                    help="Dataset: 'floga' (default), 'activefire' (UniverSat solo 'frozen') "
                         "o 'activefire_baby' (hyperfree/copernicus frozen+finetuned, "
                         "UniverSat solo 'frozen').")
    args = ap.parse_args()
    variants = args.variants or ["frozen"]

    if args.dataset == "activefire":
        configs, labels_csv, tag = ACTIVEFIRE_BACKBONE_CONFIGS, LABELS_CSV_ACTIVEFIRE, "activefire"
    elif args.dataset == "activefire_baby":
        configs, labels_csv, tag = ACTIVEFIRE_BABY_BACKBONE_CONFIGS, LABELS_CSV_ACTIVEFIRE_BABY, "activefire_baby"
    else:
        configs, labels_csv, tag = FLOGA_BACKBONE_CONFIGS, LABELS_CSV, "floga"

    print(f"Dataset: {args.dataset} | Varianti da generare:", variants)
    for cfg in configs:
        if args.backbone and cfg["name"] != args.backbone:
            continue
        for v in variants:
            if v not in cfg["variants"]:
                print(f"[warn] {cfg['name']}: variante '{v}' non configurata per {args.dataset}, salto")
                continue
            vc = cfg["variants"][v]
            run(f"{cfg['name']} [{v}] ({args.dataset})", vc["features_folder"],
                vc["output_csv"], labels_csv, RGB_ROOT, dataset_tag=tag)
    print("\nFatto.")

#!/usr/bin/env python3
"""
Build FLOGA train/val/test splits using paired pre/post images and write only image CSVs.

Assumptions:
- Pre files are in a folder with filenames like: <id>_pre.<ext>
- Post files are in a folder with filenames like: <id>_post.<ext>
- Burned CSV has columns: sample_name,num_burn_pixels
    * sample_name == <id> (without _pre/_post)
    * num_burn_pixels > 0  => pair is anomalous (label = 1)
    * num_burn_pixels == 0 or missing => pair is normal (label = 0)

Outputs in --out-dir (UNSUPERVISED mode, default):
    - images_train.csv
    - images_val.csv
    - images_test.csv

Outputs in SEMI-SUPERVISED mode (--semi-supervised):
    - images_train_semisupervised.csv
    - images_val_semisupervised.csv
    - images_test_semisupervised.csv

Columns:
    sample_name, folder, label

UNSUPERVISED mode (original behavior):
    - Train:
        * both pre and post have label=0 (even if the pair is anomalous)
        * train uses only NORMAL pairs
    - Val/Test:
        * pre label  = 0
        * post label = pair_label (0/1)

SEMI-SUPERVISED mode:
    - Train:
        * pre label  = 0
        * post label = pair_label (0/1)
        * includes a subset of ANOMALOUS pairs in training
    - Val/Test:
        * pre label  = 0
        * post label = pair_label (0/1)
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--pre-folder",
        type=str,
        required=True,
        help="Folder with pre-event files (<id>_pre.*).",
    )
    ap.add_argument(
        "--post-folder",
        type=str,
        required=True,
        help="Folder with post-event files (<id>_post.*).",
    )
    ap.add_argument(
        "--burned-csv",
        type=str,
        required=True,
        help="CSV with columns sample_name,num_burn_pixels.",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for the generated CSVs.",
    )
    ap.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Fraction of pairs used for train (default: 0.6). "
             "In UNSUPERVISED mode this applies to NORMAL pairs only; "
             "in SEMI-SUPERVISED mode it applies separately to normals and anomalies.",
    )
    ap.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of remaining pairs used for validation (default: 0.2).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling.",
    )
    ap.add_argument(
        "--semi-supervised",
        action="store_true",
        help=(
            "If set, create SEMI-SUPERVISED splits where a subset of anomalous pairs "
            "is included in the training set. Output CSVs are named *_semisupervised.csv."
        ),
    )
    return ap.parse_args()


def index_pairs(pre_dir: Path, post_dir: Path) -> Dict[str, Tuple[Path, Path]]:
    """
    Build mapping: sample_id -> (pre_path, post_path)
    from <id>_pre.* and <id>_post.* files.
    """
    pre_map: Dict[str, Path] = {}
    post_map: Dict[str, Path] = {}

    for p in pre_dir.iterdir():
        if not p.is_file():
            continue
        name = p.name
        if "_pre." not in name:
            continue
        base = name.split("_pre.")[0]
        pre_map[base] = p

    for p in post_dir.iterdir():
        if not p.is_file():
            continue
        name = p.name
        if "_post." not in name:
            continue
        base = name.split("_post.")[0]
        post_map[base] = p

    common = sorted(set(pre_map.keys()) & set(post_map.keys()))
    if not common:
        raise SystemExit("No matching <id>_pre.* / <id>_post.* pairs found!")

    pairs: Dict[str, Tuple[Path, Path]] = {}
    for sid in common:
        pairs[sid] = (pre_map[sid], post_map[sid])

    print(f"[INFO] Found {len(pairs)} paired samples.")
    return pairs


def load_labels(burned_csv: Path, pair_ids: List[str]) -> Dict[str, int]:
    """
    From burned CSV, infer pair-level label:
      label = 1 if num_burn_pixels > 0, else 0.

    Any pair_id not present in CSV is assumed num_burn_pixels = 0 (label=0).
    """
    label_map: Dict[str, int] = {sid: 0 for sid in pair_ids}  # default normal

    if not burned_csv.is_file():
        raise SystemExit(f"Burned CSV not found: {burned_csv}")

    with burned_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if "sample_name" not in reader.fieldnames or "num_burn_pixels" not in reader.fieldnames:
            raise SystemExit(
                f"Expected columns 'sample_name' and 'num_burn_pixels' in {burned_csv}, "
                f"found {reader.fieldnames}"
            )
        for row in reader:
            sid = row["sample_name"]
            if sid not in label_map:
                # Row does not correspond to a known pair; ignore
                continue
            try:
                n = int(row["num_burn_pixels"])
            except ValueError:
                n = 0
            if n > 0:
                label_map[sid] = 1

    num_anom = sum(1 for v in label_map.values() if v == 1)
    num_norm = len(label_map) - num_anom
    print(f"[INFO] Label stats: {num_norm} normal, {num_anom} anomalous pairs.")
    return label_map


# ------------------ SPLIT LOGIC ------------------ #

def split_pairs_unsupervised(
    pair_ids: List[str],
    labels: Dict[str, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """
    ORIGINAL SPLIT (UNSUPERVISED):

      - Train: only NORMAL pairs (label=0), fraction 'train_ratio' of normal set
      - Remaining (normals + anomalies): split into val/test with val_ratio on remaining

    Returns: (train_ids, val_ids, test_ids)
    """
    rng = random.Random(seed)

    normal_ids = [sid for sid in pair_ids if labels[sid] == 0]
    anom_ids = [sid for sid in pair_ids if labels[sid] == 1]

    rng.shuffle(normal_ids)
    rng.shuffle(anom_ids)

    n_train = int(len(normal_ids) * train_ratio)
    train_ids = normal_ids[:n_train]

    remaining_normals = normal_ids[n_train:]
    remaining = remaining_normals + anom_ids
    rng.shuffle(remaining)

    n_val = int(len(remaining) * val_ratio)
    val_ids = remaining[:n_val]
    test_ids = remaining[n_val:]

    print(f"[INFO] UNSUPERVISED split:")
    print(f"  Train normals: {len(train_ids)}")
    print(f"  Val pairs (norm+anom): {len(val_ids)}")
    print(f"  Test pairs (norm+anom): {len(test_ids)}")

    return train_ids, val_ids, test_ids

def split_pairs_semi_supervised(
    pair_ids: List[str],
    labels: Dict[str, int],
    train_ratio: float,
    val_ratio: float,   
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    rng = random.Random(seed)

    normal_ids = [sid for sid in pair_ids if labels[sid] == 0]
    anom_ids = [sid for sid in pair_ids if labels[sid] == 1]

    rng.shuffle(normal_ids)
    rng.shuffle(anom_ids)

    # --- LOGICA ORIGINALE RIPRISTINATA ---
    
    n_train_norm = int(len(normal_ids) * train_ratio)
    n_train_anom = int(len(anom_ids) * train_ratio)
    
    train_norm_ids = normal_ids[:n_train_norm]
    train_anom_ids = anom_ids[:n_train_anom]
    train_ids = train_norm_ids + train_anom_ids

    rem_norm = normal_ids[n_train_norm:]
    rem_anom = anom_ids[n_train_anom:]
    
    remaining = rem_norm + rem_anom
    rng.shuffle(remaining) 

    n_val = int(len(remaining) * val_ratio)
    val_ids = remaining[:n_val]
    test_ids = remaining[n_val:]

    print(f"[INFO] SEMI-SUPERVISED split (Ripristinato):")
    print(f"  Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_ids)}")
    return train_ids, val_ids, test_ids

# ------------------ CSV WRITING ------------------ #
def write_image_csv(
    path: Path,
    ids: List[str],
    pairs,
    labels,
    split: str,
    semi_supervised: bool,
) -> None:
    """
    - PRE (Ai) sempre label 0.
    - POST (Bi) label 0 o 1 (in base a split e modalità).
    """
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_name", "folder", "label"])

        for sid in ids:
            pre_path, post_path = pairs[sid]
            pair_label = labels[sid]

            # --- LOGICA PRE (Ai) ---
            # Sempre 0 in ogni caso (Train, Val, Test)
            pre_label = 0

            # --- LOGICA POST (Bi) ---
            if split == "train":
                if semi_supervised:
                    post_label = pair_label  # Vede le anomalie se NA
                else:
                    post_label = 0           # Modalità Unsupervised: Bi forzato a 0
            else:
                # Val/Test: Bi mantiene il suo label reale (0 o 1)
                post_label = pair_label

            pre_name = pre_path.stem
            post_name = post_path.stem

            w.writerow([pre_name, "FLOGA_PRE", pre_label])
            w.writerow([post_name, "FLOGA_POST", post_label])

def main() -> None:
    args = parse_args()

    pre_dir = Path(args.pre_folder)
    post_dir = Path(args.post_folder)
    burned_csv = Path(args.burned_csv)
    out_dir = Path(args.out_dir)

    if not pre_dir.is_dir():
        raise SystemExit(f"Pre folder does not exist: {pre_dir}")
    if not post_dir.is_dir():
        raise SystemExit(f"Post folder does not exist: {post_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Indexing paired pre/post from:\n  pre:  {pre_dir}\n  post: {post_dir}")
    pairs = index_pairs(pre_dir, post_dir)
    pair_ids = sorted(pairs.keys())

    print(f"[INFO] Loading burned info from: {burned_csv}")
    labels = load_labels(burned_csv, pair_ids)

    if args.semi_supervised:
        train_ids, val_ids, test_ids = split_pairs_semi_supervised(
            pair_ids,
            labels,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        suffix = "_semisupervised"
    else:
        train_ids, val_ids, test_ids = split_pairs_unsupervised(
            pair_ids,
            labels,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        suffix = ""

    images_train_path = out_dir / f"images_train{suffix}.csv"
    images_val_path = out_dir / f"images_val{suffix}.csv"
    images_test_path = out_dir / f"images_test{suffix}.csv"

    print(f"[INFO] Writing image-level CSVs to {out_dir} (suffix='{suffix}')")
    write_image_csv(images_train_path, train_ids, pairs, labels, split="train", semi_supervised=args.semi_supervised)
    write_image_csv(images_val_path,   val_ids,   pairs, labels, split="val",   semi_supervised=args.semi_supervised)
    write_image_csv(images_test_path,  test_ids,  pairs, labels, split="test",  semi_supervised=args.semi_supervised)

    print("[OK] Done.")
    print(f"  Image CSVs: {images_train_path}, {images_val_path}, {images_test_path}")


if __name__ == "__main__":
    main()

'''

python3 build_floga_splits.py  --pre-folder ../FLOGA_PRE  --post-folder ../FLOGA_POST  --burned-csv ../floga_burn_pixels.csv  --out-dir floga_splits  --train-ratio 0.6  --val-ratio 0.2  --seed 42  --semi-supervised

'''
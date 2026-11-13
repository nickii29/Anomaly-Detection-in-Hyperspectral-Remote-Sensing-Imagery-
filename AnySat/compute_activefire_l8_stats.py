"""[MOD-L8] NUOVO FILE: mean/std per banda di ActiveFire (10 bande Landsat-8)
per il preset 'activefire_l8' (modalita' nativa AnySat 'l8').

I .tif ActiveFire hanno 10 bande, ordine su disco:
    [B1, B2, B3, B4, B5, B6, B7, B9, B10, B11]     (manca B8 pancromatica)
Le statistiche sono calcolate su TUTTE e 10 le bande, nell'ordine su disco,
SOLO sul TRAIN (pre + post), sui valori grezzi (prima di qualunque resize).
E' esattamente la normalizzazione che ModalityInputBuilder applica dopo
(per banda su disco, prima di mettere le bande negli slot l8).

Salva un JSON che config.py legge automaticamente per il preset activefire_l8.

Uso (sul server):
    python3 compute_activefire_l8_stats.py \
        --train-csv /data/datasets/ndepalma/new_split_activefire/images_train_semisupervised.csv \
        --base-root /data/datasets/ndepalma/new_split_activefire \
        --out-json  /data/datasets/ndepalma/AnySat/stats/activefire_l8_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import List

import numpy as np
import tifffile
from tqdm import tqdm

logging.getLogger("tifffile").setLevel(logging.ERROR)

INPUT_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"]


def gather_paths(csv_path: Path, base_root: Path) -> List[Path]:
    paths: List[Path] = []
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            p = base_root / row["folder"] / f"{row['sample_name']}.tif"
            if p.is_file():
                paths.append(p)
            else:
                print(f"[WARN] Missing on disk: {p}")
    return sorted(paths)


def load_chw(path: Path) -> np.ndarray:
    """Stessa lettura di dataloader.py: restituisce [C, H, W] float64."""
    a = tifffile.imread(path).astype(np.float64)
    if a.ndim == 2:
        a = a[None]
    elif a.ndim == 3 and a.shape[0] >= a.shape[2]:   # [H, W, C] -> [C, H, W]
        a = np.moveaxis(a, -1, 0)
    return a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True, type=Path)
    ap.add_argument("--base-root", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    # [MOD-L8] bande su disco, nell'ordine dei canali (default: ActiveFire 10 bande).
    # Per ActiveFire_baby: --input-bands B7 B6 B5
    ap.add_argument("--input-bands", nargs="+", default=INPUT_BANDS)
    args = ap.parse_args()
    bands = list(args.input_bands)

    paths = gather_paths(args.train_csv, args.base_root)
    if not paths:
        raise SystemExit("Nessun file trovato: controlla --train-csv / --base-root")
    print(f"[INFO] {len(paths)} tile di train")

    first = load_chw(paths[0])
    print(f"[INFO] primo tile: shape={first.shape} min={first.min():.1f} "
          f"max={first.max():.1f} mean={first.mean():.1f}")
    if first.shape[0] != len(bands):
        raise SystemExit(f"Attese {len(bands)} bande, trovate {first.shape[0]}")

    n = 0
    s = np.zeros(len(bands))
    s2 = np.zeros(len(bands))
    for p in tqdm(paths, desc="stats"):
        x = load_chw(p).reshape(len(bands), -1)
        n += x.shape[1]
        s += x.sum(1)
        s2 += (x ** 2).sum(1)
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))

    for b, m, sd in zip(bands, mean, std):
        print(f"  {b:>4}: mean={m:12.4f}  std={sd:12.4f}")
    if np.any(std <= 0):
        raise SystemExit("[ERRORE] std nulla su qualche banda: dati costanti?")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w") as f:
        json.dump({"input_bands": bands,
                   "band_mean": [round(float(v), 4) for v in mean],
                   "band_std": [round(float(v), 4) for v in std],
                   "n_tiles": len(paths), "train_csv": str(args.train_csv)}, f, indent=2)
    print(f"[INFO] salvato {args.out_json}")


if __name__ == "__main__":
    main()

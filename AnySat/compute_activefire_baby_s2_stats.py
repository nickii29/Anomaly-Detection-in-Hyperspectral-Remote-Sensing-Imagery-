"""Compute per-band mean/std on ActiveFire_baby TRAINING data for proper AnySat
normalisation (variante a 3 canali di compute_activefire_s2_stats.py).

I .tif di ActiveFire_baby hanno SOLO 3 bande reali, nell'ordine [B12, B11, B8A]
= [2190nm SWIR2, 1610nm SWIR1, 865nm NIR] (idx 0,1,2 -- vedi
build_activefire_baby_split.py, IMG_SHAPE=(3,256,256)).

Le mappo nei 10 slot S2 di AnySat con la STESSA mappa usata a inference-time
in config.py (preset "activefire_baby_pairs"): BAND_MAP = (2,2,2,2,2,2,2,2,1,0)
-- cioe' gli slot 0..7 (visibile/red-edge, dove non abbiamo NESSUNA banda
reale vicina) prendono B8A (idx2, l'unica banda reale piu' vicina in
lunghezza d'onda), lo slot 8 prende B11 (idx1, match esatto), lo slot 9 prende
B12 (idx0, match esatto). Questo script calcola le statistiche DOPO questa
stessa permutazione, cosi' sono coerenti con la normalizzazione applicata poi
dal dataloader (qualunque sia band_fill_mode: se e' "mean" le statistiche
restano comunque valide, perche' il fill neutro sovrascrive con la media
stessa -> non altera mean/std calcolati qui).

PRIMA di lanciare la scansione completa (puo' richiedere qualche minuto),
lo script stampa min/max/mean/dtype del PRIMO file letto, cosi' hai subito un
riscontro sulla scala reale dei pixel (riflettanza ~0-1? DN grezzi tipo
migliaia, come nel preset activefire_pairs a 10 bande? qualcos'altro?) prima
di aspettare tutto il resto -- se il numero non torna, interrompi con Ctrl+C
e non serve nemmeno aspettare la fine.

Usage:
    python compute_activefire_baby_s2_stats.py \
        --train-csv /data/datasets/ndepalma/new_split_activefire_baby/images_train_semisupervised.csv \
        --base-root /data/datasets/ndepalma/new_split_activefire_baby

Stampa uno snippet da incollare in config.py per s2_mean / s2_std del preset
"activefire_baby_pairs" (sostituisce i PLACEHOLDER attuali).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import logging
import numpy as np
import tifffile
import torch
from tqdm import tqdm

logging.getLogger("tifffile").setLevel(logging.ERROR)

# STESSA mappa di config.py, preset "activefire_baby_pairs" (band_map).
# ActiveFire_baby su disco: 3 canali reali [B12, B11, B8A] = idx [0, 1, 2].
BABY_TO_S2_BAND_MAP: Tuple[int, ...] = (2, 2, 2, 2, 2, 2, 2, 2, 1, 0)
N_INPUT_BANDS = 3
BAND_NAMES = ["B2", "B3", "B4", "B5(RE~)", "B6(RE~)", "B7(RE~)", "B8", "B8a", "B11", "B12"]


def gather_paths_from_csv(csv_path: Path, base_root: Path) -> List[Path]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    paths: List[Path] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = base_root / row["folder"] / f"{row['sample_name']}.tif"
            if p.is_file():
                paths.append(p)
            else:
                print(f"[WARN] Missing: {p}")
    return sorted(paths)


def print_quick_scale_check(first_path: Path) -> None:
    """Stampa min/max/mean/dtype del primo tile RAW (prima di qualunque
    permutazione/normalizzazione), per un riscontro immediato sulla scala."""
    raw = tifffile.imread(first_path)
    print("\n=== CONTROLLO RAPIDO SCALA (primo file, dati grezzi) ===")
    print(f"  file: {first_path}")
    print(f"  shape: {raw.shape}  dtype: {raw.dtype}")
    print(f"  min={raw.min():.6f}  max={raw.max():.6f}  mean={raw.mean():.6f}")
    print(
        "  -> se questi numeri sono ~0-1, sembra riflettanza; se sono "
        "migliaia (tipo 5000-15000 come nel preset activefire_pairs a 10 "
        "bande), sembra DN grezzo sulla stessa scala. Se non torna nessuno "
        "dei due, FERMATI (Ctrl+C) prima di continuare.\n"
    )


def streaming_mean_std(paths: List[Path], band_map: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean/std using Welford-style online stats.

    Operates on the 10-channel layout (dopo band_map) so the resulting
    statistics match direttamente la normalizzazione a inference-time.
    """
    n = 0
    mean = np.zeros(10, dtype=np.float64)
    M2 = np.zeros(10, dtype=np.float64)  # sum of squared diffs from current mean

    band_idx = torch.tensor(band_map, dtype=torch.long)

    for p in tqdm(paths, desc="Scanning tiles"):
        try:
            arr = tifffile.imread(p).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Skipping {p}: {exc!r}")
            continue
        if arr.ndim == 3 and arr.shape[0] < arr.shape[2]:
            arr = np.moveaxis(arr, 0, -1)
        t = torch.from_numpy(arr).permute(2, 0, 1).float()  # [C, H, W]
        if t.ndim != 3 or t.shape[0] != N_INPUT_BANDS:
            print(f"[WARN] Unexpected shape {tuple(t.shape)} for {p} (attesi {N_INPUT_BANDS} canali)")
            continue

        # Reorder to 10-band AnySat S2 layout (duplicando B8A negli slot vuoti)
        t = t[band_idx]                              # [10, H, W]
        x = t.reshape(10, -1).numpy().astype(np.float64)  # [10, N_px]

        n_b = x.shape[1]                             # pixels in this tile
        mean_b = x.mean(axis=1)                      # [10]
        var_b = x.var(axis=1)                         # [10]
        M2_b = var_b * n_b                            # [10]

        if n == 0:
            n = n_b
            mean = mean_b
            M2 = M2_b
        else:
            n_total = n + n_b
            delta = mean_b - mean
            mean = mean + delta * (n_b / n_total)
            M2 = M2 + M2_b + (delta ** 2) * (n * n_b / n_total)
            n = n_total

    if n == 0:
        raise RuntimeError("No valid tiles were processed")

    var = M2 / n
    std = np.sqrt(var)
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=str, required=True,
                        help="CSV con colonne sample_name, folder, label "
                             "(usa lo split TRAIN di ActiveFire_baby)")
    parser.add_argument("--base-root", type=str, required=True,
                        help="Root con dentro ActiveFire_baby_PRE e ActiveFire_baby_POST")
    parser.add_argument("--skip-quick-check", action="store_true",
                         help="Salta il controllo rapido sul primo file e va dritto alla scansione completa.")
    args = parser.parse_args()

    base_root = Path(args.base_root)
    csv_path = Path(args.train_csv)
    print(f"[INFO] Reading train list from {csv_path}")
    paths = gather_paths_from_csv(csv_path, base_root)
    print(f"[INFO] Found {len(paths)} tiles for stats computation")

    if not paths:
        raise SystemExit("[ERRORE] Nessun file trovato: controlla --train-csv/--base-root")

    if not args.skip_quick_check:
        print_quick_scale_check(paths[0])

    mean, std = streaming_mean_std(paths, BABY_TO_S2_BAND_MAP)

    print("\n=== ActiveFire_baby S2 statistics (AnySat 10-channel layout) ===\n")
    for i, (m, s, name) in enumerate(zip(mean, std, BAND_NAMES)):
        print(f"  ch{i:2d} ({name:>8s}): mean={m:10.4f}  std={s:10.4f}")

    print("\nPaste this into config.py, preset 'activefire_baby_pairs' "
          "(sostituisce i due PLACEHOLDER):\n")
    mean_list = ", ".join(f"{x:.4f}" for x in mean)
    std_list = ", ".join(f"{x:.4f}" for x in std)
    print(f"    s2_mean=[{mean_list}],")
    print(f"    s2_std=[{std_list}],")


if __name__ == "__main__":
    main()

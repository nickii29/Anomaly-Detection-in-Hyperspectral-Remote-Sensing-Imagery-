"""Compute per-band mean and std on FLOGA training data for proper AnySat
normalisation.

Why this matters
----------------
The DOFA-derived FALLBACK_S2 stats in norm_stats.py are only a first guess.
For solid results we want statistics computed on the actual FLOGA distribution,
expressed in the AnySat S2 channel order (10 channels: B2, B3, B4, B5, B6, B7,
B8, B8a, B11, B12). The B8 slot is filled by duplicating B8a (since FLOGA does
not provide B8), matching the strategy used at inference time.

Usage:
    python compute_floga_s2_stats.py \
        --train-csv /path/to/images_train_semisupervised.csv \
        --base-root /path/to/FLOGA

Prints a Python snippet you can paste into config.py to override s2_mean / s2_std.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm

# Same band map as in config.py (FLOGA → AnySat S2 ordering, 9 → 10)
FLOGA_TO_S2_BAND_MAP: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 8, 6, 7)
BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8(=B8a)", "B8a", "B11", "B12"]


def gather_paths_from_csv(csv_path: Path, base_root: Path) -> List[Path]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    paths: List[Path] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = base_root / row["folder"] / f"{row['sample_name']}.pt"
            if p.is_file():
                paths.append(p)
            else:
                print(f"[WARN] Missing: {p}")
    return sorted(paths)


def streaming_mean_std(paths: List[Path], band_map: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean/std using Welford-style online stats.

    Operates on the 10-channel layout (with B8a duplicated into B8 slot) so
    the resulting statistics directly match the inference-time normalisation.
    """
    n = 0
    mean = np.zeros(10, dtype=np.float64)
    M2 = np.zeros(10, dtype=np.float64)  # sum of squared diffs from current mean

    band_idx = torch.tensor(band_map, dtype=torch.long)

    for p in tqdm(paths, desc="Scanning tiles"):
        try:
            t = torch.load(p, map_location="cpu").float()
        except Exception as exc:
            print(f"[WARN] Skipping {p}: {exc!r}")
            continue
        if t.ndim != 3 or t.shape[0] != 9:
            print(f"[WARN] Unexpected shape {tuple(t.shape)} for {p}")
            continue

        # Reorder to 10-band AnySat S2 layout (duplicating B8a into B8 slot)
        t = t[band_idx]                              # [10, H, W]
        x = t.reshape(10, -1).numpy().astype(np.float64)  # [10, N_px]

        # Update running stats per band, treating each pixel as one observation.
        # We aggregate across pixels in this tile, then merge into global stats
        # using parallel-algorithm merging.
        n_b = x.shape[1]                             # pixels in this tile
        mean_b = x.mean(axis=1)                      # [10]
        var_b = x.var(axis=1)                        # [10]
        M2_b = var_b * n_b                           # [10]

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
                        help="CSV with columns sample_name, folder, label "
                             "(use the TRAINING split for unbiased stats)")
    parser.add_argument("--base-root", type=str, required=True,
                        help="Directory containing FLOGA_PRE and FLOGA_POST subdirs")
    args = parser.parse_args()

    base_root = Path(args.base_root)
    csv_path = Path(args.train_csv)
    print(f"[INFO] Reading train list from {csv_path}")
    paths = gather_paths_from_csv(csv_path, base_root)
    print(f"[INFO] Found {len(paths)} tiles for stats computation")

    mean, std = streaming_mean_std(paths, FLOGA_TO_S2_BAND_MAP)

    print("\n=== FLOGA S2 statistics (AnySat 10-channel layout) ===\n")
    for i, (m, s, name) in enumerate(zip(mean, std, BAND_NAMES)):
        print(f"  ch{i:2d} ({name:>8s}): mean={m:10.4f}  std={s:10.4f}")

    # Print snippet ready to paste in config.py
    print("\nPaste this into config.py under BackboneConfig:\n")
    mean_list = ", ".join(f"{x:.4f}" for x in mean)
    std_list = ", ".join(f"{x:.4f}" for x in std)
    print(f"    s2_mean = [{mean_list}]")
    print(f"    s2_std  = [{std_list}]")


if __name__ == "__main__":
    main()

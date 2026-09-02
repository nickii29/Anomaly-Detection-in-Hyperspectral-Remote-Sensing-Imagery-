#!/usr/bin/env python3
"""Reduce extracted feature maps to a COMMON shape for a controlled,
capacity-matched comparison across backbones (AnySat, Copernicus, Hyperfree,
UniverSat).

Each backbone saves features as [C, H, W] .pt files (one per tile, stem =
sample_name, containing "_pre" or "_post"). This tool brings a folder of such
features to a target [C_target, h, w] by:

  1. SPATIAL pooling  H x W -> h x w   (adaptive average pooling).
     No-op if H == h. Errors if H < h (we never upsample features).

  2. CHANNEL PCA      C -> C_target     (fixed target dim, NOT variance-based).
     Fitted on the "_pre" (normal) patches of THIS backbone only, then applied
     to every file. No-op if C == C_target. Errors if C < C_target.

Why per-backbone PCA: the 256-dim (or 768-dim) subspaces of different backbones
live in different feature spaces; we are comparing downstream AD performance
(AUROC/F1), not aligning features across backbones, so each backbone gets the
best linear projection of its OWN features.

Order: pool FIRST, then fit/apply channel PCA on the pooled patches, so the PCA
reflects exactly the features the AD methods will consume.

TWO intended targets (run once per backbone folder):
  * [768, 4, 4] : AnySat vs Copernicus vs UniverSat (channels already 768 ->
                  PCA is a no-op; only spatial pooling happens for the 8x8 ones).
  * [256, 4, 4] : all four incl. Hyperfree (768 -> 256 via PCA; Hyperfree is
                  already 256 -> PCA no-op).

Output: <out-folder>/<same_filename>.pt, each [C_target, h, w] (CPU, fp32).
A small pca_<C>to<C_target>.pt (mu + projection) is also saved for reproducibility
when a channel PCA was fitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm


def list_feature_files(folder: Path) -> List[Path]:
    files = sorted(folder.rglob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt feature files found in {folder}")
    return files


def load_map(path: Path, device: torch.device) -> torch.Tensor:
    t = torch.load(path, map_location=device)
    if not isinstance(t, torch.Tensor) or t.dim() != 3:
        raise ValueError(f"{path}: expected a [C,H,W] tensor, got {type(t)} "
                         f"{tuple(t.shape) if isinstance(t, torch.Tensor) else ''}")
    return t.float()


'''
Pooling spaziale [768, 8, 8] → [768, 4, 4]
'''


def spatial_pool(t: torch.Tensor, target_hw: int) -> torch.Tensor:
    """[C,H,W] -> [C,h,w] via adaptive average pooling (no upsampling allowed)."""
    C, H, W = t.shape
    if H == target_hw and W == target_hw:
        return t
    if H < target_hw or W < target_hw:
        raise ValueError(
            f"Refusing to UPSAMPLE features: input {H}x{W} < target "
            f"{target_hw}x{target_hw}. Choose target_hw <= input side."
        )
    return F.adaptive_avg_pool2d(t.unsqueeze(0), (target_hw, target_hw)).squeeze(0)


def fit_channel_pca(
    pre_files: List[Path], target_hw: int, target_channels: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Fit a fixed-dim PCA (C -> target_channels) on pooled _pre patches.

    One pass, float64 accumulation:
        mu       = mean over patches                       [C]
        cov      = (sum(x x^T) - n mu mu^T) / (n - 1)      [C, C]
    Returns (mu[float32,C], projection[float32, C, target_channels],
             explained_variance_fraction_of_top_k).
    """
    sum_x: Optional[torch.Tensor] = None
    sum_xxT: Optional[torch.Tensor] = None
    n = 0
    C = None

    print(f"[PCA] Fitting on {len(pre_files)} _pre files "
          f"(pool->{target_hw}x{target_hw}, then {'?'}->{target_channels})...")
    for p in tqdm(pre_files, desc="PCA fit", unit="file"):
        t = spatial_pool(load_map(p, device), target_hw)      # [C,h,w]
        Ci = t.shape[0]
        if C is None:
            C = Ci
            sum_x = torch.zeros(C, dtype=torch.float64, device=device)
            sum_xxT = torch.zeros(C, C, dtype=torch.float64, device=device)
        elif Ci != C:
            raise ValueError(f"{p}: channel count {Ci} != {C} (mixed folder?)")

        x = t.view(C, -1).T.double()                          # [P, C]
        sum_x += x.sum(dim=0)
        sum_xxT += x.T @ x
        n += x.shape[0]

    if C < target_channels:
        raise ValueError(
            f"Cannot expand channels: input C={C} < target {target_channels}."
        )

    mu = sum_x / n
    cov = (sum_xxT - n * torch.outer(mu, mu)) / (n - 1)
    L, V = torch.linalg.eigh(cov)                             # ascending
    idx = torch.argsort(L, descending=True)
    L, V = L[idx], V[:, idx]
    Vk = V[:, :target_channels]                               # [C, k]

    explained = float((L[:target_channels].sum() / L.sum()).item())
    print(f"[PCA] n_patches={n}, kept {target_channels}/{C} components "
          f"-> {explained * 100:.2f}% of variance.")
    return mu.float(), Vk.float(), explained


def apply_reduction(
    files: List[Path], out_folder: Path, target_hw: int,
    target_channels: Optional[int],
    mu: Optional[torch.Tensor], Vk: Optional[torch.Tensor],
    device: torch.device,
) -> None:
    out_folder.mkdir(parents=True, exist_ok=True)
    for p in tqdm(files, desc="Reducing", unit="file"):
        t = spatial_pool(load_map(p, device), target_hw)      # [C,h,w]
        C, h, w = t.shape
        if Vk is not None:
            x = t.view(C, -1).T                               # [P, C]
            red = (x - mu) @ Vk                               # [P, k]
            out = red.T.contiguous().view(target_channels, h, w)
        else:
            out = t
        torch.save(out.detach().cpu().contiguous(), out_folder / p.name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-folder", type=str, required=True,
                    help="Folder of [C,H,W] .pt features for ONE backbone.")
    ap.add_argument("--out-folder", type=str, required=True,
                    help="Where to write the reduced [C_target,h,w] .pt files.")
    ap.add_argument("--target-hw", type=int, required=True,
                    help="Target spatial side (e.g. 4 for 4x4). No-op if input matches.")
    ap.add_argument("--target-channels", type=int, required=True,
                    help="Target channel count (e.g. 256 or 768). No-op if input matches.")
    ap.add_argument("--pre-pattern", type=str, default="_pre",
                    help="Substring identifying NORMAL files used to fit the PCA.")
    ap.add_argument("--device", type=str, default="cuda:0")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    in_folder = Path(args.in_folder)
    out_folder = Path(args.out_folder)

    files = list_feature_files(in_folder)
    probe = load_map(files[0], device)
    C_in = probe.shape[0]
    print(f"[INFO] {len(files)} files | input shape {tuple(probe.shape)} "
          f"| target [{args.target_channels}, {args.target_hw}, {args.target_hw}] "
          f"| device {device}")

    need_pca = C_in != args.target_channels
    mu = Vk = None
    if need_pca:
        pre_files = [p for p in files if args.pre_pattern in p.stem.lower()]
        if not pre_files:
            raise FileNotFoundError(
                f"No files matching '{args.pre_pattern}' to fit the PCA on. "
                f"Channel reduction {C_in}->{args.target_channels} needs normal (_pre) files."
            )
        mu, Vk, explained = fit_channel_pca(
            pre_files, args.target_hw, args.target_channels, device
        )
        pca_path = out_folder / f"pca_{C_in}to{args.target_channels}.pt"
        out_folder.mkdir(parents=True, exist_ok=True)
        torch.save({"mu": mu.cpu(), "projection": Vk.cpu(),
                    "explained_variance": explained,
                    "in_channels": C_in, "out_channels": args.target_channels},
                   pca_path)
        print(f"[INFO] Saved PCA to {pca_path}")
    else:
        print(f"[INFO] Channels already {C_in} == target; skipping PCA (spatial pool only).")

    apply_reduction(files, out_folder, args.target_hw, args.target_channels,
                    mu, Vk, device)
    print(f"[DONE] Wrote reduced features to {out_folder}")


if __name__ == "__main__":
    main()


"""
EXAMPLE RUNS (one call per backbone; PCA is fitted per-backbone on its own _pre)
-------------------------------------------------------------------------------
# ---- Target [768,4,4]  (AnySat, Copernicus, UniverSat) ----
# 768 == 768 -> no PCA, only 8x8->4x4 pooling where needed.
python3 reduce_features_common_shape.py \
  --in-folder  /home/ndepalma/universat_features/patch \
  --out-folder /home/ndepalma/reduced/universat_768x4x4 \
  --target-hw 4 --target-channels 768 --device cuda:0

# ---- Target [256,4,4]  (all four, incl. Hyperfree) ----
# 768 -> 256 via PCA fitted on _pre; Hyperfree (256) -> PCA no-op.
python3 reduce_features_common_shape.py \
  --in-folder  /home/ndepalma/universat_features/patch \
  --out-folder /home/ndepalma/reduced/universat_256x4x4 \
  --target-hw 4 --target-channels 256 --device cuda:0

# Then run the SAME PatchCore / SubspaceAD pipelines on the reduced folders,
# pointing --features-folder at /home/ndepalma/reduced/<backbone>_<shape>.
"""

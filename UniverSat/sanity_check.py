"""Sanity-check that UniverSat can be loaded and run on a single dummy tile.

Run this FIRST before extract_features.py on the full dataset.

Usage:
    python sanity_check.py
"""

from __future__ import annotations

import torch

from config import DEFAULT_CONFIG
from model import build_image_encoder


def make_dummy_batch(img_size: int = 128, device: str = "cpu") -> dict:
    B, T, C, H, W = 2, 1, 10, img_size, img_size
    s2 = torch.randn(B, T, C, H, W, dtype=torch.float32)
    dates = torch.tensor([[120]] * B, dtype=torch.long)
    return {"s2": s2.to(device), "s2_dates": dates.to(device)}


def main() -> None:
    cfg = DEFAULT_CONFIG
    cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg.extract_modes = ("patch", "dense")
    cfg.batch_size = 2
    cfg.img_size = 128

    print(f"[INFO] Device: {cfg.device}")
    print("[INFO] Building UniverSat backbone...")

    model = build_image_encoder(cfg).to(cfg.device)
    model.eval()

    print(f"[INFO] Building dummy batch (img_size={cfg.img_size})...")
    batch = make_dummy_batch(img_size=cfg.img_size, device=cfg.device)
    print(f"[INFO] Batch s2 shape: {tuple(batch['s2'].shape)}")
    print(f"[INFO] Batch s2_dates shape: {tuple(batch['s2_dates'].shape)}")

    with torch.no_grad():
        outputs = model(batch)

    if isinstance(outputs, torch.Tensor):
        outputs = {cfg.extract_modes[0]: outputs}

    for mode, t in outputs.items():
        print(f"[OK] '{mode}' output shape: {tuple(t.shape)}, dtype={t.dtype}")

    print("\n✅ Sanity check passed.")


if __name__ == "__main__":
    main()
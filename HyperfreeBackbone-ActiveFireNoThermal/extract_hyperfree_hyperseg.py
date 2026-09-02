#!/usr/bin/env python3
"""
Estrazione feature HyperFree da HyperSeg per il TEST DI INVARIANZA SPETTRALE.

Gemello di extract_universat_hyperseg.py, ma con backbone HyperFree al posto di
UniverSat, cosi' da confrontare i due modelli sullo STESSO dataset (HyperSeg).

  - HyperSeg_Full        -> iperspettrale AVIRIS, 224 bande (troncate a 220)  (rep = H)
  - HyperSeg_8bands      -> multispettrale media, 8 bande                      (rep = M, M1)
  - HyperSeg_8bands_srf  -> multispettrale SRF, 8 bande                        (rep = M, M2)

HyperFree e' channel-adaptive: gli si passa input_wavelength (in nm) e GSD, e
gestisce qualunque numero di bande. Modello FROZEN (checkpoint base), nessun
training. Salva la feature map [C,H,W] = multi_scale_feats[-1], stesso formato
usato da main.py (compatibile con spectralearth_consistency_analysis.py).

Uso (env con torch + tifffile, es. hyperfree):
    # iperspettrale (H)
    python3 extract_hyperfree_hyperseg.py --rep H \
        --in-dir /data/datasets/HyperSeg/HyperSeg_Full \
        --out-dir /data/datasets/ndepalma/hyperfree_hyperseg/H --max 500
    # multispettrale media (M1)
    python3 extract_hyperfree_hyperseg.py --rep M \
        --in-dir /data/datasets/HyperSeg/HyperSeg_8bands \
        --out-dir /data/datasets/ndepalma/hyperfree_hyperseg/M1 --max 500
    # multispettrale SRF (M2)
    python3 extract_hyperfree_hyperseg.py --rep M \
        --in-dir /data/datasets/ndepalma/HyperSeg_8bands_srf \
        --out-dir /data/datasets/ndepalma/hyperfree_hyperseg/M2 --max 500
"""

from __future__ import annotations

import os
import sys
import glob
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import tifffile
from tqdm import tqdm

# Centri (nm) delle 8 bande multispettriche, stesso ORDINE di convert_full_to_8bands.py:
# [B1,B2,B3,B4,B5,B6,B7,B8(cirrus)]. Identici a quelli usati per UniverSat.
MS8_CENTERS_NM = [443.0, 482.0, 561.5, 659.5, 865.0, 1603.5, 2200.5, 1373.5]


def build_hyperfree(root: str, ckpt: str, img_size: int, device: torch.device):
    """Costruisce l'encoder HyperFree (vit-b) e carica i pesi frozen."""
    root = os.path.abspath(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from config import BackboneConfig       # type: ignore
    from model import build_image_encoder, load_weights  # type: ignore

    config = BackboneConfig(dataset_type="floga")
    config.img_size = img_size
    encoder = build_image_encoder(config)
    encoder = load_weights(encoder, ckpt)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def main():
    ap = argparse.ArgumentParser(description="Estrazione HyperFree su HyperSeg (invarianza spettrale)")
    ap.add_argument("--rep", choices=["H", "M"], required=True,
                    help="H = iperspettrale 220 bande ; M = multispettrale 8 bande")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hyperfree-root",
                    default="/data/datasets/mbonsignore/HyperfreeBackbone-ActiveFireNoThermal/HyperFreeBackbone",
                    help="cartella con config.py e model.py di HyperFree")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint HyperFree (default: <root>/ckpt/HyperFree-b.pth)")
    ap.add_argument("--wavelengths-hyperseg",
                    default="/data/datasets/mbonsignore/HyperfreeBackbone-ActiveFireNoThermal/wavelengths_hyperseg.npy",
                    help="npy con le 220 wavelength AVIRIS (nm), per --rep H")
    ap.add_argument("--gsd", type=float, default=3.3, help="risoluzione HyperSeg (m/pixel)")
    ap.add_argument("--img-size", type=int, default=1024,
                    help="dimensione input HyperFree (default 1024, come nel pretraining)")
    ap.add_argument("--scale", type=float, default=1e-4,
                    help="fattore di scala sui pixel (uguale per H e M -> confronto equo)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max", type=int, default=0, help="0 = tutte le tile")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    ckpt = args.ckpt or os.path.join(args.hyperfree_root, "ckpt", "HyperFree-b.pth")

    if args.rep == "H":
        wl_nm = np.load(args.wavelengths_hyperseg).astype(np.float64)
    else:
        wl_nm = np.array(MS8_CENTERS_NM, dtype=np.float64)
    wl_list = wl_nm.tolist()   # HyperFree usa nm

    print(f"[INFO] rep={args.rep} | bande={len(wl_list)} | gsd={args.gsd} m | "
          f"img_size={args.img_size} | device={device}")
    print(f"[INFO] ckpt={ckpt}")

    encoder = build_hyperfree(args.hyperfree_root, ckpt, args.img_size, device)

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "**", "*.tif"), recursive=True))
    if args.max:
        tifs = tifs[:args.max]
    print(f"[INFO] {len(tifs)} tile da {args.in_dir}")

    first, saved = True, 0
    for p in tqdm(tifs, unit="tile"):
        img = tifffile.imread(p)                        # (H, W, C)
        if img.ndim != 3 or img.shape[2] < len(wl_list):
            print(f"[WARN] salto {os.path.basename(p)}: shape {img.shape} (attese >= {len(wl_list)} bande)")
            continue
        if img.shape[2] > len(wl_list):
            img = img[:, :, :len(wl_list)]              # 224 -> 220, coerente con M1/M2

        x = torch.from_numpy(np.ascontiguousarray(img).astype(np.float32)).permute(2, 0, 1)  # (C,H,W)
        H0 = x.shape[1]
        if args.img_size and (x.shape[1] != args.img_size or x.shape[2] != args.img_size):
            x = F.interpolate(x.unsqueeze(0), size=(args.img_size, args.img_size),
                              mode="bilinear", align_corners=False).squeeze(0)
        eff_gsd = args.gsd * (H0 / x.shape[1])          # GSD effettiva dopo il resize (come main.py)
        x = (x * args.scale).unsqueeze(0).to(device)    # (1, C, h, w)

        with torch.no_grad():
            multi_scale_feats = encoder(
                x,
                test_mode=True,
                input_wavelength=wl_list,
                GSD=[eff_gsd],
            )
        fmap = multi_scale_feats[-1][0].detach().cpu().contiguous()  # (C,H,W)

        if first:
            print(f"[INFO] feature shape: {tuple(fmap.shape)}")
            first = False

        stem = os.path.splitext(os.path.basename(p))[0]
        torch.save(fmap, os.path.join(args.out_dir, stem + ".pt"))
        saved += 1

    print(f"[DONE] salvate {saved} feature in {args.out_dir}")


if __name__ == "__main__":
    main()

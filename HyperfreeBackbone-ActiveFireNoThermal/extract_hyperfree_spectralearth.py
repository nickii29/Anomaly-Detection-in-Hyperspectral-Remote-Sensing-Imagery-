#!/usr/bin/env python3
"""
Estrazione feature HyperFree da un campione EnMAP/SpectralEarth (flat) per il
TEST DI INVARIANZA SPETTRALE a 3 vie, gemello di extract_hyperfree_hyperseg.py
ma adattato a EnMAP (202 bande, 7 bande Landsat, GSD 30 m).

Usa lo STESSO campione e le STESSE impostazioni dell'estrattore UniverSat, cosi'
il confronto UniverSat vs HyperFree e' sulle stesse patch.

Le 202 wavelength EnMAP vengono lette dallo script di sintesi (unica fonte).

Uso (env con torch + tifffile, es. hyperfree):
    python3 extract_hyperfree_spectralearth.py --rep H \
        --in-dir /data/datasets/ndepalma/spectralearth_sample \
        --out-dir /data/datasets/ndepalma/hyperfree_se/H --img-size 256 --device cpu
    python3 extract_hyperfree_spectralearth.py --rep M \
        --in-dir /data/datasets/ndepalma/se_div/M1 \
        --out-dir /data/datasets/ndepalma/hyperfree_se/M1 --img-size 256 --device cpu
"""

from __future__ import annotations

import os
import re
import sys
import glob
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import tifffile
from tqdm import tqdm

# Centri (nm) delle 7 bande Landsat-8, come nella sintesi EnMAP
MS7_CENTERS_NM = [443.0, 482.0, 561.5, 659.5, 865.0, 1603.5, 2200.5]


def load_enmap_wavelengths_nm(synth_script: str) -> np.ndarray:
    txt = open(synth_script).read()
    m = re.search(r"wavelengths_spectralearth\s*=\s*np\.array\(\s*(\[.*?\])", txt, re.S)
    if not m:
        raise RuntimeError(f"Non trovo 'wavelengths_spectralearth' in {synth_script}")
    return np.array(eval(m.group(1)), dtype=np.float64)


def build_hyperfree(root: str, ckpt: str, img_size: int, device: torch.device):
    root = os.path.abspath(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from config import BackboneConfig        # type: ignore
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
    ap = argparse.ArgumentParser(description="Estrazione HyperFree su EnMAP/SpectralEarth (invarianza)")
    ap.add_argument("--rep", choices=["H", "M"], required=True)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--synth-script",
                    default="/data/datasets/ndepalma/Data_Synthesis_SpectralEarth/synth_spectralearth_7bands_flat.py")
    ap.add_argument("--hyperfree-root",
                    default="/data/datasets/mbonsignore/HyperfreeBackbone-ActiveFireNoThermal/HyperFreeBackbone")
    ap.add_argument("--ckpt", default=None,
                    help="default: <root>/ckpt/HyperFree-b.pth")
    ap.add_argument("--gsd", type=float, default=30.0, help="risoluzione EnMAP (m/pixel)")
    ap.add_argument("--img-size", type=int, default=256,
                    help="dimensione input HyperFree (256 per trattabilita' su CPU)")
    ap.add_argument("--scale", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    ckpt = args.ckpt or os.path.join(args.hyperfree_root, "ckpt", "HyperFree-b.pth")

    if args.rep == "H":
        wl_nm = load_enmap_wavelengths_nm(args.synth_script)
    else:
        wl_nm = np.array(MS7_CENTERS_NM, dtype=np.float64)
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
            img = img[:, :, :len(wl_list)]

        x = torch.from_numpy(np.ascontiguousarray(img).astype(np.float32)).permute(2, 0, 1)  # (C,H,W)
        H0 = x.shape[1]
        if args.img_size and (x.shape[1] != args.img_size or x.shape[2] != args.img_size):
            x = F.interpolate(x.unsqueeze(0), size=(args.img_size, args.img_size),
                              mode="bilinear", align_corners=False).squeeze(0)
        eff_gsd = args.gsd * (H0 / x.shape[1])
        x = (x * args.scale).unsqueeze(0).to(device)

        with torch.no_grad():
            multi_scale_feats = encoder(
                x, test_mode=True, input_wavelength=wl_list, GSD=[eff_gsd],
            )
        fmap = multi_scale_feats[-1][0].detach().cpu().contiguous()   # (C,H,W)

        if first:
            print(f"[INFO] feature shape: {tuple(fmap.shape)}")
            first = False

        stem = os.path.splitext(os.path.basename(p))[0]
        torch.save(fmap, os.path.join(args.out_dir, stem + ".pt"))
        saved += 1

    print(f"[DONE] salvate {saved} feature in {args.out_dir}")


if __name__ == "__main__":
    main()

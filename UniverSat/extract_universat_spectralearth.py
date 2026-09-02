#!/usr/bin/env python3
"""
Estrazione feature UniverSat da un campione EnMAP/SpectralEarth (flat) per il
TEST DI INVARIANZA SPETTRALE a 3 vie (H iperspettrale vs M media vs M SRF).

Gemello di extract_universat_hyperseg.py, adattato a EnMAP:
  - H : 202 bande (iperspettrale)   -> --rep H
  - M : 7 bande Landsat-like        -> --rep M   (media o SRF, stesso set di centri)
GSD EnMAP = 30 m.

Le 202 wavelength EnMAP vengono LETTE dallo script di sintesi (una sola fonte).

Uso (env con torch>=2.2 + tifffile, es. hyperfree):
    python3 extract_universat_spectralearth.py --rep H \
        --in-dir /data/datasets/ndepalma/spectralearth_sample \
        --out-dir /data/datasets/ndepalma/universat_se/H --img-size 64 --device cpu
    python3 extract_universat_spectralearth.py --rep M \
        --in-dir /data/datasets/ndepalma/se_div/M1 \
        --out-dir /data/datasets/ndepalma/universat_se/M1 --img-size 64 --device cpu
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

# Centri (nm) delle 7 bande Landsat-8 (midpoint degli intervalli usati nella sintesi):
# B1..B7 = [(435,451),(452,512),(533,590),(646,673),(851,879),(1556,1651),(2107,2294)]
MS7_CENTERS_NM = [443.0, 482.0, 561.5, 659.5, 865.0, 1603.5, 2200.5]


def load_enmap_wavelengths_nm(synth_script: str) -> np.ndarray:
    """Legge 'wavelengths_spectralearth = np.array([...])' dallo script di sintesi."""
    txt = open(synth_script).read()
    m = re.search(r"wavelengths_spectralearth\s*=\s*np\.array\(\s*(\[.*?\])", txt, re.S)
    if not m:
        raise RuntimeError(f"Non trovo 'wavelengths_spectralearth' in {synth_script}")
    return np.array(eval(m.group(1)), dtype=np.float64)


def build_model(repo: str, hf_id: str, device: torch.device):
    repo = os.path.abspath(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from hubconf import UniverSat  # type: ignore
    model = UniverSat.from_pretrained(hf_id).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def main():
    ap = argparse.ArgumentParser(description="Estrazione UniverSat su EnMAP/SpectralEarth (invarianza)")
    ap.add_argument("--rep", choices=["H", "M"], required=True,
                    help="H = iperspettrale 202 bande ; M = multispettrale 7 bande")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--synth-script",
                    default="/data/datasets/ndepalma/Data_Synthesis_SpectralEarth/synth_spectralearth_7bands_flat.py",
                    help="da cui leggo le 202 wavelength EnMAP (per --rep H)")
    ap.add_argument("--universat-repo", default="/home/ndepalma/UniverSat")
    ap.add_argument("--hf-repo-id", default="g-astruc/UniverSat")
    ap.add_argument("--gsd", type=float, default=30.0, help="risoluzione EnMAP (m/pixel)")
    ap.add_argument("--patch-size-m", type=int, default=300, help="patch size in METRI")
    ap.add_argument("--output-grid", type=int, default=8, help="lato G della griglia di output")
    ap.add_argument("--img-size", type=int, default=64,
                    help="ridimensiona le patch a img_size x img_size prima dell'encode. 0 = niente resize.")
    ap.add_argument("--scale", type=float, default=1e-4,
                    help="fattore di scala sui pixel (uguale per H e M -> confronto equo)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max", type=int, default=0, help="0 = tutte")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    if args.rep == "H":
        wl_nm = load_enmap_wavelengths_nm(args.synth_script)
    else:
        wl_nm = np.array(MS7_CENTERS_NM, dtype=np.float64)
    wl_um = (wl_nm / 1000.0).tolist()
    key = "hs" if args.rep == "H" else "ms"

    print(f"[INFO] rep={args.rep} | bande={len(wl_um)} | gsd={args.gsd} m | "
          f"img_size={args.img_size} | device={device}")

    model = build_model(args.universat_repo, args.hf_repo_id, device)

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "**", "*.tif"), recursive=True))
    if args.max:
        tifs = tifs[:args.max]
    print(f"[INFO] {len(tifs)} tile da {args.in_dir}")

    first, saved = True, 0
    for p in tqdm(tifs, unit="tile"):
        img = tifffile.imread(p)                       # (H, W, C)
        if img.ndim != 3 or img.shape[2] < len(wl_um):
            print(f"[WARN] salto {os.path.basename(p)}: shape {img.shape} (attese >= {len(wl_um)} bande)")
            continue
        if img.shape[2] > len(wl_um):
            img = img[:, :, :len(wl_um)]

        x = torch.from_numpy(np.ascontiguousarray(img).astype(np.float32)).permute(2, 0, 1)  # (C,H,W)
        H0 = x.shape[1]
        if args.img_size and (x.shape[1] != args.img_size or x.shape[2] != args.img_size):
            x = F.interpolate(x.unsqueeze(0), size=(args.img_size, args.img_size),
                              mode="bilinear", align_corners=False).squeeze(0)
        eff_gsd = args.gsd * (H0 / x.shape[1])
        x = (x * args.scale).unsqueeze(0).to(device)

        data = {key: x}
        with torch.no_grad():
            feats, _ = model.encode(
                data,
                patch_size=args.patch_size_m,
                output_grid=args.output_grid,
                wavelengths={key: wl_um},
                input_res={key: eff_gsd},
                subpatches={key: 1},
            )
        B, N, D = feats.shape
        G = args.output_grid
        if N != G * G:
            raise RuntimeError(f"token count {N} != {G*G} (output_grid={G})")
        fmap = feats.reshape(B, G, G, D).permute(0, 3, 1, 2)[0].detach().cpu().contiguous()

        if first:
            print(f"[INFO] feature shape: {tuple(fmap.shape)}")
            first = False

        stem = os.path.splitext(os.path.basename(p))[0]
        torch.save(fmap, os.path.join(args.out_dir, stem + ".pt"))
        saved += 1

    print(f"[DONE] salvate {saved} feature in {args.out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Genera la versione MULTISPETTRALE-SRF a 8 bande di HyperSeg (M2) da HyperSeg_Full
(AVIRIS, 224 bande), come terza rappresentazione per il test di invarianza a 3 vie.

  - Bande 1-7: integrazione pesata con la SRF Landsat-8 (L8_B1..B7), stessa logica di
    convert_to_7bands_weighted_integration.py (SpectralEarth).
  - Banda 8 (cirrus, 1363-1384 nm): MEDIA sui canali AVIRIS nel range. Non esiste una
    curva SRF per il cirrus nel repo, ed essendo una banda stretta media ~ SRF.

Ordine bande identico a convert_full_to_8bands.py (la M1 a media): [B1..B7, B8_cirrus],
cosi' M1 e M2 sono per-banda allineate.

Le 224 lunghezze d'onda AVIRIS vengono lette dal convert a media (niente trascrizione).

Uso (env con numpy + tifffile):
    python convert_hyperseg_full_to_8bands_srf.py \
        --in-dir /data/datasets/HyperSeg/HyperSeg_Full \
        --out-dir /data/datasets/HyperSeg/HyperSeg_8bands_srf \
        --srf-dir /data/datasets/ndepalma/L8_SRF        # cartella con L8_B1.csv..L8_B7.csv
"""

from __future__ import annotations

import os
import re
import glob
import argparse

import numpy as np
import tifffile
from tqdm import tqdm

CIRRUS_RANGE_NM = (1363.0, 1384.0)   # banda 8, come nel convert a media


def load_aviris_wavelengths_nm(convert_script: str) -> np.ndarray:
    txt = open(convert_script).read()
    m = re.search(r"wavelengths_hyperseg\s*=\s*np\.array\(\s*(\[.*?\])\s*\)", txt, re.S)
    if not m:
        raise RuntimeError(f"Non trovo 'wavelengths_hyperseg' in {convert_script}")
    return np.array(eval(m.group(1)), dtype=np.float64)


def load_srf_csv(path: str):
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    wl, srf = data[:, 0], data[:, 1]
    o = np.argsort(wl)
    return wl[o], np.clip(srf[o], 0.0, None)


def main():
    ap = argparse.ArgumentParser(description="HyperSeg_Full (AVIRIS 224) -> 8 bande SRF (M2)")
    ap.add_argument("--in-dir", default="/data/datasets/HyperSeg/HyperSeg_Full")
    ap.add_argument("--out-dir", default="/data/datasets/HyperSeg/HyperSeg_8bands_srf")
    ap.add_argument("--srf-dir", required=True, help="cartella con L8_B1.csv ... L8_B7.csv")
    ap.add_argument("--convert-script", default="/data/datasets/HyperSeg/convert_full_to_8bands.py")
    ap.add_argument("--max", type=int, default=0, help="0 = tutte")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wl = load_aviris_wavelengths_nm(args.convert_script)   # (224,)
    dl = np.gradient(wl)                                   # Δλ per l'integrazione

    # SRF bande 1-7, interpolate sulla griglia AVIRIS
    srfs = []
    for b in range(1, 8):
        p = os.path.join(args.srf_dir, f"L8_B{b}.csv")
        s_wl, s = load_srf_csv(p)
        s_i = np.interp(wl, s_wl, s, left=0.0, right=0.0)
        if s_i.sum() == 0:
            raise RuntimeError(f"SRF {p}: nessun overlap con le bande AVIRIS")
        srfs.append(s_i)
    srfs = np.stack(srfs, axis=0)                          # (7, 224)

    cirrus_idx = np.where((wl >= CIRRUS_RANGE_NM[0]) & (wl <= CIRRUS_RANGE_NM[1]))[0]
    if len(cirrus_idx) == 0:
        raise RuntimeError("Nessuna banda AVIRIS nel range cirrus")
    print(f"[INFO] SRF 1-7 caricate | banda 8 (cirrus) = media su {len(cirrus_idx)} canali AVIRIS")

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "*.tif")))
    if args.max:
        tifs = tifs[:args.max]
    print(f"[INFO] {len(tifs)} tile da {args.in_dir}")

    saved = 0
    for tif in tqdm(tifs, unit="tile"):
        img = tifffile.imread(tif).astype(np.float32)     # (H, W, C)
        if img.ndim != 3 or img.shape[2] < len(wl):
            print(f"[WARN] salto {os.path.basename(tif)}: shape {img.shape} (attese >= {len(wl)} bande)")
            continue
        if img.shape[2] > len(wl):
            # tile AVIRIS a 224 bande, ma il convert a media usa le prime len(wl) (220):
            # tronco per allineare a wl / dl / SRF, coerente con M1 e con l'estrattore.
            img = img[:, :, :len(wl)]

        out = []
        for i in range(7):                                # bande 1-7 via SRF
            num = np.sum(img * (srfs[i][None, None, :] * dl[None, None, :]), axis=2)
            den = np.sum(srfs[i] * dl)
            out.append((num / den).astype(np.float32))
        out.append(img[:, :, cirrus_idx].mean(axis=2).astype(np.float32))  # banda 8 cirrus (media)
        out = np.stack(out, axis=2)                        # (H, W, 8)

        tifffile.imwrite(os.path.join(args.out_dir, os.path.basename(tif)), out)
        saved += 1

    print(f"[DONE] salvate {saved} tile 8-bande-SRF in {args.out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Genera M1 (media) e M2 (SRF) a 7 bande Landsat-8 da un campione EnMAP *flat*
(cartella con .tif a 202 bande, senza sottocartelle-scena), per il test di
invarianza spettrale a 3 vie su SpectralEarth.

  - M1: media dei canali EnMAP in ciascun intervallo di banda Landsat.
  - M2: integrazione pesata con la SRF Landsat-8 (L8_B1..B7), stessa logica di
        convert_to_7bands_weighted_integration.py.

Le 202 wavelength EnMAP sono quelle di convert_to_7bands.py (nessuna trascrizione).
Gli intervalli/curve Landsat sono gli stessi usati dal predecessore (7 bande, no cirrus).

Uso (env con numpy + tifffile):
    python3 synth_spectralearth_7bands_flat.py \
        --in-dir  /data/datasets/ndepalma/spectralearth_sample \
        --out-mean /data/datasets/ndepalma/se_div/M1 \
        --out-srf  /data/datasets/ndepalma/se_div/M2 \
        --srf-dir  /data/datasets/ndepalma/L8_SRF
"""

from __future__ import annotations

import os
import glob
import argparse

import numpy as np
import tifffile
from tqdm import tqdm

# 202 wavelength EnMAP (nm) — identiche a convert_to_7bands.py
wavelengths_spectralearth = np.array([
    418.42, 424.04, 429.46, 434.69, 439.76, 444.70, 449.54, 454.31, 459.03, 463.73, 468.41, 473.08,
    477.74, 482.41, 487.09, 491.78, 496.5, 501.24, 506.02, 510.83, 515.67, 520.55, 525.47, 530.42,
    535.42, 540.46, 545.55, 550.69, 555.87, 561.11, 566.41, 571.76, 577.17, 582.64, 588.17, 593.77,
    599.45, 605.19, 611.02, 616.92, 622.92, 628.99, 635.11, 641.29, 647.54, 653.84, 660.21, 666.64,
    673.13, 679.69, 686.32, 693.01, 699.78, 706.62, 713.52, 720.50, 727.55, 734.65, 741.83, 749.06,
    756.35, 763.70, 771.11, 778.57, 786.08, 793.64, 801.25, 808.91, 816.61, 824.36, 832.15, 839.98,
    847.85, 855.76, 863.70, 871.68, 879.69, 887.73, 895.79, 901.96, 903.87, 911.57, 911.97, 920.08,
    921.32, 928.20, 931.20, 936.34, 941.22, 944.47, 951.36, 952.61, 960.75, 961.63, 968.89, 972.02,
    977.04, 982.52, 985.19, 993.14, 993.34, 1003.88, 1014.72, 1025.66, 1036.70, 1047.84, 1059.07,
    1070.39, 1081.78, 1093.26, 1104.81, 1116.43, 1128.10, 1139.84, 1151.62, 1163.44, 1175.30,
    1187.20, 1199.11, 1211.05, 1223.00, 1234.97, 1246.94, 1258.93, 1270.92, 1282.92, 1530.29,
    1541.67, 1553.01, 1564.30, 1575.55, 1586.76, 1597.91, 1609.02, 1620.09, 1631.11, 1642.07,
    1653.00, 1663.87, 1674.70, 1685.47, 1696.20, 1706.87, 1717.50, 1728.08, 1977.08, 1986.45,
    1995.79, 2005.08, 2014.33, 2023.54, 2032.70, 2041.83, 2050.92, 2059.96, 2068.97, 2077.93,
    2086.86, 2095.74, 2104.59, 2113.40, 2122.17, 2130.90, 2139.60, 2148.26, 2156.88, 2165.47,
    2174.02, 2182.53, 2191.01, 2199.45, 2207.86, 2216.24, 2224.58, 2232.89, 2241.16, 2249.40,
    2257.61, 2265.79, 2273.93, 2282.04, 2290.12, 2298.17, 2306.19, 2314.17, 2322.13, 2330.05,
    2337.94, 2345.81, 2353.64, 2361.44, 2369.21, 2376.95, 2384.66, 2392.34, 2400.00, 2407.62,
    2415.21, 2422.78, 2430.32, 2437.82, 2445.30
], dtype=np.float64)

# Intervalli Landsat-8 (nm), 7 bande (no cirrus) — come nel convert del predecessore
LANDSAT_RANGES = [
    (435, 451), (452, 512), (533, 590), (646, 673), (851, 879), (1556, 1651), (2107, 2294),
]


def band_indices(wl, ranges):
    out = []
    for lo, hi in ranges:
        idx = np.where((wl >= lo) & (wl <= hi))[0]
        if len(idx) == 0:
            raise ValueError(f"nessuna banda EnMAP nell'intervallo {lo}-{hi} nm")
        out.append(idx)
    return out


def load_srf(path):
    d = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    w, s = d[:, 0], d[:, 1]
    o = np.argsort(w)
    return w[o], np.clip(s[o], 0.0, None)


def main():
    ap = argparse.ArgumentParser(description="EnMAP flat -> M1(media) + M2(SRF) 7 bande")
    ap.add_argument("--in-dir", required=True, help="cartella flat con .tif EnMAP (202 bande)")
    ap.add_argument("--out-mean", required=True, help="output M1 (media)")
    ap.add_argument("--out-srf", required=True, help="output M2 (SRF)")
    ap.add_argument("--srf-dir", required=True, help="cartella con L8_B1.csv..L8_B7.csv")
    args = ap.parse_args()

    os.makedirs(args.out_mean, exist_ok=True)
    os.makedirs(args.out_srf, exist_ok=True)

    wl = wavelengths_spectralearth
    dl = np.gradient(wl)
    bidx = band_indices(wl, LANDSAT_RANGES)

    srfs = []
    for b in range(1, 8):
        sw, s = load_srf(os.path.join(args.srf_dir, f"L8_B{b}.csv"))
        si = np.interp(wl, sw, s, left=0.0, right=0.0)
        if si.sum() == 0:
            raise RuntimeError(f"SRF L8_B{b}: nessun overlap con le bande EnMAP")
        srfs.append(si)
    srfs = np.stack(srfs, axis=0)   # (7, 202)
    print(f"[INFO] 7 bande Landsat | SRF caricate")

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "*.tif")))
    print(f"[INFO] {len(tifs)} patch da {args.in_dir}")

    saved = 0
    for p in tqdm(tifs, unit="patch"):
        img = tifffile.imread(p).astype(np.float32)     # (H, W, C)
        if img.ndim != 3 or img.shape[2] < len(wl):
            print(f"[WARN] salto {os.path.basename(p)}: shape {img.shape}")
            continue
        if img.shape[2] > len(wl):
            img = img[:, :, :len(wl)]

        # M1 media
        m1 = np.stack([img[:, :, g].mean(axis=2) for g in bidx], axis=2).astype(np.float32)
        tifffile.imwrite(os.path.join(args.out_mean, os.path.basename(p)), m1)

        # M2 SRF
        out = []
        for i in range(7):
            num = np.sum(img * (srfs[i][None, None, :] * dl[None, None, :]), axis=2)
            den = np.sum(srfs[i] * dl)
            out.append((num / den).astype(np.float32))
        m2 = np.stack(out, axis=2).astype(np.float32)
        tifffile.imwrite(os.path.join(args.out_srf, os.path.basename(p)), m2)
        saved += 1

    print(f"[DONE] {saved} patch -> M1={args.out_mean} | M2={args.out_srf}")


if __name__ == "__main__":
    main()

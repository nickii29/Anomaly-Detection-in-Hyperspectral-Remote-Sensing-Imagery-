#!/usr/bin/env python3
"""
Genera le versioni MULTISPETTRALI a 8 bande di HyperSeg da HyperSeg_Full
(AVIRIS, 224 canali), per il test di invarianza a 3 vie (H / M1 / M2):

  - M1 (media): ogni banda = media dei canali AVIRIS nell'intervallo Landsat.
  - M2 (SRF)  : bande 1-7 = integrazione pesata con la SRF Landsat-8 (L8_B1..B7),
                stessa logica di convert_to_7bands_weighted_integration.py
                (SpectralEarth); banda 8 (cirrus, 1363-1384 nm) = media (non c'e'
                una curva SRF per il cirrus; banda stretta -> media ~ SRF).

Ordine bande: [B1..B7, B8_cirrus], identico per M1 e M2 (allineate banda per banda).

CORREZIONI (v2):
  1) Le tile hanno 224 canali, le 220 wavelength (lette da convert_full_to_8bands.py)
     partono da 404.6 nm: i blocchi della lista sono 28/64/64/64, gli spettrometri
     AVIRIS 32/64/64/64 -> la lista corrisponde ai canali 5..224. Prima si usavano i
     canali 1..220 (sfasamento di 4 canali, ~40 nm). Ora: img[:, :, off:off+220]
     con --band-offset (default 4).
  2) La griglia AVIRIS non e' crescente (spettrometri sovrapposti): np.gradient
     dava delta-lambda negativi -> pesi negativi in B4. Ora delta-lambda e' calcolato
     sulla griglia ORDINATA e limitato a [0, 2*passo mediano].
  3) M1 viene rigenerata qui con lo stesso offset (la M1 precedente, del convert a
     media del gruppo, aveva lo stesso sfasamento).

Uso (env con numpy + tifffile):
    python convert_hyperseg_full_to_8bands_srf.py \
        --in-dir   /data/datasets/HyperSeg/HyperSeg_Full \
        --out-mean /data/datasets/ndepalma/HyperSeg_8bands_mean_v2 \
        --out-srf  /data/datasets/ndepalma/HyperSeg_8bands_srf_v2 \
        --srf-dir  /data/datasets/ndepalma/L8_SRF
"""

from __future__ import annotations

import os
import re
import glob
import argparse

import numpy as np
import tifffile
from tqdm import tqdm

# Intervalli Landsat-8 (nm): B1..B7 come per SpectralEarth, B8 = cirrus
LANDSAT_RANGES_NM = [
    (435, 451), (452, 512), (533, 590), (646, 673), (851, 879), (1556, 1651), (2107, 2294),
    (1363, 1384),
]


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


def integration_widths(wl: np.ndarray) -> np.ndarray:
    """delta-lambda per canale sulla griglia ordinata (mai negativo)."""
    order = np.argsort(wl, kind="stable")
    ws = wl[order]
    d = np.diff(ws)
    step = float(np.median(d[d > 0]))
    dl_sorted = np.clip(np.gradient(ws), 0.0, 2.0 * step)
    dl = np.empty_like(dl_sorted)
    dl[order] = dl_sorted
    return dl


def build_weights(wl: np.ndarray, srf_dir: str):
    """Matrici dei pesi (8, C): W1 = media nei range, W2 = SRF (B1..B7) + cirrus media.
    Ogni riga somma a 1. Usata anche dagli script di estrazione (sintesi al volo)."""
    dl = integration_widths(wl)
    n = len(wl)
    # pesi M1 (8, 220): media semplice nei range
    W1 = np.zeros((8, n))
    for b, (lo, hi) in enumerate(LANDSAT_RANGES_NM):
        idx = np.where((wl >= lo) & (wl <= hi))[0]
        if idx.size == 0:
            raise RuntimeError(f"nessun canale AVIRIS nel range {lo}-{hi} nm")
        W1[b, idx] = 1.0 / idx.size

    # pesi M2 (8, 220): SRF * delta-lambda normalizzati (= num/den), cirrus = media
    W2 = np.zeros((8, n))
    for b in range(7):
        s_wl, s = load_srf_csv(os.path.join(srf_dir, f"L8_B{b + 1}.csv"))
        w = np.interp(wl, s_wl, s, left=0.0, right=0.0) * dl
        if w.sum() <= 0:
            raise RuntimeError(f"SRF L8_B{b + 1}: nessun overlap con le bande AVIRIS")
        W2[b] = w / w.sum()
    W2[7] = W1[7]
    assert (W2 >= 0).all()
    return W1, W2


def main():
    ap = argparse.ArgumentParser(description="HyperSeg_Full (AVIRIS 224) -> 8 bande M1 (media) + M2 (SRF)")
    ap.add_argument("--in-dir", default="/data/datasets/HyperSeg/HyperSeg_Full")
    ap.add_argument("--out-mean", required=True, help="output M1 (media)")
    ap.add_argument("--out-srf", required=True, help="output M2 (SRF)")
    ap.add_argument("--srf-dir", required=True, help="cartella con L8_B1.csv ... L8_B7.csv")
    ap.add_argument("--convert-script", default="/data/datasets/HyperSeg/convert_full_to_8bands.py")
    ap.add_argument("--band-offset", type=int, default=4,
                    help="primo canale della tile corrispondente alla prima wavelength (4)")
    ap.add_argument("--max", type=int, default=0, help="0 = tutte")
    args = ap.parse_args()

    os.makedirs(args.out_mean, exist_ok=True)
    os.makedirs(args.out_srf, exist_ok=True)
    wl = load_aviris_wavelengths_nm(args.convert_script)   # (220,)
    n, off = len(wl), args.band_offset

    W1, W2 = build_weights(wl, args.srf_dir)
    print(f"[INFO] {n} wavelength | offset {off} (canali {off + 1}..{off + n} della tile) | "
          f"cirrus = media su {int((W1[7] > 0).sum())} canali")

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "*.tif")))
    if args.max:
        tifs = tifs[:args.max]
    print(f"[INFO] {len(tifs)} tile da {args.in_dir}")

    saved = 0
    for tif in tqdm(tifs, unit="tile"):
        name = os.path.basename(tif)
        o1, o2 = os.path.join(args.out_mean, name), os.path.join(args.out_srf, name)
        if os.path.exists(o1) and os.path.exists(o2):
            continue
        img = tifffile.imread(tif).astype(np.float32)      # (H, W, C)
        if img.ndim != 3 or img.shape[2] < off + n:
            print(f"[WARN] salto {name}: shape {img.shape} (attese >= {off + n} bande)")
            continue
        img = img[:, :, off:off + n]                        # canali allineati alle wavelength

        tifffile.imwrite(o1, np.tensordot(img, W1.T.astype(np.float32), axes=([2], [0])).astype(np.float32))
        tifffile.imwrite(o2, np.tensordot(img, W2.T.astype(np.float32), axes=([2], [0])).astype(np.float32))
        saved += 1

    print(f"[DONE] salvate {saved} tile -> M1={args.out_mean} | M2={args.out_srf}")


if __name__ == "__main__":
    main()

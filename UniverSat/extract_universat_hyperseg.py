#!/usr/bin/env python3
"""
Estrazione feature UniverSat da HyperSeg per il TEST DI INVARIANZA SPETTRALE.

HyperSeg ha la stessa scena in due versioni spettrali (stessi nomi file):
  - HyperSeg_Full   -> iperspettrale AVIRIS, 224 bande -> canali 5..224 (--band-offset 4) (rep = H)
  - HyperSeg_8bands_mean / _srf -> multispettrale Landsat-like, 8 bande (rep = M),
    rigenerate con convert_hyperseg_full_to_8bands_srf.py (versione corretta)

UniverSat e' 'spectral-agnostic': gli si passano le lunghezze d'onda come
override, e lui gestisce qualunque numero di bande. Qui:
  - modello FROZEN (from_pretrained), nessun training, nessun PatchCore
  - modalita' SNAPSHOT: data = {key: [B, C, H, W]} (niente dimensione temporale)
  - override: wavelengths / input_res / subpatches per il "sensore non visto"

Le 224 wavelength iperspettriche vengono LETTE dal convert script del gruppo
(per evitare errori di trascrizione). Le 8 multispettriche sono i centri dei
range Landsat usati in quel convert, nello stesso ordine.

Uso (env con torch + tifffile, es. hyperfree/universat):
    # iperspettrale (H)
    python extract_universat_hyperseg.py --rep H \
        --in-dir /data/datasets/HyperSeg/HyperSeg_Full \
        --out-dir /data/datasets/ndepalma/universat_hyperseg/H
    # multispettrale (M)
    python extract_universat_hyperseg.py --rep M \
        --in-dir /data/datasets/HyperSeg/HyperSeg_8bands \
        --out-dir /data/datasets/ndepalma/universat_hyperseg/M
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

# Centri (nm) delle 8 bande, nello stesso ORDINE con cui convert_full_to_8bands.py
# le impila: [B1,B2,B3,B4,B5,B6,B7,B8(cirrus)]  = medie dei range Landsat.
MS8_CENTERS_NM = [443.0, 482.0, 561.5, 659.5, 865.0, 1603.5, 2200.5, 1373.5]


def load_hyper_wavelengths_nm(convert_script: str) -> np.ndarray:
    """Legge l'array 'wavelengths_hyperseg = np.array([...])' dal convert script."""
    txt = open(convert_script).read()
    m = re.search(r"wavelengths_hyperseg\s*=\s*np\.array\(\s*(\[.*?\])\s*\)", txt, re.S)
    if not m:
        raise RuntimeError(f"Non trovo 'wavelengths_hyperseg' in {convert_script}")
    wl = np.array(eval(m.group(1)), dtype=np.float64)
    return wl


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
    ap = argparse.ArgumentParser(description="Estrazione UniverSat su HyperSeg (invarianza spettrale)")
    ap.add_argument("--rep", choices=["H", "M"], required=True,
                    help="H = iperspettrale 224 bande ; M = multispettrale 8 bande")
    ap.add_argument("--in-dir", required=True, help="cartella .tif (HyperSeg_Full o HyperSeg_8bands)")
    ap.add_argument("--out-dir", required=True, help="dove salvare le feature .pt")
    ap.add_argument("--convert-script",
                    default="/data/datasets/HyperSeg/convert_full_to_8bands.py",
                    help="da cui leggo le 224 wavelength AVIRIS (serve per --rep H)")
    ap.add_argument("--universat-repo", default="/home/ndepalma/UniverSat")
    ap.add_argument("--hf-repo-id", default="g-astruc/UniverSat")
    ap.add_argument("--gsd", type=float, default=3.3, help="risoluzione HyperSeg (m/pixel)")
    ap.add_argument("--patch-size-m", type=int, default=99, help="patch size in METRI")
    ap.add_argument("--output-grid", type=int, default=8, help="lato G della griglia di output (GxG)")
    ap.add_argument("--img-size", type=int, default=128,
                    help="ridimensiona le tile a img_size x img_size prima dell'encode "
                         "(512x512x220 satura la memoria; 128 e' come SpectralEarth). 0 = niente resize.")
    ap.add_argument("--scale", type=float, default=1e-4,
                    help="fattore di scala sui pixel (radianza -> ~riflettanza). "
                         "Stesso per H e M, quindi il confronto resta equo.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max", type=int, default=0, help="0 = tutte le tile")
    ap.add_argument("--band-offset", type=int, default=4,
                    help="solo --rep H: primo canale della tile che corrisponde alla prima delle 220 "
                         "wavelength. Le tile hanno 224 canali AVIRIS e la lista parte da 404.6 nm "
                         "(mancano i primi 4 canali ~365-395 nm) -> offset 4.")
    ap.add_argument("--synth", choices=["none", "mean", "srf"], default="none",
                    help="solo --rep M: calcola le 8 bande AL VOLO dal cubo AVIRIS (--in-dir = "
                         "HyperSeg_Full) con media (M1) o SRF (M2), senza salvare tile su disco")
    ap.add_argument("--srf-dir", default="/data/datasets/ndepalma/L8_SRF",
                    help="cartella con L8_B1.csv..L8_B7.csv (per --synth srf)")
    ap.add_argument("--synth-script",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                         "Data Synthesis", "HyperSeg",
                                         "convert_hyperseg_full_to_8bands_srf.py"),
                    help="script da cui importare build_weights()")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    if args.rep == "H":
        wl_nm = load_hyper_wavelengths_nm(args.convert_script)
    else:
        wl_nm = np.array(MS8_CENTERS_NM, dtype=np.float64)
    wl_um = (wl_nm / 1000.0).tolist()   # UniverSat usa micrometri
    key = "hs" if args.rep == "H" else "ms"

    # Sintesi al volo delle 8 bande (M1/M2) dal cubo AVIRIS: nessuna tile salvata
    W_synth = None
    if args.rep == "M" and args.synth != "none":
        import importlib.util
        spec = importlib.util.spec_from_file_location("hs_synth", args.synth_script)
        hs_synth = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hs_synth)
        W1, W2 = hs_synth.build_weights(load_hyper_wavelengths_nm(args.convert_script), args.srf_dir)
        W_synth = (W1 if args.synth == "mean" else W2).T.astype(np.float32)   # (220, 8)
        print(f"[INFO] M sintetizzata al volo ({args.synth}) dai canali "
              f"{args.band_offset + 1}..{args.band_offset + W_synth.shape[0]} di {args.in_dir}")

    print(f"[INFO] rep={args.rep} | bande={len(wl_um)} | gsd={args.gsd} m | "
          f"patch={args.patch_size_m} m | output_grid={args.output_grid} | device={device}")

    model = build_model(args.universat_repo, args.hf_repo_id, device)

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "**", "*.tif"), recursive=True))
    if args.max:
        tifs = tifs[:args.max]
    print(f"[INFO] {len(tifs)} tile da {args.in_dir}")

    first, saved = True, 0
    for p in tqdm(tifs, unit="tile"):
        if os.path.exists(os.path.join(args.out_dir, os.path.splitext(os.path.basename(p))[0] + ".pt")):
            continue                                    # gia' fatta: lo script e' riprendibile
        img = tifffile.imread(p)                       # (H, W, C)
        if W_synth is not None:                         # M al volo dal cubo AVIRIS
            off, n_ch = args.band_offset, W_synth.shape[0]
        else:                                           # H: offset ; M da tile a 8 bande: 0
            off, n_ch = (args.band_offset if args.rep == "H" else 0), len(wl_um)
        if img.ndim != 3 or img.shape[2] < off + n_ch:
            print(f"[WARN] salto {os.path.basename(p)}: shape {img.shape} (attese >= {off + n_ch} bande)")
            continue
        img = img[:, :, off:off + n_ch]                 # canali allineati alle wavelength
        if W_synth is not None:
            img = np.tensordot(img.astype(np.float32), W_synth, axes=([2], [0]))   # (H, W, 8)

        x = torch.from_numpy(np.ascontiguousarray(img).astype(np.float32)).permute(2, 0, 1)  # (C,H,W)
        H0 = x.shape[1]
        if args.img_size and (x.shape[1] != args.img_size or x.shape[2] != args.img_size):
            x = F.interpolate(x.unsqueeze(0), size=(args.img_size, args.img_size),
                              mode="bilinear", align_corners=False).squeeze(0)
        eff_gsd = args.gsd * (H0 / x.shape[1])          # risoluzione effettiva dopo il resize
        x = (x * args.scale).unsqueeze(0).to(device)    # (1, C, h, w)  snapshot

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
            raise RuntimeError(f"token count {N} != {G*G} (output_grid={G}). Controlla i parametri.")
        fmap = feats.reshape(B, G, G, D).permute(0, 3, 1, 2)[0].detach().cpu().contiguous()  # (D,G,G)

        if first:
            print(f"[INFO] feature shape: {tuple(fmap.shape)}")
            first = False

        stem = os.path.splitext(os.path.basename(p))[0]
        torch.save(fmap, os.path.join(args.out_dir, stem + ".pt"))
        saved += 1

    print(f"[DONE] salvate {saved} feature in {args.out_dir}")


if __name__ == "__main__":
    main()

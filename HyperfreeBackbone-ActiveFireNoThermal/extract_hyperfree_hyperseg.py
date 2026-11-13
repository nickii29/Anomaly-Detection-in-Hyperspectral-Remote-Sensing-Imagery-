#!/usr/bin/env python3
"""
Estrazione feature HyperFree da HyperSeg per il TEST DI INVARIANZA SPETTRALE.

Gemello di extract_universat_hyperseg.py, ma con backbone HyperFree al posto di
UniverSat, cosi' da confrontare i due modelli sullo STESSO dataset (HyperSeg).

  - HyperSeg_Full        -> iperspettrale AVIRIS, 224 bande -> canali 5..224 (--band-offset 4) (rep = H)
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
    ckpt = args.ckpt or os.path.join(args.hyperfree_root, "ckpt", "HyperFree-b.pth")

    if args.rep == "H":
        wl_nm = np.load(args.wavelengths_hyperseg).astype(np.float64)
    else:
        wl_nm = np.array(MS8_CENTERS_NM, dtype=np.float64)
    wl_list = wl_nm.tolist()   # HyperFree usa nm

    # Sintesi al volo delle 8 bande (M1/M2) dal cubo AVIRIS: nessuna tile salvata
    W_synth = None
    if args.rep == "M" and args.synth != "none":
        import importlib.util
        spec = importlib.util.spec_from_file_location("hs_synth", args.synth_script)
        hs_synth = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hs_synth)
        W1, W2 = hs_synth.build_weights(np.load(args.wavelengths_hyperseg).astype(np.float64), args.srf_dir)
        W_synth = (W1 if args.synth == "mean" else W2).T.astype(np.float32)   # (220, 8)
        print(f"[INFO] M sintetizzata al volo ({args.synth}) dai canali "
              f"{args.band_offset + 1}..{args.band_offset + W_synth.shape[0]} di {args.in_dir}")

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
        if os.path.exists(os.path.join(args.out_dir, os.path.splitext(os.path.basename(p))[0] + ".pt")):
            continue                                    # gia' fatta: lo script e' riprendibile
        img = tifffile.imread(p)                        # (H, W, C)
        if W_synth is not None:                         # M al volo dal cubo AVIRIS
            off, n_ch = args.band_offset, W_synth.shape[0]
        else:                                           # H: offset ; M da tile a 8 bande: 0
            off, n_ch = (args.band_offset if args.rep == "H" else 0), len(wl_list)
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

#!/usr/bin/env python3
"""
Test di invarianza spettrale su UniverSat con i dati GMATICS (PRISMA <-> Sentinel-2).

Gemello di gmatics_acquisitions_comparison.py (HyperFree): stessa logica di IO e di
confronto, ma l'estrazione feature usa UniverSat (spectral-agnostic) al posto di
HyperFree.

Per ogni acquisizione co-registrata confronta TRE rappresentazioni della stessa scena:
  - PRISMA        (iperspettrale, ~230 bande, GSD ~30 m)
  - S2 reale      (Sentinel-2 mosaic, 10 bande, GSD 10 m)
  - S2 sintetico  (10 bande generate da PRISMA via SRF, GSD ~30 m)

UniverSat viene usato FROZEN: si passano wavelengths (in micrometri) e input_res
(GSD in metri) come override; l'embedding globale e' la media sui token di output.

Confronti (coseno + L2 tra vettori globali):
  - PRISMA vs S2 reale
  - PRISMA vs S2 sintetico   -> invarianza spettrale iper->multi
  - S2 reale vs S2 sintetico -> fedelta' della sintesi SRF

Uso (env con torch>=2.2 + rasterio, es. hyperfree):
    python3 gmatics_acquisitions_comparison_universat.py \
        --root-dir /data/datasets/GMATICS/Acquisizioni_S2_PRISMA \
        --universat-repo /home/ndepalma/UniverSat \
        --out-dir /data/datasets/ndepalma/universat_gmatics
"""

from __future__ import annotations

import os
import sys
import csv
import random
import argparse
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
import torch.nn.functional as F
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Lunghezze d'onda centrali Sentinel-2 (nm), nello stesso ordine con cui
# prisma2sentinel2.py impila le bande sintetiche:
# B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
S2_WAVELENGTHS_NM = np.array([
    492.4, 559.8, 664.6, 704.1, 740.5, 782.8, 832.8, 864.7, 1613.7, 2202.4
], dtype=np.float32)


# ============================================================
# Modello
# ============================================================

def build_model(repo: str, hf_id: str, device: torch.device):
    repo = os.path.abspath(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from hubconf import UniverSat  # type: ignore
    model = UniverSat.from_pretrained(hf_id).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ============================================================
# IO (identico allo script HyperFree)
# ============================================================

def load_sentinel2_reflectance(path: Path) -> np.ndarray:
    """sentinel_mosaic.tif: DN -> riflettanza, [C,H,W] in [0,1]."""
    with rasterio.open(path) as ds:
        dn = ds.read().astype(np.float32)
    refl = (dn - 1000.0) / 10000.0
    return np.clip(refl, 0.0, 1.0).astype(np.float32)


def load_prisma_reflectance_and_wavelengths(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """PRISMA reflectance_coregistered.tif -> ([C,H,W] in [0,1], wavelengths_nm[C])."""
    with rasterio.open(path) as ds:
        img = ds.read().astype(np.float32)
        img = np.clip(img, 0.0, 1.0).astype(np.float32)

        tags_global = ds.tags()
        wavelengths_nm = None
        for key in ["WAVELENGTH", "wavelength", "Wavelength"]:
            if key in tags_global:
                raw = tags_global[key]
                parts = [p for p in raw.replace(";", ",").replace(" ", ",").split(",") if p]
                wavelengths_nm = np.array([float(p) for p in parts], dtype=np.float32)
                break
        if wavelengths_nm is None:
            wl_list: List[float] = []
            for bidx in range(1, ds.count + 1):
                band_tags = ds.tags(bidx=bidx)
                if "WAVELENGTH" in band_tags:
                    wl_list.append(float(band_tags["WAVELENGTH"]))
                elif "wavelength" in band_tags:
                    wl_list.append(float(band_tags["wavelength"]))
                else:
                    raise RuntimeError(
                        f"Nessuna wavelength per la banda {bidx} in {path.name} "
                        f"(chiavi: {list(band_tags.keys())})"
                    )
            wavelengths_nm = np.array(wl_list, dtype=np.float32)

        if wavelengths_nm.shape[0] != img.shape[0]:
            raise RuntimeError(
                f"Mismatch bande ({img.shape[0]}) vs wavelength ({wavelengths_nm.shape[0]}) in {path.name}"
            )
    return img, wavelengths_nm


def load_s2_synthetic(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        img = ds.read().astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def find_s2_synth_file(prisma_path: Path) -> Path:
    synth_path = prisma_path.with_name(prisma_path.stem + "_S2synth.tif")
    if not synth_path.is_file():
        raise RuntimeError(
            f"File S2 sintetico non trovato: {synth_path}\n"
            "Esegui prima prisma2sentinel2.py per generarlo."
        )
    return synth_path


def find_pair_files(folder: Path) -> Tuple[Path, Path]:
    """Trova sentinel_mosaic*.tif (S2 reale) e *reflectance_coregistered.tif (PRISMA)."""
    s2 = prisma = None
    for tif in folder.glob("*.tif"):
        name = tif.name.lower()
        if "sentinel_mosaic" in name:
            s2 = tif
        elif "reflectance_coregistered" in name and "s2synth" not in name:
            prisma = tif
    if s2 is None or prisma is None:
        raise RuntimeError(
            f"Non trovo sia S2 reale che PRISMA in {folder}\n  S2: {s2}\n  PRISMA: {prisma}"
        )
    return s2, prisma


# ============================================================
# Encoder UniverSat (sostituisce il blocco HyperFree)
# ============================================================

def encode_universat(model, img_chw: np.ndarray, wavelengths_nm: np.ndarray,
                     gsd_m: float, args, device: torch.device) -> torch.Tensor:
    """
    img_chw: [C,H,W] in [0,1]. Ritorna il vettore embedding globale [D]
    (media sui token di output di UniverSat).
    """
    x = torch.from_numpy(np.ascontiguousarray(img_chw)).float()   # [C,H,W]
    H0 = x.shape[1]
    if args.img_size and (x.shape[1] != args.img_size or x.shape[2] != args.img_size):
        x = F.interpolate(x.unsqueeze(0), size=(args.img_size, args.img_size),
                          mode="bilinear", align_corners=False).squeeze(0)
    eff_gsd = float(gsd_m) * (H0 / x.shape[1])       # GSD effettiva dopo il resize
    x = x.unsqueeze(0).to(device)                    # [1,C,h,w] snapshot

    key = "opt"
    wl_um = (np.asarray(wavelengths_nm, dtype=np.float64) / 1000.0).tolist()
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
    # feats: [1, G*G, D] -> media sui token -> [D]  (global pooling)
    z = feats[0].mean(dim=0)
    return z.detach().cpu().float()


def cosine_similarity(z1: torch.Tensor, z2: torch.Tensor) -> float:
    z1n = z1 / (z1.norm(p=2) + 1e-8)
    z2n = z2 / (z2.norm(p=2) + 1e-8)
    return float(torch.dot(z1n, z2n).item())


def l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.norm(a - b, p=2).item())


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Invarianza spettrale UniverSat su GMATICS (PRISMA<->S2)")
    ap.add_argument("--root-dir", default="/data/datasets/GMATICS/Acquisizioni_S2_PRISMA",
                    help="cartella con le sottocartelle-acquisizione")
    ap.add_argument("--out-dir", default="/data/datasets/ndepalma/universat_gmatics")
    ap.add_argument("--universat-repo", default="/home/ndepalma/UniverSat")
    ap.add_argument("--hf-repo-id", default="g-astruc/UniverSat")
    ap.add_argument("--gsd-s2", type=float, default=10.0, help="GSD Sentinel-2 reale (m)")
    ap.add_argument("--gsd-prisma", type=float, default=30.0, help="GSD PRISMA / S2-synth (m)")
    ap.add_argument("--img-size", type=int, default=128,
                    help="ridimensiona a img_size x img_size prima dell'encode. 0 = niente resize.")
    ap.add_argument("--patch-size-m", type=int, default=320, help="patch size in metri")
    ap.add_argument("--output-grid", type=int, default=8, help="lato G della griglia di output")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    root_dir = Path(args.root_dir)
    if not root_dir.is_dir():
        raise SystemExit(f"Cartella acquisizioni inesistente: {root_dir}")

    print(f"[INFO] device={device} | img_size={args.img_size} | patch={args.patch_size_m} m | grid={args.output_grid}")
    model = build_model(args.universat_repo, args.hf_repo_id, device)

    folders = sorted([p for p in root_dir.iterdir() if p.is_dir()])
    if not folders:
        raise SystemExit(f"Nessuna acquisizione in {root_dir}")
    print(f"[INFO] {len(folders)} acquisizioni")

    all_results: List[dict] = []
    #per ogni acquisizione carico le 3 versioni della scena, 
    #le passo a UniverSat ottenendo un vettore da 768 ciascuna (global pooling), 
    #e calcolo la distanza coseno tra le 3 coppie.
    for folder in folders:
        print(f"\n=== Acquisizione: {folder.name} ===")
        s2_path, prisma_path = find_pair_files(folder)
        s2_synth_path = find_s2_synth_file(prisma_path)
        print(f"[INFO] S2 reale: {s2_path.name} | PRISMA: {prisma_path.name} | S2-synth: {s2_synth_path.name}")

        s2_img = load_sentinel2_reflectance(s2_path)                 # [10,H,W]
        if s2_img.shape[0] != len(S2_WAVELENGTHS_NM):
            raise RuntimeError(f"S2 reale ha {s2_img.shape[0]} bande, attese {len(S2_WAVELENGTHS_NM)}")
        s2_synth_img = load_s2_synthetic(s2_synth_path)              # [10,H,W]
        if s2_synth_img.shape[0] != len(S2_WAVELENGTHS_NM):
            raise RuntimeError(f"S2-synth ha {s2_synth_img.shape[0]} bande, attese {len(S2_WAVELENGTHS_NM)}")
        prisma_img, prisma_wl = load_prisma_reflectance_and_wavelengths(prisma_path)
        print(f"[INFO] PRISMA bande: {prisma_img.shape[0]}")

        z_s2_real  = encode_universat(model, s2_img,       S2_WAVELENGTHS_NM, args.gsd_s2,     args, device)
        z_s2_synth = encode_universat(model, s2_synth_img, S2_WAVELENGTHS_NM, args.gsd_prisma, args, device)
        z_prisma   = encode_universat(model, prisma_img,   prisma_wl,         args.gsd_prisma, args, device)

        cos_pr_s2r  = cosine_similarity(z_prisma,  z_s2_real)
        cos_pr_s2s  = cosine_similarity(z_prisma,  z_s2_synth)
        cos_s2r_s2s = cosine_similarity(z_s2_real, z_s2_synth)
        l2_pr_s2r   = l2(z_prisma,  z_s2_real)
        l2_pr_s2s   = l2(z_prisma,  z_s2_synth)
        l2_s2r_s2s  = l2(z_s2_real, z_s2_synth)

        print("[RESULT] distanza coseno (1 - cos):")
        print(f"  PRISMA vs S2 reale : {1-cos_pr_s2r:.4f}")
        print(f"  PRISMA vs S2 synth : {1-cos_pr_s2s:.4f}")
        print(f"  S2 reale vs S2 synth: {1-cos_s2r_s2s:.4f}")

        all_results.append({
            "acquisition": folder.name,
            "cos_prisma_s2_real":   cos_pr_s2r,
            "cos_prisma_s2_synth":  cos_pr_s2s,
            "cos_s2_real_s2_synth": cos_s2r_s2s,
            "cosdist_prisma_s2_real":   1.0 - cos_pr_s2r,
            "cosdist_prisma_s2_synth":  1.0 - cos_pr_s2s,
            "cosdist_s2_real_s2_synth": 1.0 - cos_s2r_s2s,
            "l2_prisma_s2_real":   l2_pr_s2r,
            "l2_prisma_s2_synth":  l2_pr_s2s,
            "l2_s2_real_s2_synth": l2_s2r_s2s,
        })

    if not all_results:
        print("[WARN] nessun risultato.")
        return

    # ---- CSV ----
    csv_path = out_dir / "prisma_s2_universat_comparison.csv"
    fieldnames = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_results:
            w.writerow(row)
    print(f"\n[INFO] CSV -> {csv_path}")

    # ---- Plots ----
    plots_dir = out_dir / "plots"; plots_dir.mkdir(exist_ok=True)
    acq = [r["acquisition"] for r in all_results]
    x = np.arange(len(acq)); width = 0.25

    plt.figure(figsize=(8, 5))
    plt.bar(x - width, [r["cos_prisma_s2_real"]  for r in all_results], width, label="PRISMA-S2 (real)")
    plt.bar(x,         [r["cos_prisma_s2_synth"] for r in all_results], width, label="PRISMA-S2 (synth)")
    plt.bar(x + width, [r["cos_s2_real_s2_synth"] for r in all_results], width, label="S2 (real)-S2 (synth)")
    plt.xticks(x, acq, rotation=45); plt.ylim(0.0, 1.0)
    plt.ylabel("Cosine similarity"); plt.title("UniverSat embedding cosine similarities")
    plt.legend(); plt.tight_layout()
    plt.savefig(plots_dir / "cosine_similarities.png", dpi=300); plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(x - width, [r["l2_prisma_s2_real"]  for r in all_results], width, label="PRISMA-S2 (real)")
    plt.bar(x,         [r["l2_prisma_s2_synth"] for r in all_results], width, label="PRISMA-S2 (synth)")
    plt.bar(x + width, [r["l2_s2_real_s2_synth"] for r in all_results], width, label="S2 (real)-S2 (synth)")
    plt.xticks(x, acq, rotation=45)
    plt.ylabel("L2 distance"); plt.title("UniverSat embedding L2 distances")
    plt.legend(); plt.tight_layout()
    plt.savefig(plots_dir / "l2_distances.png", dpi=300); plt.close()

    print(f"[INFO] plot -> {plots_dir}")
    print("\n[DONE] confronto UniverSat GMATICS completato.")


if __name__ == "__main__":
    main()

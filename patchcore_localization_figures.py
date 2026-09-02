#!/usr/bin/env python3
"""
patchcore_localization_figures.py

FIGURE DI LOCALIZZAZIONE per PatchCore (prova visiva per la tesi/difesa).

Complementare a `pixel_level_metrics.py`:
  - pixel_level_metrics.py  -> il NUMERO (AUROC per-pixel): quanto bene localizza.
  - QUESTO SCRIPT           -> l'IMMAGINE: mostra DOVE localizza.

Per ogni immagine POST anomala con maschera GT non vuota produce un pannello:

    [ RGB ] [ Heatmap anomalia ] [ RGB + heatmap + contorno GT ] [ Maschera GT ]

La heatmap nasce dagli score patch-per-patch (`_patches.csv` che PatchCore gia'
salva): gli score vengono rimessi in griglia (side x side) e "gonfiati"
(upsampling bilinear) alla risoluzione piena, esattamente come in
pixel_level_metrics.py. L'orientamento (righe/colonne o trasposto) viene scelto
UNA volta per dataset confrontando con le GT, così un eventuale scambio
righe/colonne non falsa le figure.

--------------------------------------------------------------------------------
USO TIPICO (sul server, nell'env con torch/pandas/matplotlib):

    # una singola backbone
    python patchcore_localization_figures.py \
        --patches /data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv \
        --out-dir figs/hyperfree_frozen \
        --max 20

    # tutte le backbone del registro in un colpo (usa i percorsi qui sotto)
    python patchcore_localization_figures.py --all --out-root figs_localizzazione --max 15

Le maschere GT e le RGB vengono cercate nelle cartelle di default (vedi CONFIG).
Per ActiveFire in futuro: cambi solo i percorsi (mask-root, rgb-dir) o le voci
del registro qui sotto, il resto dello script resta identico.
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# ==========================================================================
# CONFIG  (allineata a pixel_level_metrics.py — cambia qui per ActiveFire)
# ==========================================================================
MASK_ROOT_DEFAULT = "/data/datasets/FLOGA/FLOGA_GT"          # <base>_mask.pt
RGB_DIR_DEFAULT   = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"  # <key>.png
RGB_DIR_DEFAULT_ACTIVEFIRE = "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire"  # generata da
                                                                                            # EmbeddingProjector/generate_activefire_rgb.py

# Registro dei _patches.csv per backbone (solo PatchCore, come chiesto per FLOGA).
# Stessi percorsi di pixel_level_metrics.py -> EXPLICIT_PATCHES["patchcore", ...].
REGISTRY = {
    "universat_frozen":
        "/data/datasets/ndepalma/patchcore/results/universat_frozen/random/0.1_patches.csv",
    "universat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/universat_finetuned/random/0.1_patches.csv",
    "anysat_frozen":
        "/home/ndepalma/anysat_results/flogatest_anysat_baseline/random/0.1_patches.csv",
    "anysat_finetuned":
        "/home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1_patches.csv",
    "copernicus_frozen":
        "/data/datasets/ndepalma/patchcore/results/copernicusfm/baseline_copernicus_floga/random/0.1_patches.csv",
    "copernicus_finetuned":
        "/data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1_patches.csv",
    "hyperfree_frozen":
        "/data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv",
    "hyperfree_finetuned":
        "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree/random/0.1_patches.csv",
}

BURN_FRAC = 0.20   # una patch e' "bruciata" se >20% della sua area lo e' (solo per scegliere l'orientamento)

# Registro _patches.csv per ActiveFire (solo PatchCore). Stessi percorsi di
# pixel_level_metrics.py -> EXPLICIT_PATCHES_ACTIVEFIRE["patchcore", ...].
REGISTRY_ACTIVEFIRE = {
    "universat_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_universat/random/0.1_patches.csv",
    "anysat_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_anysat/random/0.1_patches.csv",
    "anysat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_anysat/random/0.1_patches.csv",
    "copernicus_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_copernicus/random/0.1_patches.csv",
    "copernicus_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_copernicus/random/0.1_patches.csv",
    "hyperfree_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen/random/0.1_patches.csv",
    "hyperfree_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned/random/0.1_patches.csv",
}

# Le maschere ActiveFire sono .tif, divise per continente + una cartella 'masks'
# (stessi percorsi e stessa logica di pixel_level_metrics.py).
ACTIVEFIRE_MASK_DIRS = [
    "/data/datasets/ActiveFire/masks",
    "/data/datasets/ActiveFire/Africa_masks",
    "/data/datasets/ActiveFire/Asia_masks",
    "/data/datasets/ActiveFire/Europe_masks",
    "/data/datasets/ActiveFire/North_America_masks",
    "/data/datasets/ActiveFire/Oceania_masks",
    "/data/datasets/ActiveFire/South_America_masks",
]
ACTIVEFIRE_ANNOTATORS = ["intersection", "voting", "Kumar-Roy", "Murphy", "Schroeder"]

_AF_INDEX = None


def _activefire_index(mask_dirs=None):
    """Indice una-tantum { stem_senza_estensione -> path } di tutte le .tif."""
    global _AF_INDEX
    if _AF_INDEX is not None:
        return _AF_INDEX
    dirs = mask_dirs or ACTIVEFIRE_MASK_DIRS
    idx = {}
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".tif"):
                idx.setdefault(fn[:-4], os.path.join(d, fn))
    _AF_INDEX = idx
    print(f"[INFO] ActiveFire: indicizzate {len(idx)} maschere .tif.")
    return idx


def _read_tif_mask(path):
    try:
        import tifffile
        arr = tifffile.imread(path)
    except Exception:
        from PIL import Image
        arr = np.asarray(Image.open(path))
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] <= 4 else arr[..., 0]
    if arr.ndim != 2:
        return None
    return (arr > 0).astype(np.float32)


def load_activefire_mask(base):
    """base es. 'LC08_..._RT_p00177' (senza _post). Cerca la .tif
    <scene>_<annotatore>_p<id>.tif con priorita' agli annotatori."""
    idx = _activefire_index()
    head, sep, tail = base.rpartition("_p")
    if not sep:
        return None
    for ann in ACTIVEFIRE_ANNOTATORS:
        p = idx.get(f"{head}_{ann}_p{tail}")
        if p:
            m = _read_tif_mask(p)
            if m is not None and m.ndim == 2:
                return m
    return None


# ==========================================================================
# I/O maschere e RGB
# ==========================================================================
def stem_key(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


def load_pixel_mask(base, mask_root):
    """Carica <base>_mask.pt, binarizza (bruciato=1). None se assente/non 2D."""
    p = os.path.join(mask_root, base + "_mask.pt")
    if not os.path.exists(p):
        return None
    try:
        t = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        t = torch.load(p, map_location="cpu", weights_only=False)
    m = t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)
    m = np.squeeze(m)
    if m.ndim == 3:
        m = m[0] if m.shape[0] <= 4 else m[..., 0]
    if m.ndim != 2:
        return None
    return (m > 0).astype(np.float32)


def load_rgb(key, rgb_dir):
    """Carica la RGB gia' generata (<key>.png). None se assente. -> [H,W,3] in [0,1]."""
    if not rgb_dir:
        return None
    p = os.path.join(rgb_dir, key + ".png")
    if not os.path.exists(p):
        return None
    try:
        from PIL import Image
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        return arr
    except Exception:
        return None


def downsample_mask_frac(m, side):
    """Frazione bruciata per patch su griglia side x side (per l'orientamento)."""
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def upsample_scoremap(grid, out_hw, mode="bilinear"):
    """Upsampla una mappa (side,side) a out_hw=(H,W)."""
    t = torch.from_numpy(np.ascontiguousarray(grid)).float()[None, None]
    if mode == "bilinear":
        up = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
    else:
        up = F.interpolate(t, size=out_hw, mode="nearest")
    return up[0, 0].numpy()


# ==========================================================================
# Caricamento _patches.csv -> {key: array score per patch}
# ==========================================================================
def load_patches(patches_csv):
    df = pd.read_csv(patches_csv)

    # auto-detect colonne (robusto a naming diversi)
    def pick(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None
    c_img = pick(["image_name", "image", "filename", "name"])
    c_idx = pick(["patch_index", "patch_id", "index", "idx"])
    c_sc  = pick(["patch_score", "score", "anomaly_score", "value"])
    if c_img is None or c_idx is None or c_sc is None:
        raise ValueError(
            f"Colonne non riconosciute in {patches_csv}: {list(df.columns)}. "
            "Attese image_name/patch_index/patch_score."
        )
    df = df.rename(columns={c_img: "image_name", c_idx: "patch_index", c_sc: "patch_score"})
    df["_key"] = df["image_name"].map(stem_key)
    df = df.sort_values(["_key", "patch_index"])
    by_key = {k: g["patch_score"].to_numpy(float) for k, g in df.groupby("_key", sort=False)}
    return by_key, df["patch_score"].to_numpy(float)


def as_square_grid(scores):
    """array patch -> griglia (side, side) o None se non e' un quadrato perfetto."""
    n = len(scores)
    side = int(round(np.sqrt(n)))
    if side * side != n or side < 2:
        return None
    return scores.reshape(side, side)


# ==========================================================================
# Scelta orientamento globale (normal vs transpose) come in pixel_level_metrics
# ==========================================================================
def choose_orientation(by_key, mask_loader):
    from sklearn.metrics import roc_auc_score

    pools = {"normal": {"s": [], "y": []}, "transpose": {"s": [], "y": []}}
    for k, s in by_key.items():
        if not k.endswith("_post"):
            continue
        grid = as_square_grid(s)
        if grid is None:
            continue
        base = k[:-5]
        mask = mask_loader(base)
        if mask is None or mask.sum() == 0 or mask.sum() == mask.size:
            continue
        side = grid.shape[0]
        yb = (downsample_mask_frac(mask, side) > BURN_FRAC).astype(int).ravel()
        if yb.min() == yb.max():
            continue
        pools["normal"]["s"].append(grid.ravel());    pools["normal"]["y"].append(yb)
        pools["transpose"]["s"].append(grid.T.ravel()); pools["transpose"]["y"].append(yb)

    def auroc(o):
        if not pools[o]["s"]:
            return float("nan")
        y = np.concatenate(pools[o]["y"]); x = np.concatenate(pools[o]["s"])
        if y.min() == y.max():
            return float("nan")
        return float(roc_auc_score(y, x))

    a_n, a_t = auroc("normal"), auroc("transpose")
    orient = "normal" if np.nan_to_num(a_n, nan=-1) >= np.nan_to_num(a_t, nan=-1) else "transpose"
    return orient, a_n, a_t


# ==========================================================================
# Normalizzazione colore globale della heatmap (scala di colore coerente)
# ==========================================================================
def global_color_range(all_scores, p_low=1.0, p_high=99.0):
    vmin = float(np.percentile(all_scores, p_low))
    vmax = float(np.percentile(all_scores, p_high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


# ==========================================================================
# Figura per una singola immagine
# ==========================================================================
def make_figure(key, grid, mask, rgb, vmin, vmax, out_png,
                cmap="inferno", overlay_alpha=0.5, norm_mode="per-image",
                p_low=2.0, p_high=98.0):
    """Salva il pannello RGB | Heatmap | Overlay(+contorno GT) | GT per una immagine.

    norm_mode:
      - "per-image": la scala di colore usa il range di QUESTA immagine (percentili
                     p_low/p_high). Fa risaltare la struttura interna anche quando
                     tutta la scena POST ha score alto rispetto alla memory bank PRE.
                     E' la scelta giusta per far VEDERE la localizzazione.
      - "global":   usa vmin/vmax globali del dataset (scala confrontabile tra immagini,
                     ma la variazione interna puo' risultare schiacciata -> heatmap piatta).
    """
    H, W = mask.shape
    heat = upsample_scoremap(grid, (H, W), mode="bilinear")

    if norm_mode == "per-image":
        lo = float(np.percentile(heat, p_low))
        hi = float(np.percentile(heat, p_high))
        if hi <= lo:
            hi = lo + 1e-6
        norm = Normalize(vmin=lo, vmax=hi)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    has_rgb = rgb is not None
    ncols = 4 if has_rgb else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4.4))
    ci = 0

    if has_rgb:
        # se la RGB non e' alla risoluzione della mask, la ridimensiono
        if rgb.shape[:2] != (H, W):
            from PIL import Image
            rgb_img = np.asarray(
                Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((W, H)),
                dtype=np.float32,
            ) / 255.0
        else:
            rgb_img = rgb
        axes[ci].imshow(rgb_img); axes[ci].set_title("RGB"); axes[ci].axis("off"); ci += 1

    # heatmap
    im = axes[ci].imshow(heat, cmap=cmap, norm=norm)
    axes[ci].set_title("Heatmap anomalia (PatchCore)")
    axes[ci].axis("off")
    fig.colorbar(im, ax=axes[ci], fraction=0.046, pad=0.04)
    ci += 1

    # overlay: sfondo (RGB o heatmap) + heatmap semitrasparente + contorno GT
    if has_rgb:
        axes[ci].imshow(rgb_img)
        axes[ci].imshow(heat, cmap=cmap, norm=norm, alpha=overlay_alpha)
    else:
        axes[ci].imshow(heat, cmap=cmap, norm=norm)
    axes[ci].contour(mask, levels=[0.5], colors="lime", linewidths=1.4)
    axes[ci].set_title("Overlay + contorno GT")
    axes[ci].axis("off")
    ci += 1

    # maschera GT
    axes[ci].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[ci].set_title("Maschera GT (bruciato)")
    axes[ci].axis("off")

    fig.suptitle(key, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
# Metrica di "bonta' localizzazione" per immagine (per ordinare gli esempi)
# ==========================================================================
def loc_ratio(grid, mask):
    """rapporto score-medio-dentro / score-medio-fuori sulla griglia coarse."""
    side = grid.shape[0]
    md = downsample_mask_frac(mask, side) > BURN_FRAC
    if not md.any() or md.all():
        return float("nan")
    inside = grid[md].mean()
    outside = grid[~md].mean()
    return float(inside / outside) if outside > 1e-9 else float("nan")


# ==========================================================================
# Pipeline per un singolo _patches.csv
# ==========================================================================
def run_one(patches_csv, out_dir, mask_loader, rgb_dir, max_imgs, sort_by,
            cmap, overlay_alpha, norm_mode="per-image", only_images=None):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n=== {patches_csv}")
    by_key, all_scores = load_patches(patches_csv)

    orient, a_n, a_t = choose_orientation(by_key, mask_loader)
    print(f"[INFO] orientamento scelto: {orient}  (AUROC coarse normal={a_n:.3f} transpose={a_t:.3f})")

    vmin, vmax = global_color_range(all_scores)
    print(f"[INFO] scala colore heatmap: vmin={vmin:.4f} vmax={vmax:.4f}")

    # raccogli le immagini POST anomale con mask valida
    candidates = []
    for k, s in by_key.items():
        if not k.endswith("_post"):
            continue
        grid = as_square_grid(s)
        if grid is None:
            continue
        if orient == "transpose":
            grid = grid.T
        base = k[:-5]
        mask = mask_loader(base)
        if mask is None or mask.sum() == 0 or mask.sum() == mask.size:
            continue
        r = loc_ratio(grid, mask)
        area = float((mask > 0).mean())
        candidates.append({"key": k, "base": base, "grid": grid, "mask": mask,
                           "ratio": r, "area": area})

    if not candidates:
        print("[WARN] nessuna immagine POST con mask valida: niente figure.")
        return 0

    if only_images:
        wanted = set(only_images)
        found_keys = {d["key"] for d in candidates}
        missing = wanted - found_keys
        if missing:
            print(f"[WARN] chiavi richieste non trovate (o senza mask valida): {sorted(missing)}")
        candidates = [d for d in candidates if d["key"] in wanted]
    else:
        # ordina gli esempi
        if sort_by == "ratio":
            candidates.sort(key=lambda d: (np.nan_to_num(d["ratio"], nan=-1)), reverse=True)
        elif sort_by == "area":
            candidates.sort(key=lambda d: d["area"], reverse=True)
        # "none" -> ordine naturale

        if max_imgs and max_imgs > 0:
            candidates = candidates[:max_imgs]

    n_done = 0
    for d in candidates:
        rgb = load_rgb(d["key"], rgb_dir)
        out_png = os.path.join(out_dir, d["key"] + ".png")
        make_figure(d["key"], d["grid"], d["mask"], rgb, vmin, vmax, out_png,
                    cmap=cmap, overlay_alpha=overlay_alpha, norm_mode=norm_mode)
        n_done += 1
    print(f"[OK] salvate {n_done} figure in {out_dir}")

    # riepilogo csv (utile per scegliere quali mostrare alla prof)
    summ = pd.DataFrame([{"key": d["key"], "loc_ratio": d["ratio"], "area_frac": d["area"]}
                         for d in candidates])
    summ_path = os.path.join(out_dir, "_riepilogo.csv")
    summ.to_csv(summ_path, index=False)
    print(f"[OK] riepilogo -> {summ_path}")
    return n_done


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Figure di localizzazione PatchCore (FLOGA).")
    ap.add_argument("--patches", help="Un singolo file _patches.csv.")
    ap.add_argument("--all", action="store_true",
                    help="Elabora tutte le backbone del REGISTRY.")
    ap.add_argument("--only", nargs="+", default=None,
                    help="Con --all: limita a queste chiavi del registro (es. hyperfree_frozen).")
    ap.add_argument("--out-dir", default="figs_localizzazione",
                    help="Cartella output (modalita' singola).")
    ap.add_argument("--out-root", default="figs_localizzazione",
                    help="Cartella radice output (modalita' --all: una sottocartella per backbone).")
    ap.add_argument("--dataset", choices=["floga", "activefire"], default="floga",
                    help="Dataset: 'floga' (REGISTRY, maschere .pt) o 'activefire' "
                         "(REGISTRY_ACTIVEFIRE, maschere .tif con annotatori).")
    ap.add_argument("--mask-root", default=MASK_ROOT_DEFAULT,
                    help="Root delle GT mask FLOGA (<base>_mask.pt). Ignorato per --dataset activefire.")
    ap.add_argument("--rgb-dir", default=None,
                    help="Cartella RGB gia' generate (<key>.png). Default: RGB_floga per FLOGA, "
                         "RGB_activefire per ActiveFire (genera con "
                         "EmbeddingProjector/generate_activefire_rgb.py). "
                         "Cartella vuota/inesistente = figure senza pannello RGB.")
    ap.add_argument("--max", type=int, default=20,
                    help="Numero massimo di immagini per backbone (0 = tutte).")
    ap.add_argument("--only-images", nargs="+", default=None,
                    help="Limita alle sole immagini con queste chiavi esatte "
                         "(es. sample00000046_60_2021_post). Se impostato, ignora "
                         "--max e --sort-by: genera tutte e sole quelle richieste.")
    ap.add_argument("--sort-by", choices=["ratio", "area", "none"], default="ratio",
                    help="Ordine con cui scegliere gli esempi (ratio=localizza meglio prima).")
    ap.add_argument("--cmap", default="inferno")
    ap.add_argument("--alpha", type=float, default=0.5, help="Trasparenza heatmap nell'overlay.")
    ap.add_argument("--norm", choices=["per-image", "global"], default="per-image",
                    help="Scala di colore heatmap. per-image = risalta la struttura interna "
                         "(consigliato per vedere la localizzazione). global = scala unica del dataset.")
    return ap.parse_args()


def main():
    args = parse_args()

    if args.dataset == "activefire":
        registry = REGISTRY_ACTIVEFIRE
        mask_loader = load_activefire_mask
        rgb_dir = args.rgb_dir if args.rgb_dir is not None else RGB_DIR_DEFAULT_ACTIVEFIRE
        print("[INFO] Dataset = ActiveFire (maschere .tif, solo PatchCore).")
    else:
        registry = REGISTRY
        mask_loader = lambda base: load_pixel_mask(base, args.mask_root)
        rgb_dir = args.rgb_dir if args.rgb_dir is not None else RGB_DIR_DEFAULT
        print("[INFO] Dataset = FLOGA (maschere .pt).")

    if args.all:
        keys = list(registry.keys())
        if args.only:
            keys = [k for k in keys if k in set(args.only)]
        total = 0
        for k in keys:
            csv = registry[k]
            if not os.path.exists(csv):
                print(f"[SKIP] {k}: manca {csv}")
                continue
            out_dir = os.path.join(args.out_root, k)
            total += run_one(csv, out_dir, mask_loader, rgb_dir,
                             args.max, args.sort_by, args.cmap, args.alpha, args.norm,
                             only_images=args.only_images)
        print(f"\n[FINE] totale figure: {total}")
    else:
        if not args.patches:
            raise SystemExit("Usa --patches <file.csv> oppure --all.")
        if not os.path.exists(args.patches):
            raise SystemExit(f"File non trovato: {args.patches}")
        run_one(args.patches, args.out_dir, mask_loader, rgb_dir,
                args.max, args.sort_by, args.cmap, args.alpha, args.norm,
                only_images=args.only_images)


if __name__ == "__main__":
    main()

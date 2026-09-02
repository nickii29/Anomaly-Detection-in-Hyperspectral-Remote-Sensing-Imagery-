#!/usr/bin/env python3
"""
pixel_level_metrics.py

METRICHE PER-PIXEL per la detection di anomalie (bruciato FLOGA), su PatchCore
e SubspaceAD, per tutte le backbone (UniverSat / AnySat / Copernicus / HyperFree).

Differenza rispetto ai livelli image/patch:
  - image-level  (image_level_metrics*.py): 1 score per immagine  -> AUROC "immagine bruciata sì/no".
  - patch-level  (patch_level_score_distribution_analysis.py): 1 score per patch (griglia GxG) -> grafici + AUROC patch.
  - pixel-level  (QUESTO FILE): lo score della patch viene "gonfiato" alla
                  risoluzione piena (nearest e bilinear) e confrontato PIXEL PER
                  PIXEL con la maschera GT del bruciato -> AUROC per-pixel reale
                  (localizzazione) + statistiche di distribuzione degli score
                  sui pixel bruciati vs non-bruciati.

Questo script calcola SOLO le metriche e scrive un CSV. I grafici sono opzionali
(flag --plots), così metriche e figure restano separate.

Uso tipico (usa il registro dei percorsi qui sotto, niente argomenti):
    python pixel_level_metrics.py --out-dir /data/datasets/ndepalma/analisi_patchscore/pixel_metrics

Con anche i grafici:
    python pixel_level_metrics.py --out-dir <dir> --plots

Richiede: numpy, pandas, scikit-learn, torch (le GT mask sono .pt),
e matplotlib solo se --plots.
"""

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# torch serve per caricare le mask (.pt) e per l'upsampling.
try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


# ==========================================================================
# CONFIG: dove sono le GT mask + registro dei percorsi _patches.csv
# ==========================================================================
MASK_ROOT_DEFAULT = "/data/datasets/FLOGA/FLOGA_GT"

# Le 4 backbone × {frozen, finetuned}. Il nome e' l'etichetta usata nel CSV/grafici.
DATASETS = [
    "universat_frozen", "universat_finetuned",
    "anysat_frozen",    "anysat_finetuned",
    "copernicus_frozen", "copernicus_finetuned",
    "hyperfree_frozen",  "hyperfree_finetuned",
]

# Percorso reale del file _patches.csv per ogni (metodo, dataset).
# Ricavati con:  find /data/datasets/ndepalma /home/ndepalma -name "*_patches.csv"
# Metti None se un run non esiste ancora (verra' saltato con [TODO]).
EXPLICIT_PATCHES = {
    # ---------------------- PatchCore ----------------------
    ("patchcore", "universat_frozen"):
        "/data/datasets/ndepalma/patchcore/results/universat_frozen/random/0.1_patches.csv",
    ("patchcore", "universat_finetuned"):
        "/data/datasets/ndepalma/patchcore/results/universat_finetuned/random/0.1_patches.csv",
    ("patchcore", "anysat_frozen"):
        "/home/ndepalma/anysat_results/flogatest_anysat_baseline/random/0.1_patches.csv",
    ("patchcore", "anysat_finetuned"):
        "/home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1_patches.csv",
    ("patchcore", "copernicus_frozen"):
        "/data/datasets/ndepalma/patchcore/results/copernicusfm/baseline_copernicus_floga/random/0.1_patches.csv",
    ("patchcore", "copernicus_finetuned"):
        "/data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1_patches.csv",
    ("patchcore", "hyperfree_frozen"):
        "/data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv",
    ("patchcore", "hyperfree_finetuned"):
        "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree/random/0.1_patches.csv",

    # ---------------------- SubspaceAD ----------------------
    ("subspacead", "universat_frozen"):
        "/data/datasets/ndepalma/subspaceAD/results/universat_frozen/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "universat_finetuned"):
        "/data/datasets/ndepalma/subspaceAD/results/universat_finetuned/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "anysat_frozen"):
        "/data/datasets/ndepalma/subspaceAD/results/anysat_frozen_tau0.99/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "anysat_finetuned"):
        "/data/datasets/ndepalma/subspaceAD/results/anysat_finetuned/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "copernicus_frozen"):
        "/data/datasets/ndepalma/subspaceAD/results/copernicus_frozen/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "copernicus_finetuned"):
        "/data/datasets/ndepalma/subspaceAD/results/copernicus_finetuned_margin100/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "hyperfree_frozen"):
        "/data/datasets/ndepalma/subspaceAD/results/hyperfree_frozen/subspacead/tau_0.99_rho_0.05_patches.csv",
    ("subspacead", "hyperfree_finetuned"):
        "/data/datasets/ndepalma/subspaceAD/results/hyperfree_finetuned_nuova_proposta/subspacead/tau_0.99_rho_0.05_patches.csv",
}

METHODS = ["patchcore", "subspacead"]


# ==========================================================================
# CONFIG ACTIVEFIRE  (stesso schema: immagini pre/post con suffisso _post,
# ma le maschere GT sono .tif con annotatori, non <base>_mask.pt)
# ==========================================================================
# Solo PatchCore. UniverSat su ActiveFire: per ora esiste solo 'frozen'.
ACTIVEFIRE_DATASETS = [
    "universat_frozen",
    "anysat_frozen",     "anysat_finetuned",
    "copernicus_frozen", "copernicus_finetuned",
    "hyperfree_frozen",  "hyperfree_finetuned",
]

EXPLICIT_PATCHES_ACTIVEFIRE = {
    ("patchcore", "universat_frozen"):
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_universat/random/0.1_patches.csv",
    ("patchcore", "anysat_frozen"):
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_anysat/random/0.1_patches.csv",
    ("patchcore", "anysat_finetuned"):
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_anysat/random/0.1_patches.csv",
    ("patchcore", "copernicus_frozen"):
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_copernicus/random/0.1_patches.csv",
    ("patchcore", "copernicus_finetuned"):
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_copernicus/random/0.1_patches.csv",
    ("patchcore", "hyperfree_frozen"):
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen/random/0.1_patches.csv",
    ("patchcore", "hyperfree_finetuned"):
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned/random/0.1_patches.csv",
}

# Le maschere ActiveFire sono .tif, divise per continente + una cartella 'masks'.
ACTIVEFIRE_MASK_DIRS = [
    "/data/datasets/ActiveFire/masks",
    "/data/datasets/ActiveFire/Africa_masks",
    "/data/datasets/ActiveFire/Asia_masks",
    "/data/datasets/ActiveFire/Europe_masks",
    "/data/datasets/ActiveFire/North_America_masks",
    "/data/datasets/ActiveFire/Oceania_masks",
    "/data/datasets/ActiveFire/South_America_masks",
]
# Priorita' annotatori: 'intersection' = consenso.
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
# Utility
# ==========================================================================
def _stem_key(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


def subsample(arr, max_samples, rng):
    n = arr.shape[0]
    if max_samples and n > max_samples:
        return arr[rng.choice(n, size=max_samples, replace=False)]
    return arr


def load_pixel_mask(base, mask_root):
    """Carica <base>_mask.pt e la binarizza (bruciato=1). None se assente/non 2D."""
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


def downsample_mask_frac(m, side):
    """Frazione bruciata per patch su griglia side x side (per scegliere l'orientamento)."""
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def upsample_scoremap(grid, out_hw, mode):
    """Upsampla una mappa (side,side) a out_hw=(H,W). mode in {'nearest','bilinear'}."""
    t = torch.from_numpy(np.ascontiguousarray(grid)).float()[None, None]
    if mode == "bilinear":
        up = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
    else:
        up = F.interpolate(t, size=out_hw, mode="nearest")
    return up[0, 0].numpy()


def _safe_auroc(y_true, y_scores):
    y_true = np.asarray(y_true)
    if y_true.min() == y_true.max():
        return float("nan")
    return float(roc_auc_score(y_true, y_scores))


# ==========================================================================
# Grafici opzionali (solo con --plots)
# ==========================================================================
def _make_plots(tag, mode, burn, unburn, per_img_auroc, output_dir, max_samples, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = subsample(burn, max_samples, rng)
    u = subsample(unburn, max_samples, rng)

    # istogramma bruciati vs non-bruciati
    plt.figure(figsize=(10, 6))
    lo = min(b.min(), u.min()); hi = max(b.max(), u.max())
    bins = np.linspace(lo, hi, 100)
    plt.hist(u, bins=bins, density=True, alpha=0.5, label="Non-bruciato", color="tab:blue")
    plt.hist(b, bins=bins, density=True, alpha=0.5, label="Bruciato", color="tab:orange")
    plt.xlabel("Pixel anomaly score"); plt.ylabel("Density")
    plt.title(f"Pixel score ({mode}) — {tag}"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{tag}_pixel_{mode}_hist.png"), dpi=200); plt.close()

    # boxplot
    plt.figure(figsize=(8, 6))
    plt.boxplot([u, b], labels=["Non-bruciato", "Bruciato"], showfliers=False)
    plt.ylabel("Pixel anomaly score"); plt.title(f"Pixel boxplot ({mode}) — {tag}")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, f"{tag}_pixel_{mode}_box.png")); plt.close()

    # ROC per-pixel
    from sklearn.metrics import roc_curve
    yt = np.concatenate([np.zeros(len(u), int), np.ones(len(b), int)])
    ys = np.concatenate([u, b])
    fpr, tpr, _ = roc_curve(yt, ys); auc = roc_auc_score(yt, ys)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUROC = {auc:.3f}"); plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"Pixel ROC ({mode}) — {tag}")
    plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{tag}_pixel_{mode}_roc.png")); plt.close()

    # distribuzione AUROC per-immagine
    pia = np.array(per_img_auroc, float); pia = pia[np.isfinite(pia)]
    if pia.size:
        plt.figure(figsize=(10, 6))
        plt.hist(pia, bins=30, alpha=0.8, color="tab:green")
        plt.axvline(float(np.mean(pia)), color="r", ls="--", label=f"mean={np.mean(pia):.3f}")
        plt.xlabel("Per-image pixel AUROC"); plt.ylabel("count")
        plt.title(f"Per-image AUROC ({mode}) — {tag}"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{tag}_pixel_{mode}_perimg_auroc.png")); plt.close()


# ==========================================================================
# Calcolo metriche per-pixel per UN file _patches.csv
# ==========================================================================
def compute_pixel_metrics(method, dataset, patches_csv, mask_loader,
                          neg_per_img, burn_frac, rng,
                          make_plots=False, output_dir=None, max_samples=200_000):
    """Ritorna un dict di metriche per-pixel (o None se non calcolabile)."""
    tag = f"{method}_{dataset}"
    df = pd.read_csv(patches_csv)
    needed = {"image_name", "patch_index", "patch_score"}
    if not needed.issubset(df.columns):
        print(f"[WARNING] {tag}: colonne attese {needed}, trovate {list(df.columns)}. Salto.")
        return None

    df["_key"] = df["image_name"].map(_stem_key)
    df = df.sort_values(["_key", "patch_index"])
    by_key = {k: g["patch_score"].to_numpy(float) for k, g in df.groupby("_key", sort=False)}
    post_keys = [k for k in by_key if k.endswith("_post")]
    if not post_keys:
        print(f"[WARNING] {tag}: nessuna immagine _post nel csv. Salto.")
        return None

    # --- Fase 1: scelta orientamento (normal vs transpose) su griglia coarse ---
    coarse = {"normal": {"s": [], "y": []}, "transpose": {"s": [], "y": []}}
    valid = []  # (key, base, side, mask)
    for k in post_keys:
        s = by_key[k]; n = len(s)
        side = int(round(np.sqrt(n)))
        if side * side != n or side < 2:
            continue
        base = k[:-5]  # toglie '_post'
        mask = mask_loader(base)
        if mask is None or mask.sum() == 0 or mask.sum() == mask.size:
            continue
        valid.append((k, base, side, mask))
        yb = (downsample_mask_frac(mask, side) > burn_frac).astype(int).ravel()
        if yb.min() == yb.max():
            continue
        hm = s.reshape(side, side)
        coarse["normal"]["s"].append(hm.ravel());      coarse["normal"]["y"].append(yb)
        coarse["transpose"]["s"].append(hm.T.ravel());  coarse["transpose"]["y"].append(yb)

    if not valid:
        print(f"[WARNING] {tag}: nessuna immagine _post con mask valida. Salto.")
        return None

    auroc_coarse = {}
    for o in ("normal", "transpose"):
        auroc_coarse[o] = (_safe_auroc(np.concatenate(coarse[o]["y"]),
                                       np.concatenate(coarse[o]["s"]))
                           if coarse[o]["s"] else float("nan"))
    orient = ("normal"
              if np.nan_to_num(auroc_coarse["normal"], nan=-1) >=
                 np.nan_to_num(auroc_coarse["transpose"], nan=-1)
              else "transpose")

    # --- Fase 2: pixel-level con l'orientamento scelto ---
    pools = {m: {"burn": [], "unburn": []} for m in ("nearest", "bilinear")}
    per_img = {m: [] for m in ("nearest", "bilinear")}
    n_imgs = 0
    for (k, base, side, mask) in valid:
        grid = by_key[k].reshape(side, side)
        if orient == "transpose":
            grid = grid.T
        H, W = mask.shape
        m_flat = mask.ravel().astype(int)
        burn_idx = np.where(m_flat == 1)[0]
        unburn_idx = np.where(m_flat == 0)[0]
        if len(burn_idx) == 0 or len(unburn_idx) == 0:
            continue
        if neg_per_img and len(unburn_idx) > neg_per_img:
            unburn_idx = rng.choice(unburn_idx, size=neg_per_img, replace=False)
        if neg_per_img and len(burn_idx) > neg_per_img:
            burn_idx = rng.choice(burn_idx, size=neg_per_img, replace=False)
        n_imgs += 1
        for mode in ("nearest", "bilinear"):
            up = upsample_scoremap(grid, (H, W), mode).ravel()
            sb, su = up[burn_idx], up[unburn_idx]
            pools[mode]["burn"].append(sb)
            pools[mode]["unburn"].append(su)
            yt = np.concatenate([np.ones(len(sb), int), np.zeros(len(su), int)])
            per_img[mode].append(_safe_auroc(yt, np.concatenate([sb, su])))

    result = {
        "dataset": dataset,
        "method": method,
        "orientation": orient,
        "auroc_coarse_normal": auroc_coarse["normal"],
        "auroc_coarse_transpose": auroc_coarse["transpose"],
        "num_images": n_imgs,
    }
    for mode in ("nearest", "bilinear"):
        burn = np.concatenate(pools[mode]["burn"]) if pools[mode]["burn"] else np.array([])
        unburn = np.concatenate(pools[mode]["unburn"]) if pools[mode]["unburn"] else np.array([])
        if burn.size == 0 or unburn.size == 0:
            result[f"auroc_pixel_{mode}"] = float("nan")
            continue
        yt = np.concatenate([np.ones(len(burn), int), np.zeros(len(unburn), int)])
        result[f"auroc_pixel_{mode}"] = _safe_auroc(yt, np.concatenate([burn, unburn]))
        pia = np.array(per_img[mode], float); pia = pia[np.isfinite(pia)]
        result[f"auroc_pixel_{mode}_perimg_mean"] = float(np.mean(pia)) if pia.size else float("nan")
        result[f"auroc_pixel_{mode}_perimg_median"] = float(np.median(pia)) if pia.size else float("nan")
        result[f"mean_burn_{mode}"] = float(np.mean(burn))
        result[f"mean_unburn_{mode}"] = float(np.mean(unburn))
        result[f"std_burn_{mode}"] = float(np.std(burn))
        result[f"std_unburn_{mode}"] = float(np.std(unburn))
        result[f"p95_burn_{mode}"] = float(np.percentile(burn, 95))
        result[f"p95_unburn_{mode}"] = float(np.percentile(unburn, 95))
        result[f"num_burn_px_{mode}"] = int(burn.size)
        result[f"num_unburn_px_{mode}"] = int(unburn.size)
        if make_plots and output_dir:
            _make_plots(tag, mode, burn, unburn, per_img[mode], output_dir, max_samples, rng)

    print(f"[OK] {tag}: orient={orient} | AUROC pixel nearest="
          f"{result.get('auroc_pixel_nearest', float('nan')):.3f} "
          f"bilinear={result.get('auroc_pixel_bilinear', float('nan')):.3f}  ({n_imgs} img)")
    return result


# ==========================================================================
# Main
# ==========================================================================
def resolve_patches(method, dataset, roots, registry):
    """Percorso _patches.csv: prima il registro, poi eventuale root-fallback."""
    explicit = registry.get((method, dataset), "__nokey__")
    if explicit not in ("__nokey__", None):
        return explicit
    if explicit is None:
        return None  # segnalato come TODO nel main
    # fallback root-based (se passi --patchcore-dir / --subspacead-dir)
    root = roots.get(method)
    if not root:
        return None
    if method == "patchcore":
        return os.path.join(root, dataset, "random", "0.1_patches.csv")
    return os.path.join(root, dataset, "subspacead", "tau_0.99_rho_0.05_patches.csv")


def main():
    ap = argparse.ArgumentParser(description="Metriche AUROC per-pixel (PatchCore + SubspaceAD, tutte le backbone).")
    ap.add_argument("--dataset", choices=["floga", "activefire"], default="floga",
                    help="Dataset: 'floga' (maschere .pt) o 'activefire' (maschere .tif con annotatori).")
    ap.add_argument("--out-dir", default="pixel_metrics",
                    help="Cartella dove salvare il CSV (e i grafici se --plots).")
    ap.add_argument("--mask-root", default=MASK_ROOT_DEFAULT,
                    help="Root delle GT mask FLOGA (<base>_mask.pt). Ignorato per activefire.")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS,
                    help="Metodi da valutare (default: entrambi).")
    ap.add_argument("--plots", action="store_true",
                    help="Genera anche i grafici (hist/box/roc/per-image AUROC).")
    ap.add_argument("--pixel-neg-per-img", type=int, default=20000,
                    help="Max pixel per classe campionati per immagine (AUROC invariante al rapporto). 0 = tutti.")
    ap.add_argument("--burn-frac", type=float, default=0.20,
                    help="Soglia frazione-bruciata per patch, usata SOLO per scegliere l'orientamento.")
    ap.add_argument("--max-samples", type=int, default=200_000, help="Subsample per i grafici.")
    ap.add_argument("--seed", type=int, default=0)
    # Fallback opzionale a root singola (di norma non serve: si usa il registro).
    ap.add_argument("--patchcore-dir", default=None)
    ap.add_argument("--subspacead-dir", default=None)
    args = ap.parse_args()

    if not _HAS_TORCH:
        raise SystemExit("[ERRORE] torch non disponibile: serve per caricare le GT mask (.pt) "
                         "e per l'upsampling. Attiva l'env giusto (es. embeddingprojector).")

    os.makedirs(args.out_dir, exist_ok=True)
    roots = {"patchcore": args.patchcore_dir, "subspacead": args.subspacead_dir}
    rng = np.random.default_rng(args.seed)

    # Selezione dataset: registro, lista backbone e caricatore maschere.
    if args.dataset == "activefire":
        datasets = ACTIVEFIRE_DATASETS
        registry = EXPLICIT_PATCHES_ACTIVEFIRE
        mask_loader = load_activefire_mask
        methods = [m for m in args.methods if m == "patchcore"] or ["patchcore"]
        print("[INFO] Dataset = ActiveFire (maschere .tif, solo PatchCore).")
    else:
        datasets = DATASETS
        registry = EXPLICIT_PATCHES
        mask_loader = lambda base: load_pixel_mask(base, args.mask_root)
        methods = args.methods
        print("[INFO] Dataset = FLOGA (maschere .pt).")

    rows = []
    for method in methods:
        for dataset in datasets:
            patches_csv = resolve_patches(method, dataset, roots, registry)
            if patches_csv is None:
                print(f"[TODO] {method}_{dataset}: percorso non impostato nel registro. Salto.")
                continue
            if not os.path.exists(patches_csv):
                print(f"[WARNING] {method}_{dataset}: file mancante -> {patches_csv}. Salto.")
                continue
            res = compute_pixel_metrics(
                method=method, dataset=dataset, patches_csv=patches_csv,
                mask_loader=mask_loader, neg_per_img=args.pixel_neg_per_img,
                burn_frac=args.burn_frac, rng=rng,
                make_plots=args.plots, output_dir=args.out_dir, max_samples=args.max_samples,
            )
            if res:
                rows.append(res)

    if not rows:
        print("[INFO] Nessuna metrica calcolata (controlla i percorsi nel registro).")
        return

    out_csv = os.path.join(args.out_dir, "pixel_metrics_summary.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[INFO] Metriche per-pixel -> {out_csv}")
    print("[INFO] DONE.")


if __name__ == "__main__":
    main()

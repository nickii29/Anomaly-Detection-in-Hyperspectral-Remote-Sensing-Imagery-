#!/usr/bin/env python3
"""
patchcore_segmentation_masks.py

SEGMENTAZIONE del bruciato da PatchCore, via SOGLIA sull'anomaly score.

Passo successivo a `pixel_level_metrics.py` / `patchcore_localization_figures.py`.
Segue la strategia indicata dalla prof:

  "Per ottenere le maschere si setta una threshold sull'anomaly score.
   Una strategia e' prendere il valore di soglia dello score corrispondente al
   punto in cui il TPR raggiunge il 95% (ispirata alla metrica FPR@95%TPR)."

Cosa fa, per ogni backbone del registro (PatchCore, FLOGA):
  1. carica gli score patch (_patches.csv), sceglie l'orientamento (come pixel_level_metrics),
     upsampla ogni immagine POST alla risoluzione della maschera GT;
  2. mette insieme (pool) TUTTI i pixel di TUTTE le immagini con la loro etichetta
     vera (bruciato=1 / non bruciato=0);
  3. sceglie la soglia tau = score al quale TPR = 95%  (=> 5o percentile degli score
     dei pixel bruciati: sopra tau resta il 95% dei bruciati);
  4. applica tau -> maschera binaria (score >= tau => bruciato) e calcola le metriche
     di SEGMENTAZIONE: FPR@95, precision, recall, IoU, Dice/F1 (globali + per-immagine);
  5. salva un CSV riassuntivo e (con --figs) le figure maschera-predetta vs GT.

NOTA metodologica (da dire alla prof, se chiede): qui la soglia e' scelta e valutata
sugli stessi dati di test (non c'e' un validation split dedicato). E' fedele alla
strategia richiesta; se in futuro si vuole essere piu' rigorosi, la soglia andrebbe
fissata su un validation set e la segmentazione valutata sul test.

--------------------------------------------------------------------------------
USO (sul server, env con torch/pandas/sklearn/matplotlib):

    # metriche per tutte le backbone del registro
    python patchcore_segmentation_masks.py --all --out-dir segmentazione

    # anche le figure delle maschere (per la backbone migliore)
    python patchcore_segmentation_masks.py --only universat_finetuned \
        --out-dir segmentazione --figs --max 15

    # un singolo file
    python patchcore_segmentation_masks.py \
        --patches /data/.../0.1_patches.csv --out-dir segmentazione --figs

    # ActiveFire (maschere .tif, solo PatchCore)
    python patchcore_segmentation_masks.py --dataset activefire --all --out-dir segmentazione_activefire

    # esperimento: piu' soglie (TPR target) sullo stesso backbone, in un solo passaggio
    python patchcore_segmentation_masks.py --dataset activefire --only hyperfree_frozen \
        --tpr-sweep 0.95 0.90 0.80 0.70 --out-dir segmentazione_activefire_sweep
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
from matplotlib.colors import Normalize, ListedColormap


# ==========================================================================
# CONFIG (allineata agli altri script — cambia qui per ActiveFire)
# ==========================================================================
MASK_ROOT_DEFAULT = "/data/datasets/FLOGA/FLOGA_GT"
RGB_DIR_DEFAULT   = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"
RGB_DIR_DEFAULT_ACTIVEFIRE = "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire"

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

# Registro ActiveFire (solo PatchCore) -- stessi percorsi di pixel_level_metrics.py /
# patchcore_localization_figures.py.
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

# Maschere ActiveFire: .tif indicizzate per continente + consenso tra annotatori
# (stessa logica identica a pixel_level_metrics.py / patchcore_localization_figures.py).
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
    """base es. 'LC08_..._RT_p00177' (senza _post)."""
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


BURN_FRAC = 0.20   # solo per la scelta dell'orientamento
UPSAMPLE_MODE = "bilinear"


# ==========================================================================
# I/O
# ==========================================================================
def stem_key(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


def load_pixel_mask(base, mask_root):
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
    if not rgb_dir:
        return None
    p = os.path.join(rgb_dir, key + ".png")
    if not os.path.exists(p):
        return None
    try:
        from PIL import Image
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        return None


def downsample_mask_frac(m, side):
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def upsample_scoremap(grid, out_hw, mode=UPSAMPLE_MODE):
    t = torch.from_numpy(np.ascontiguousarray(grid)).float()[None, None]
    if mode == "bilinear":
        up = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
    else:
        up = F.interpolate(t, size=out_hw, mode="nearest")
    return up[0, 0].numpy()


def load_patches(patches_csv):
    df = pd.read_csv(patches_csv)

    def pick(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None
    c_img = pick(["image_name", "image", "filename", "name"])
    c_idx = pick(["patch_index", "patch_id", "index", "idx"])
    c_sc  = pick(["patch_score", "score", "anomaly_score", "value"])
    if c_img is None or c_idx is None or c_sc is None:
        raise ValueError(f"Colonne non riconosciute in {patches_csv}: {list(df.columns)}")
    df = df.rename(columns={c_img: "image_name", c_idx: "patch_index", c_sc: "patch_score"})
    df["_key"] = df["image_name"].map(stem_key)
    df = df.sort_values(["_key", "patch_index"])
    return {k: g["patch_score"].to_numpy(float) for k, g in df.groupby("_key", sort=False)}


def as_square_grid(scores):
    n = len(scores)
    side = int(round(np.sqrt(n)))
    if side * side != n or side < 2:
        return None
    return scores.reshape(side, side)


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
        pools["normal"]["s"].append(grid.ravel());     pools["normal"]["y"].append(yb)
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
    return orient


# ==========================================================================
# Raccolta pixel (score + label) per tutte le immagini POST con GT valida
# ==========================================================================
def collect_pixels(by_key, mask_loader, orient):
    """Ritorna la lista di record per immagine: dict(key, base, heat[H,W], mask[H,W])."""
    records = []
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
        H, W = mask.shape
        heat = upsample_scoremap(grid, (H, W))
        records.append({"key": k, "base": base, "heat": heat, "mask": mask})
    return records


def threshold_at_tpr(burn_scores, tpr_target=0.95):
    """Soglia tau tale che una frazione tpr_target dei pixel bruciati resta sopra tau.
    Con 'anomalo = score alto', tau = percentile (1-tpr_target)*100 degli score bruciati."""
    q = (1.0 - tpr_target) * 100.0
    return float(np.percentile(burn_scores, q))


def seg_scores(pred, gt):
    """pred, gt: bool array. Ritorna dict con TP/FP/FN/TN e metriche."""
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr       = fp / (fp + tn) if (fp + tn) else float("nan")
    iou       = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    dice      = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "fpr": fpr,
            "iou": iou, "dice": dice}


# ==========================================================================
# Figura: RGB | heatmap | maschera predetta (TP/FP/FN) | maschera GT
# ==========================================================================
def make_seg_figure(rec, tau, rgb, out_png, cmap="inferno"):
    key, heat, mask = rec["key"], rec["heat"], rec["mask"]
    H, W = mask.shape
    gt = mask > 0.5
    pred = heat >= tau

    # mappa TP/FP/FN: verde=TP, rosso=FP, blu=FN
    tpfpfn = np.zeros((H, W, 3), dtype=np.float32)
    tpfpfn[gt & pred]   = [0.1, 0.8, 0.1]   # TP verde
    tpfpfn[~gt & pred]  = [0.9, 0.1, 0.1]   # FP rosso
    tpfpfn[gt & ~pred]  = [0.1, 0.3, 0.9]   # FN blu

    has_rgb = rgb is not None
    if has_rgb and rgb.shape[:2] != (H, W):
        from PIL import Image
        rgb = np.asarray(
            Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((W, H)),
            dtype=np.float32) / 255.0

    ncols = 4
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4.6))

    if has_rgb:
        axes[0].imshow(rgb)
    else:
        axes[0].imshow(heat, cmap=cmap)
    axes[0].set_title("RGB"); axes[0].axis("off")

    # heatmap
    lo, hi = np.percentile(heat, 2), np.percentile(heat, 98)
    if hi <= lo:
        hi = lo + 1e-6
    im = axes[1].imshow(heat, cmap=cmap, norm=Normalize(lo, hi))
    axes[1].set_title("Heatmap anomalia"); axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # TP/FP/FN
    axes[2].imshow(tpfpfn)
    axes[2].set_title("Segmentazione\n(verde=TP  rosso=FP  blu=FN)"); axes[2].axis("off")

    # GT
    axes[3].imshow(gt, cmap="gray"); axes[3].set_title("Maschera GT"); axes[3].axis("off")

    sc = seg_scores(pred, gt)
    fig.suptitle(f"{key}   |   IoU={sc['iou']:.2f}  Dice={sc['dice']:.2f}  "
                 f"prec={sc['precision']:.2f}  rec={sc['recall']:.2f}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
# Pipeline per un singolo _patches.csv
# ==========================================================================
def run_one(name, patches_csv, out_dir, mask_loader, rgb_dir, tpr_targets,
            make_figs, max_figs, cmap):
    """tpr_targets: lista di TPR target. La raccolta pixel (fase costosa) viene fatta
    UNA sola volta e riusata per ciascun target -> molto piu' efficiente che rilanciare
    lo script una volta per soglia (utile per l'esperimento 'soglia diversa')."""
    print(f"\n=== {name}  ({patches_csv})")
    by_key = load_patches(patches_csv)
    orient = choose_orientation(by_key, mask_loader)
    records = collect_pixels(by_key, mask_loader, orient)
    if not records:
        print("[WARN] nessuna immagine POST con GT valida. Salto.")
        return []
    print(f"[INFO] orientamento={orient} | immagini valide={len(records)}")

    # pool globale di tutti i pixel (raccolto una sola volta, riusato per ogni tpr_target)
    all_scores = np.concatenate([r["heat"].ravel() for r in records])
    all_labels = np.concatenate([(r["mask"] > 0.5).ravel() for r in records])
    burn_scores = all_scores[all_labels]
    if burn_scores.size == 0:
        print("[WARN] nessun pixel bruciato. Salto.")
        return []

    results = []
    for i, tpr_target in enumerate(tpr_targets):
        # soglia a TPR = target (idea FPR@95TPR)
        tau = threshold_at_tpr(burn_scores, tpr_target)
        pred = all_scores >= tau
        glob = seg_scores(pred, all_labels)
        print(f"[INFO] tau(TPR={tpr_target:.0%}) = {tau:.5f} | "
              f"FPR@{tpr_target:.0%}={glob['fpr']:.3f}  IoU={glob['iou']:.3f}  "
              f"Dice={glob['dice']:.3f}  prec={glob['precision']:.3f}  rec={glob['recall']:.3f}")

        # metriche per-immagine (stessa tau globale)
        per_iou, per_dice = [], []
        for r in records:
            gt = r["mask"] > 0.5
            pr = r["heat"] >= tau
            sc = seg_scores(pr, gt)
            if np.isfinite(sc["iou"]):
                per_iou.append(sc["iou"])
            if np.isfinite(sc["dice"]):
                per_dice.append(sc["dice"])

        result = {
            "backbone": name, "orientation": orient, "num_images": len(records),
            "tpr_target": tpr_target, "threshold": tau,
            "fpr_at_tpr": glob["fpr"], "precision": glob["precision"], "recall": glob["recall"],
            "iou_global": glob["iou"], "dice_global": glob["dice"],
            "iou_perimg_mean": float(np.mean(per_iou)) if per_iou else float("nan"),
            "iou_perimg_median": float(np.median(per_iou)) if per_iou else float("nan"),
            "dice_perimg_mean": float(np.mean(per_dice)) if per_dice else float("nan"),
            "dice_perimg_median": float(np.median(per_dice)) if per_dice else float("nan"),
            "tp": glob["tp"], "fp": glob["fp"], "fn": glob["fn"], "tn": glob["tn"],
        }
        results.append(result)

        # figure (solo per il primo tpr_target della lista, per non moltiplicare il lavoro grafico)
        if make_figs and i == 0:
            fig_dir = os.path.join(out_dir, "figs", name)
            os.makedirs(fig_dir, exist_ok=True)
            scored = []
            for r in records:
                gt = r["mask"] > 0.5
                pr = r["heat"] >= tau
                scored.append((seg_scores(pr, gt)["iou"], r))
            scored.sort(key=lambda t: (np.nan_to_num(t[0], nan=-1)), reverse=True)
            sel = scored[:max_figs] if max_figs and max_figs > 0 else scored
            for _, r in sel:
                rgb = load_rgb(r["key"], rgb_dir)
                make_seg_figure(r, tau, rgb, os.path.join(fig_dir, r["key"] + ".png"), cmap=cmap)
            print(f"[OK] {len(sel)} figure -> {fig_dir}")

    return results


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Segmentazione PatchCore via soglia a TPR target (FPR95).")
    ap.add_argument("--patches", help="Un singolo file _patches.csv.")
    ap.add_argument("--all", action="store_true", help="Tutte le backbone del REGISTRY.")
    ap.add_argument("--only", nargs="+", default=None, help="Con --all: solo queste backbone.")
    ap.add_argument("--out-dir", default="segmentazione")
    ap.add_argument("--dataset", choices=["floga", "activefire"], default="floga",
                    help="floga (REGISTRY, maschere .pt) oppure activefire "
                         "(REGISTRY_ACTIVEFIRE, maschere .tif con annotatori).")
    ap.add_argument("--mask-root", default=MASK_ROOT_DEFAULT,
                    help="Root delle GT mask FLOGA. Ignorato per --dataset activefire.")
    ap.add_argument("--rgb-dir", default=None,
                    help="Cartella RGB gia' generate. Default: RGB_floga per FLOGA, "
                         "RGB_activefire per ActiveFire.")
    ap.add_argument("--tpr", type=float, default=0.95,
                    help="TPR target per scegliere la soglia (default 0.95 -> idea FPR@95TPR).")
    ap.add_argument("--tpr-sweep", type=float, nargs="+", default=None,
                    help="Lista di TPR target da valutare in un solo passaggio per backbone "
                         "(riusa la stessa raccolta pixel, molto piu' efficiente che rilanciare "
                         "lo script una volta per soglia). Se presente, ignora --tpr. "
                         "Es: --tpr-sweep 0.95 0.90 0.80")
    ap.add_argument("--figs", action="store_true", help="Genera anche le figure delle maschere.")
    ap.add_argument("--max", type=int, default=15, help="Numero figure per backbone (0 = tutte).")
    ap.add_argument("--cmap", default="inferno")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tpr_list = args.tpr_sweep if args.tpr_sweep else [args.tpr]
    rows = []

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

    if args.all or args.only:
        keys = list(registry.keys())
        if args.only:
            keys = [k for k in keys if k in set(args.only)]
        for k in keys:
            csv = registry[k]
            if not os.path.exists(csv):
                print(f"[SKIP] {k}: manca {csv}")
                continue
            res_list = run_one(k, csv, args.out_dir, mask_loader, rgb_dir,
                               tpr_list, args.figs, args.max, args.cmap)
            rows.extend(res_list)
    else:
        if not args.patches:
            raise SystemExit("Usa --patches <file.csv>, oppure --all / --only <backbone>.")
        if not os.path.exists(args.patches):
            raise SystemExit(f"File non trovato: {args.patches}")
        name = os.path.splitext(os.path.basename(args.patches))[0]
        res_list = run_one(name, args.patches, args.out_dir, mask_loader, rgb_dir,
                           tpr_list, args.figs, args.max, args.cmap)
        rows.extend(res_list)

    if not rows:
        print("[INFO] Nessun risultato.")
        return
    out_csv = os.path.join(args.out_dir, "segmentation_metrics_summary.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[INFO] Metriche segmentazione -> {out_csv}")
    print("[INFO] DONE.")


if __name__ == "__main__":
    main()

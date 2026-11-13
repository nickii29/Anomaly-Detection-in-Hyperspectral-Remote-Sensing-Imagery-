#!/usr/bin/env python3
"""
pixel_level_metrics.py  (v3)
============================
Metriche di segmentazione per PatchCore/SubspaceAD su ActiveFire_baby, a partire
dagli score patch-level ("*_patches.csv": image_name,patch_index,patch_score).

PROTOCOLLO (invariato): la soglia viene SEMPRE scelta sul VAL set e poi
riapplicata FISSA al TEST set. Le metriche finali si calcolano solo sul TEST.

-------------------------------------------------------------------------------
CRITERI DI SOGLIA (sempre sul VAL)
  argmax_f1 : soglia che massimizza l'F1 sul VAL (criterio GMATICS).
  tpr@X     : tau = percentile (1-X)*100 degli score dei campioni di fuoco del
              VAL (una frazione X del fuoco di VAL resta sopra soglia).
              --tpr-targets 0.70 0.80 0.90 0.95

LIVELLO (--level)
  pixel : un campione per pixel 256x256 (griglia upsamplata, vedi --upsample).
  patch : un campione per patch (risoluzione nativa del modello); label = 1 se
          la patch contiene >= --min-fire-pixels pixel di fuoco.

UPSAMPLING patch -> pixel (--upsample, solo --level pixel)
  nearest   : ogni pixel prende lo score della sua patch (blocchi).
  bilinear  : interpolazione bilineare (align_corners=False, come torch).
  patchcore : bilineare + filtro gaussiano sigma=--gauss-sigma (default 4):
              procedura standard del paper PatchCore (Roth et al., CVPR 2022).

NORMALIZZAZIONE DEGLI SCORE PER IMMAGINE (--score-norm, prima dell'upsampling)
  none        : score PatchCore grezzi (default).
  image_median: score - mediana delle patch della stessa immagine.
  image_zscore: (score - mediana) / (MAD*1.4826 + eps) per immagine.
  image_max_ratio: score / massimo dell'immagine (valori in (0,1]). Usata con
              il gate (--image-gate-tpr) realizza la SOGLIA RELATIVA
              ALL'IMMAGINE: 1) il gate decide se l'immagine ha un fuoco;
              2) dentro le immagini promosse si accendono le patch con
              score >= alfa * massimo dell'immagine, con alfa scelto sul VAL
              (argmax F1 / F2 / TPR). Senza gate accenderebbe la patch massima
              di OGNI immagine: lo script lo impedisce.

ESCLUSIONE DELLE ZONE SENZA DATI (--exclude-nodata, --nodata-max-frac F)
  Un pixel e' "senza dati" se tutte e 3 le bande sono <= 0 o non finite (il
  bordo nero della strisciata Landsat). Le patch con una frazione di pixel
  senza dati > F (default 0 = basta un pixel) sono ESCLUSE da tutto: scelta
  della soglia, metriche, PR-AUC, oracolo, gate (lo score immagine diventa il
  massimo delle sole patch valide).

CRITERIO F-BETA (--fbeta 2): soglia che massimizza l'F-beta sul VAL
  (beta=2: il recall pesa il doppio della precision). Riga "argmax_f2".
  Serve a ridurre i falsi allarmi "di scena" (immagini con tutte le patch alte).

FILTRO A DUE STADI (--image-gate-tpr X, opzionale)
  Score immagine = max delle patch (score grezzi). Soglia immagine calibrata sul
  VAL in modo da tenere una frazione X delle immagini di VAL con fuoco. Le
  immagini sotto soglia non producono nessun pixel/patch positivo. La soglia
  di segmentazione (argmax F1 / TPR) si sceglie sul VAL usando solo le immagini
  che passano il gate; nelle tabelle il TPR e' quello complessivo (include il
  fuoco perso dal gate).

-------------------------------------------------------------------------------
METRICHE (tutte sul TEST, alla soglia scelta sul VAL)
  micro (pool di tutti i campioni): TPR, FPR, precision, F1(=Dice), IoU,
        % campioni predetti; PR-AUC (indipendente dalla soglia) e rapporto
        PR-AUC / prevalenza (= quante volte meglio del caso).
  macro (per immagine, solo immagini con fuoco): IoU e F1 medi.
  falsi allarmi per immagine: frazione delle immagini SENZA fuoco con almeno
        un campione predetto positivo.
  evento (solo --level pixel): ogni componente connessa (8-connettivita') della
        maschera GT e' un "fuoco"; e' rilevato se almeno un suo pixel e'
        predetto positivo. event_recall = fuochi rilevati / fuochi totali;
        fp_regions_per_image = regioni predette (componenti connesse) che non
        toccano nessun fuoco, in media per immagine.
  oracolo pixel: F1/IoU accendendo ESATTAMENTE le patch che contengono fuoco
        (massimo raggiungibile a livello pixel con quella griglia).
  bootstrap (--bootstrap N, default 1000): intervalli di confidenza al 95%
        ricampionando le IMMAGINI del test (F1, IoU, precision, recall, e
        event_recall). --bootstrap 0 per disattivarlo.

Regola di decisione: positivo se score >= soglia.

La griglia viene dedotta dal numero di patch per immagine (deve essere quadrata),
oppure passa --grid-h/--grid-w. patch_index in row-major (row*W + col).
Solo le immagini "_post" hanno maschera di fuoco. Maschera: .bin float32
(256,256) da mask_path nel manifest.csv; pixel > 0.5 = fuoco.

USO (una combinazione per lancio; il CSV di output e' cumulativo, una riga per
backbone x livello x upsampling x normalizzazione x gate x criterio):
  python3 segmentazione/pixel_level_metrics.py \
    --val-patches-csv  .../activefire_baby_frozen_hyperfree_val/random/0.1_patches.csv \
    --test-patches-csv .../activefire_baby_frozen_hyperfree/random/0.1_patches.csv \
    --manifest-csv /data/datasets/ActiveFire_baby/manifest.csv \
    --dataset-root /data/datasets/ActiveFire_baby \
    --backbone hyperfree_frozen --level pixel --upsample patchcore \
    --output-csv pixel_metrics_activefire_baby.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


# ---------------------------------------------------------------------------
# 1) Manifest: sample_key -> {mask_path, split, has_burnt, image_path}
# ---------------------------------------------------------------------------
def load_manifest(manifest_csv: Path) -> dict:
    info = {}
    with manifest_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            info[row["sample_key"]] = {
                "mask_path": row["mask_path"],
                "split": row["split"],
                "has_burnt": int(row["has_burnt"]),
                "image_path": row.get("image_path", ""),
            }
    return info


# ---------------------------------------------------------------------------
# 2) Patch-level CSV -> per immagine, griglia (H, W) di score, solo "_post"
# ---------------------------------------------------------------------------
def load_patch_grids(patches_csv: Path, grid_h: int | None = None,
                     grid_w: int | None = None) -> dict:
    """{sample_key: np.ndarray (gh, gw)} per le sole immagini "_post".
    Se grid_h/grid_w sono None la griglia e' dedotta (quadrata)."""
    raw = defaultdict(dict)
    with patches_csv.open("r", newline="") as f:
        for row in csv.DictReader(f):
            stem = Path(row["image_name"]).stem
            raw[stem][int(row["patch_index"])] = float(row["patch_score"])

    grids = {}
    for stem, idx_to_score in raw.items():
        if not stem.lower().endswith("_post"):
            continue
        n = len(idx_to_score)
        if grid_h is None or grid_w is None:
            side = int(round(np.sqrt(n)))
            if side * side != n:
                print(f"[WARN] {stem}: {n} patch, griglia non quadrata; "
                      f"passa --grid-h/--grid-w. Salto.")
                continue
            gh, gw = side, side
        else:
            gh, gw = grid_h, grid_w
        if n != gh * gw:
            print(f"[WARN] {stem}: attesi {gh * gw} patch, trovati {n}; salto.")
            continue
        sample_key = stem[: -len("_post")]
        flat = np.array([idx_to_score[i] for i in range(n)], dtype=np.float64)
        grids[sample_key] = flat.reshape(gh, gw)
    return grids


# ---------------------------------------------------------------------------
# 3) Maschera pixel-level (256x256 float32 .bin) -> binaria uint8
# ---------------------------------------------------------------------------
def load_mask(dataset_root: Path, mask_path: str, mask_shape=(256, 256)) -> np.ndarray:
    arr = np.fromfile(dataset_root / mask_path, dtype=np.float32)
    if arr.size != mask_shape[0] * mask_shape[1]:
        raise ValueError(
            f"{mask_path}: {arr.size} float32, attesi {mask_shape[0] * mask_shape[1]}"
        )
    return (arr.reshape(mask_shape) > 0.5).astype(np.uint8)


def load_nodata_mask(dataset_root: Path, image_path: str, mask_shape=(256, 256)) -> np.ndarray | None:
    """Pixel senza dati dell'immagine POST (.bin float32 band-interleaved HWC,
    3 bande): True dove tutte le bande sono <= 0 o non finite."""
    if not image_path:
        return None
    f = dataset_root / image_path
    if not f.is_file():
        return None
    arr = np.fromfile(f, dtype=np.float32)
    if arr.size != 3 * mask_shape[0] * mask_shape[1]:
        return None
    img = arr.reshape(mask_shape[0], mask_shape[1], 3)
    bad = ~np.isfinite(img) | (img <= 0)
    return bad.all(axis=2)


# ---------------------------------------------------------------------------
# 4) Upsampling griglia -> pixel
# ---------------------------------------------------------------------------
def upsample_nearest(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    gh, gw = grid.shape
    oh, ow = out_shape
    if oh % gh == 0 and ow % gw == 0:
        return np.repeat(np.repeat(grid, oh // gh, axis=0), ow // gw, axis=1)
    rows = np.minimum((np.arange(oh) * gh) // oh, gh - 1)
    cols = np.minimum((np.arange(ow) * gw) // ow, gw - 1)
    return grid[np.ix_(rows, cols)]


def _bilinear_weights(n_in: int, n_out: int):
    """Indici e pesi 1D per interpolazione bilineare con align_corners=False
    (stessa convenzione di torch.nn.functional.interpolate)."""
    scale = n_in / n_out
    src = (np.arange(n_out) + 0.5) * scale - 0.5
    src = np.clip(src, 0, n_in - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = src - i0
    return i0, i1, 1.0 - w1, w1


def upsample_bilinear(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    gh, gw = grid.shape
    oh, ow = out_shape
    r0, r1, wr0, wr1 = _bilinear_weights(gh, oh)
    c0, c1, wc0, wc1 = _bilinear_weights(gw, ow)
    rows = grid[r0, :] * wr0[:, None] + grid[r1, :] * wr1[:, None]      # (oh, gw)
    return rows[:, c0] * wc0[None, :] + rows[:, c1] * wc1[None, :]      # (oh, ow)


def upsample_scores(grid: np.ndarray, out_shape: tuple[int, int], mode: str,
                    sigma: float = 4.0) -> np.ndarray:
    if mode == "nearest":
        return upsample_nearest(grid, out_shape)
    up = upsample_bilinear(grid, out_shape)
    if mode == "patchcore":
        from scipy.ndimage import gaussian_filter
        up = gaussian_filter(up, sigma=sigma, mode="nearest")
    return up


def normalize_grid(grid: np.ndarray, mode: str, valid: np.ndarray | None = None) -> np.ndarray:
    if mode == "none":
        return grid
    ref = grid[valid] if (valid is not None and valid.any()) else grid.ravel()
    if mode == "image_max_ratio":
        mx = float(ref.max())
        return grid / mx if mx > 0 else grid
    med = np.median(ref)
    if mode == "image_median":
        return grid - med
    if mode == "image_zscore":
        mad = np.median(np.abs(ref - med)) * 1.4826
        return (grid - med) / (mad + 1e-8)
    raise ValueError(mode)


def patch_fire_counts(mask: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """Pixel di fuoco per cella della griglia (stesso mapping di upsample_nearest)."""
    H, W = mask.shape
    rows = np.minimum((np.arange(H) * gh) // H, gh - 1)
    cols = np.minimum((np.arange(W) * gw) // W, gw - 1)
    counts = np.zeros((gh, gw), dtype=np.int64)
    np.add.at(counts, (np.repeat(rows[:, None], W, 1), np.repeat(cols[None, :], H, 0)),
              mask.astype(np.int64))
    return counts


# ---------------------------------------------------------------------------
# 5) Caricamento di uno split: una "record" per immagine
# ---------------------------------------------------------------------------
def load_split(patches_csv: Path, manifest: dict, dataset_root: Path, split_name: str,
               grid_h=None, grid_w=None, mask_shape=(256, 256),
               exclude_nodata: bool = False, nodata_max_frac: float = 0.0) -> list[dict]:
    grids = load_patch_grids(patches_csv, grid_h, grid_w)
    recs = []
    for key, grid in sorted(grids.items()):
        meta = manifest.get(key)
        if meta is None:
            print(f"[WARN] {key}: non trovato nel manifest, salto.")
            continue
        if meta["split"] != split_name:
            print(f"[WARN] {key}: split manifest={meta['split']!r} != atteso {split_name!r}; salto.")
            continue
        mask = load_mask(dataset_root, meta["mask_path"], mask_shape)
        rec = {"key": key, "grid": grid, "mask": mask,
               "has_fire": bool(mask.any()),
               "counts": patch_fire_counts(mask, *grid.shape)}
        if exclude_nodata:
            nd = load_nodata_mask(dataset_root, meta.get("image_path", ""), mask_shape)
            if nd is None:
                raise RuntimeError(f"{key}: immagine non leggibile per --exclude-nodata "
                                   f"(image_path={meta.get('image_path', '')!r}).")
            gh, gw = grid.shape
            area = patch_fire_counts(np.ones(mask_shape, np.uint8), gh, gw)
            frac = patch_fire_counts(nd.astype(np.uint8), gh, gw) / np.maximum(area, 1)
            vp = frac <= nodata_max_frac
            rec["valid_patch"] = vp
            rec["valid_pix"] = upsample_nearest(vp.astype(np.uint8), mask_shape).astype(bool)
            rec["has_fire"] = bool((mask.astype(bool) & rec["valid_pix"]).any())
        recs.append(rec)
    if not recs:
        raise RuntimeError(f"Nessuna immagine valida trovata per split={split_name!r}.")
    return recs


def build_samples(recs: list[dict], level: str, upsample: str, sigma: float,
                  score_norm: str, min_fire_pixels: int, mask_shape) -> None:
    """Aggiunge a ogni record 'scores' e 'labels' (array 2D) al livello scelto."""
    for r in recs:
        vp = r.get("valid_patch")
        g = normalize_grid(r["grid"], score_norm, vp)
        if level == "patch":
            r["scores"] = g.astype(np.float64)
            r["labels"] = (r["counts"] >= min_fire_pixels).astype(np.uint8)
            r["valid"] = vp if vp is not None else np.ones(g.shape, bool)
        else:
            r["scores"] = upsample_scores(g, mask_shape, upsample, sigma).astype(np.float32)
            r["labels"] = r["mask"]
            vpx = r.get("valid_pix")
            r["valid"] = vpx if vpx is not None else np.ones(mask_shape, bool)


def oracle_pixel(recs: list[dict], mask_shape) -> dict:
    tp = fp = 0
    for r in recs:
        on = upsample_nearest((r["counts"] > 0).astype(np.uint8), mask_shape).astype(bool)
        m = r["mask"].astype(bool)
        if "valid_pix" in r:
            on &= r["valid_pix"]; m &= r["valid_pix"]
        tp += int(np.sum(on & m))
        fp += int(np.sum(on & ~m))
    return {"f1": 2 * tp / (2 * tp + fp) if tp else 0.0,
            "iou": tp / (tp + fp) if tp else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0}


def pool_pixels(patches_csv: Path, manifest: dict, dataset_root: Path, split_name: str,
                grid_h=None, grid_w=None, mask_shape=(256, 256)):
    """Compatibilita' con block_level_fp_analysis.py: pool pixel (upsampling
    nearest, score grezzi). Ritorna (scores, labels, n_immagini)."""
    recs = load_split(patches_csv, manifest, dataset_root, split_name, grid_h, grid_w, mask_shape)
    build_samples(recs, "pixel", "nearest", 4.0, "none", 1, mask_shape)
    s = np.concatenate([r["scores"].ravel() for r in recs]).astype(np.float64)
    y = np.concatenate([r["labels"].ravel() for r in recs]).astype(np.uint8)
    return s, y, len(recs)


# ---------------------------------------------------------------------------
# 6) Filtro a due stadi (gate a livello immagine)
# ---------------------------------------------------------------------------
def image_score_max(r: dict) -> float:
    """Score immagine per il gate = massimo delle patch (solo patch valide se
    --exclude-nodata; -inf se non ne resta nessuna)."""
    vp = r.get("valid_patch")
    if vp is None:
        return float(r["grid"].max())
    return float(r["grid"][vp].max()) if vp.any() else float("-inf")


def image_gate_threshold(val_recs: list[dict], tpr: float) -> float:
    s = np.sort([image_score_max(r) for r in val_recs if r["has_fire"]])
    if s.size == 0:
        raise RuntimeError("Nessuna immagine di VAL con fuoco: impossibile calibrare il gate.")
    k = min(max(int(np.floor((1.0 - tpr) * s.size + 1e-9)), 0), s.size - 1)
    return float(s[k])


def apply_gate(recs: list[dict], gate_thr: float | None) -> None:
    for r in recs:
        r["gated_out"] = bool(gate_thr is not None and image_score_max(r) < gate_thr)


def pooled(recs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Score e label concatenati delle sole immagini che passano il gate
    (tutte, se il gate non e' attivo): la soglia di segmentazione si sceglie
    sulle immagini che arrivano davvero al secondo stadio. Con il gate attivo il
    TPR target vale quindi sul fuoco delle immagini promosse; il TPR complessivo
    (che include il fuoco perso dal gate) e' quello riportato nelle tabelle."""
    keep = [r for r in recs if not r.get("gated_out")]
    if not keep:
        raise RuntimeError("Il gate immagine ha escluso tutte le immagini del VAL.")
    scores = np.concatenate([r["scores"][r["valid"]] for r in keep]).astype(np.float64)
    labels = np.concatenate([r["labels"][r["valid"]] for r in keep]).astype(np.uint8)
    return scores, labels


# ---------------------------------------------------------------------------
# 7) Criteri di soglia (SOLO sul VAL)
# ---------------------------------------------------------------------------
def pick_threshold_argmax_f1(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    prec, rec, thresholds = precision_recall_curve(labels, scores)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = int(np.argmax(f1s[:-1]))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def pick_threshold_argmax_fbeta(scores: np.ndarray, labels: np.ndarray, beta: float) -> tuple[float, float]:
    prec, rec, thresholds = precision_recall_curve(labels, scores)
    b2 = beta * beta
    fb = (1 + b2) * prec * rec / (b2 * prec + rec + 1e-8)
    best_idx = int(np.argmax(fb[:-1]))
    return float(thresholds[best_idx]), float(fb[best_idx])


def pick_threshold_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr_target: float) -> float:
    """tau = percentile 'lower' (1 - tpr)*100 degli score di fuoco: TPR(VAL) >= target."""
    fire_scores = np.sort(scores[labels == 1])
    n = fire_scores.size
    if n == 0:
        raise RuntimeError("Nessun campione di fuoco nel VAL: impossibile calcolare la soglia a TPR.")
    k = min(max(int(np.floor((1.0 - tpr_target) * n + 1e-9)), 0), n - 1)
    return float(fire_scores[k])


def pr_auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(labels, scores)
    return float(auc(rec, prec))


# ---------------------------------------------------------------------------
# 8) Valutazione per immagine a soglia fissa
# ---------------------------------------------------------------------------
def per_image_eval(recs: list[dict], thr: float, level: str) -> dict:
    """Conteggi per immagine (servono a micro, macro, falsi allarmi, eventi e
    bootstrap)."""
    from scipy.ndimage import label as cc_label
    struct = np.ones((3, 3), dtype=int)
    n = len(recs)
    tp = np.zeros(n, np.int64); fp = np.zeros(n, np.int64)
    fn = np.zeros(n, np.int64); tn = np.zeros(n, np.int64)
    ev_tot = np.zeros(n, np.int64); ev_hit = np.zeros(n, np.int64); fp_reg = np.zeros(n, np.int64)
    has_fire = np.array([r["has_fire"] for r in recs])
    for i, r in enumerate(recs):
        va = r["valid"]
        gt = r["labels"].astype(bool) & va
        pred = (r["scores"] >= thr) & va & (not r.get("gated_out", False))
        tp[i] = np.sum(pred & gt); fp[i] = np.sum(pred & ~gt)
        fn[i] = np.sum(~pred & gt); tn[i] = np.sum(~pred & ~gt & va)
        if level == "pixel":
            lab_gt, n_gt = cc_label(gt, structure=struct)
            ev_tot[i] = n_gt
            if n_gt:
                hit_ids = np.unique(lab_gt[pred & gt])
                ev_hit[i] = int(np.sum(hit_ids > 0))
            if pred.any():
                lab_pr, n_pr = cc_label(pred, structure=struct)
                if n_pr:
                    touching = np.unique(lab_pr[pred & gt])
                    fp_reg[i] = n_pr - int(np.sum(touching > 0))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "has_fire": has_fire,
            "ev_tot": ev_tot, "ev_hit": ev_hit, "fp_reg": fp_reg}


def summarize(pe: dict, idx: np.ndarray | None = None, level: str = "pixel") -> dict:
    if idx is None:
        idx = np.arange(len(pe["tp"]))
    tp, fp, fn, tn = (int(pe[k][idx].sum()) for k in ("tp", "fp", "fn", "tn"))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    out = {"tpr": rec, "fpr": fpr, "precision": prec, "f1": f1, "iou": iou,
           "frac_pred": (tp + fp) / max(tp + fp + fn + tn, 1),
           "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    hf = pe["has_fire"][idx]
    # macro sulle immagini con fuoco
    tpi, fpi, fni = pe["tp"][idx][hf], pe["fp"][idx][hf], pe["fn"][idx][hf]
    den_iou = tpi + fpi + fni
    den_f1 = 2 * tpi + fpi + fni
    out["macro_iou"] = float(np.mean(np.where(den_iou > 0, tpi / np.maximum(den_iou, 1), 0.0))) if hf.any() else float("nan")
    out["macro_f1"] = float(np.mean(np.where(den_f1 > 0, 2 * tpi / np.maximum(den_f1, 1), 0.0))) if hf.any() else float("nan")
    # falsi allarmi sulle immagini senza fuoco
    nf = ~hf
    out["frac_nofire_img_con_falsi_allarmi"] = float(np.mean(pe["fp"][idx][nf] > 0)) if nf.any() else float("nan")
    if level == "pixel":
        et = int(pe["ev_tot"][idx].sum())
        out["event_recall"] = int(pe["ev_hit"][idx].sum()) / et if et else float("nan")
        out["n_eventi"] = et
        out["fp_regions_per_image"] = float(pe["fp_reg"][idx].mean())
    return out


def bootstrap_ci(pe: dict, level: str, n_boot: int, seed: int = 0) -> dict:
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    n = len(pe["tp"])
    keys = ["f1", "iou", "precision", "tpr"] + (["event_recall"] if level == "pixel" else [])
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = summarize(pe, idx, level)
        for k in keys:
            vals[k].append(s[k])
    out = {}
    for k in keys:
        v = np.array(vals[k], dtype=float)
        v = v[np.isfinite(v)]
        out[f"{k}_ci_lo"] = float(np.percentile(v, 2.5)) if v.size else float("nan")
        out[f"{k}_ci_hi"] = float(np.percentile(v, 97.5)) if v.size else float("nan")
    return out


# ---------------------------------------------------------------------------
# 9) CSV cumulativo
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    "backbone", "level", "upsample", "score_norm", "image_gate_tpr", "criterion",
    "tpr_target", "threshold",
    "val_tpr", "val_precision", "val_f1",
    "test_tpr", "test_fpr", "test_precision", "test_f1", "test_iou", "test_frac_pred",
    "test_macro_iou", "test_macro_f1", "test_frac_nofire_img_con_falsi_allarmi",
    "test_event_recall", "test_n_eventi", "test_fp_regions_per_image",
    "test_f1_ci_lo", "test_f1_ci_hi", "test_iou_ci_lo", "test_iou_ci_hi",
    "test_precision_ci_lo", "test_precision_ci_hi", "test_tpr_ci_lo", "test_tpr_ci_hi",
    "test_event_recall_ci_lo", "test_event_recall_ci_hi",
    "test_tp", "test_fp", "test_fn", "test_tn",
    "val_pr_auc", "test_pr_auc", "test_prevalenza", "test_pr_auc_su_prevalenza",
    "oracle_pixel_f1_test", "oracle_pixel_iou_test", "test_f1_su_oracle",
    "n_val_images", "n_test_images", "n_test_img_gated_out", "grid", "min_fire_pixels",
    "exclude_nodata", "n_test_patch_esclusi_nodata", "n_test_patch_fuoco_esclusi_nodata",
]
CONFIG_KEYS = ("backbone", "level", "upsample", "score_norm", "image_gate_tpr", "exclude_nodata")


def write_rows_csv(out_csv: Path, new_rows: list[dict]) -> None:
    """Sostituisce le righe con la stessa configurazione e tiene tutte le altre."""
    if not new_rows:
        return
    cfg = tuple(str(new_rows[0][k]) for k in CONFIG_KEYS)
    rows = []
    if out_csv.exists():
        with out_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if tuple(str(r.get(k, "")) for k in CONFIG_KEYS) != cfg:
                    rows.append(r)
    rows.extend(new_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 10) main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-patches-csv", required=True)
    ap.add_argument("--test-patches-csv", required=True)
    ap.add_argument("--manifest-csv", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--backbone", default=None,
                    help="Nome della combinazione (default: cartella del test-patches-csv).")
    ap.add_argument("--level", choices=["pixel", "patch"], default="pixel")
    ap.add_argument("--upsample", choices=["nearest", "bilinear", "patchcore"], default="nearest",
                    help="Solo --level pixel. patchcore = bilineare + gaussiano (standard PatchCore).")
    ap.add_argument("--gauss-sigma", type=float, default=4.0)
    ap.add_argument("--score-norm", choices=["none", "image_median", "image_zscore", "image_max_ratio"],
                    default="none")
    ap.add_argument("--exclude-nodata", action="store_true",
                    help="Escludi le patch con pixel senza dati (bordo nero della strisciata).")
    ap.add_argument("--nodata-max-frac", type=float, default=0.0,
                    help="Frazione massima di pixel senza dati per tenere una patch (default 0).")
    ap.add_argument("--fbeta", type=float, nargs="*", default=[],
                    help="Criteri argmax F-beta in piu' (es. --fbeta 2 -> riga argmax_f2).")
    ap.add_argument("--image-gate-tpr", type=float, default=None,
                    help="Filtro a due stadi: frazione di immagini di VAL con fuoco da tenere.")
    ap.add_argument("--min-fire-pixels", type=int, default=1, help="Solo --level patch.")
    ap.add_argument("--tpr-targets", type=float, nargs="+", default=[0.70, 0.80, 0.90, 0.95])
    ap.add_argument("--no-argmax-f1", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="Ricampionamenti bootstrap per gli IC al 95%% (0 = off).")
    ap.add_argument("--grid-h", type=int, default=None)
    ap.add_argument("--grid-w", type=int, default=None)
    ap.add_argument("--mask-h", type=int, default=256)
    ap.add_argument("--mask-w", type=int, default=256)
    ap.add_argument("--output-csv", default=None)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    for t in args.tpr_targets + ([args.image_gate_tpr] if args.image_gate_tpr else []):
        if not (0.0 < t <= 1.0):
            raise SystemExit(f"Valore TPR non valido: {t} (deve essere in (0, 1]).")
    if args.score_norm == "image_max_ratio" and not args.image_gate_tpr:
        raise SystemExit("--score-norm image_max_ratio richiede --image-gate-tpr (soglia relativa "
                         "all'immagine = gate + alfa*massimo); senza gate accenderebbe ogni immagine.")

    backbone = args.backbone or Path(args.test_patches_csv).resolve().parents[1].name
    manifest = load_manifest(Path(args.manifest_csv))
    root = Path(args.dataset_root)
    mshape = (args.mask_h, args.mask_w)
    ups = args.upsample if args.level == "pixel" else "-"
    unit = "patch" if args.level == "patch" else "pixel"

    print(f"[INFO] Backbone: {backbone} | livello: {args.level} | upsampling: {ups} | "
          f"norm: {args.score_norm} | gate immagine: {args.image_gate_tpr} | "
          f"zone senza dati escluse: {args.exclude_nodata}")
    val = load_split(Path(args.val_patches_csv), manifest, root, "val", args.grid_h, args.grid_w, mshape,
                     args.exclude_nodata, args.nodata_max_frac)
    test = load_split(Path(args.test_patches_csv), manifest, root, "test", args.grid_h, args.grid_w, mshape,
                      args.exclude_nodata, args.nodata_max_frac)
    nd_tag = f"frac>{args.nodata_max_frac:g}" if args.exclude_nodata else ""
    n_excl = n_excl_fire = 0
    if args.exclude_nodata:
        for nm, recs in (("VAL", val), ("TEST", test)):
            ne = sum(int((~r["valid_patch"]).sum()) for r in recs)
            nf = sum(int(((~r["valid_patch"]) & (r["counts"] > 0)).sum()) for r in recs)
            ni = sum(int((~r["valid_patch"]).any()) for r in recs)
            tot = sum(r["valid_patch"].size for r in recs)
            print(f"[INFO] zone senza dati ({nm}): escluse {ne}/{tot} patch ({100 * ne / max(tot, 1):.1f}%) "
                  f"in {ni} immagini, di cui {nf} con fuoco.")
            if nm == "TEST":
                n_excl, n_excl_fire = ne, nf
        if n_excl == 0:
            print("[WARN] nessuna patch senza dati trovata nel TEST: controlla come sono codificati i "
                  "pixel senza dati nei .bin (qui: tutte le bande <= 0 o non finite).")
    vg = sorted({r["grid"].shape for r in val}); tg = sorted({r["grid"].shape for r in test})
    if vg != tg:
        print(f"[WARN] griglia VAL {vg} != griglia TEST {tg}: controlla i file.")
    for recs in (val, test):
        build_samples(recs, args.level, args.upsample, args.gauss_sigma, args.score_norm,
                      args.min_fire_pixels, mshape)

    gate_thr = image_gate_threshold(val, args.image_gate_tpr) if args.image_gate_tpr else None
    apply_gate(val, gate_thr); apply_gate(test, gate_thr)
    n_gated = sum(r["gated_out"] for r in test)
    if gate_thr is not None:
        print(f"[INFO] Gate immagine (VAL, TPR immagini={args.image_gate_tpr}): soglia={gate_thr:.6f} | "
              f"TEST: {n_gated}/{len(test)} immagini escluse "
              f"({sum(r['gated_out'] and r['has_fire'] for r in test)} con fuoco).")

    oracle = oracle_pixel(test, mshape)
    v_s, v_y = pooled(val)
    # PR-AUC "del modello": senza gate (il gate e' una scelta di post-processing)
    t_s_raw = np.concatenate([r["scores"][r["valid"]] for r in test]).astype(np.float64)
    t_y = np.concatenate([r["labels"][r["valid"]] for r in test]).astype(np.uint8)
    v_s_raw = np.concatenate([r["scores"][r["valid"]] for r in val]).astype(np.float64)
    v_y_raw = np.concatenate([r["labels"][r["valid"]] for r in val]).astype(np.uint8)
    val_pr_auc, test_pr_auc = pr_auc_score(v_s_raw, v_y_raw), pr_auc_score(t_s_raw, t_y)
    prev = float(t_y.mean())
    print(f"[INFO] VAL: {len(val)} img, {v_y_raw.size} {unit} ({int(v_y_raw.sum())} fuoco) | "
          f"TEST: {len(test)} img, {t_y.size} {unit} ({int(t_y.sum())} fuoco), griglia {tg}")
    print(f"[INFO] ORACOLO pixel (TEST): F1={oracle['f1']:.4f} IoU={oracle['iou']:.4f}")
    print(f"[INFO] PR-AUC: VAL={val_pr_auc:.4f} TEST={test_pr_auc:.4f} | prevalenza TEST={prev:.6f} "
          f"-> {test_pr_auc / max(prev, 1e-12):.1f}x il caso")

    criteria = []
    if not args.no_argmax_f1:
        criteria.append(("argmax_f1", "", pick_threshold_argmax_f1(v_s, v_y)[0]))
    for b in args.fbeta:
        criteria.append((f"argmax_f{b:g}", "", pick_threshold_argmax_fbeta(v_s, v_y, b)[0]))
    for t in sorted(args.tpr_targets, reverse=True):
        criteria.append((f"tpr@{t:.2f}", f"{t:.2f}", pick_threshold_at_tpr(v_s, v_y, t)))

    rows = []
    hdr = (f"{'criterio':>10} {'soglia':>11} |{'TPRval':>7} |{'TPR':>6} {'prec':>7} {'F1':>7} "
           f"{'F1 IC95':>15} {'IoU':>7} {'%pred':>7} {'mIoU':>6} {'FAimg':>6}")
    if args.level == "pixel":
        hdr += f" {'evRec':>6} {'FPreg':>6}"
    print(f"\n==== [{args.level}|{ups}|{args.score_norm}] soglia dal VAL, metriche sul TEST ====")
    print(hdr)
    for crit, tpr_t, thr in criteria:
        pv = per_image_eval(val, thr, args.level)
        sv = summarize(pv, level=args.level)
        pt = per_image_eval(test, thr, args.level)
        st = summarize(pt, level=args.level)
        ci = bootstrap_ci(pt, args.level, args.bootstrap)
        ci_txt = (f"[{ci['f1_ci_lo']:.4f},{ci['f1_ci_hi']:.4f}]" if ci else "-")
        line = (f"{crit:>10} {thr:>11.5f} |{sv['tpr']:>7.3f} |{st['tpr']:>6.3f} {st['precision']:>7.4f} "
                f"{st['f1']:>7.4f} {ci_txt:>15} {st['iou']:>7.4f} {100 * st['frac_pred']:>6.2f}% "
                f"{st['macro_iou']:>6.3f} {st['frac_nofire_img_con_falsi_allarmi']:>6.2f}")
        if args.level == "pixel":
            line += f" {st['event_recall']:>6.3f} {st['fp_regions_per_image']:>6.2f}"
        print(line)
        row = {
            "backbone": backbone, "level": args.level, "upsample": ups,
            "score_norm": args.score_norm,
            "image_gate_tpr": args.image_gate_tpr if args.image_gate_tpr else "",
            "criterion": crit, "tpr_target": tpr_t, "threshold": thr,
            "val_tpr": sv["tpr"], "val_precision": sv["precision"], "val_f1": sv["f1"],
            "test_tpr": st["tpr"], "test_fpr": st["fpr"], "test_precision": st["precision"],
            "test_f1": st["f1"], "test_iou": st["iou"], "test_frac_pred": st["frac_pred"],
            "test_macro_iou": st["macro_iou"], "test_macro_f1": st["macro_f1"],
            "test_frac_nofire_img_con_falsi_allarmi": st["frac_nofire_img_con_falsi_allarmi"],
            "test_event_recall": st.get("event_recall", ""), "test_n_eventi": st.get("n_eventi", ""),
            "test_fp_regions_per_image": st.get("fp_regions_per_image", ""),
            "test_tp": st["tp"], "test_fp": st["fp"], "test_fn": st["fn"], "test_tn": st["tn"],
            "val_pr_auc": val_pr_auc, "test_pr_auc": test_pr_auc, "test_prevalenza": prev,
            "test_pr_auc_su_prevalenza": test_pr_auc / max(prev, 1e-12),
            "oracle_pixel_f1_test": oracle["f1"], "oracle_pixel_iou_test": oracle["iou"],
            "test_f1_su_oracle": (st["f1"] / oracle["f1"] if args.level == "pixel" and oracle["f1"] else ""),
            "n_val_images": len(val), "n_test_images": len(test), "n_test_img_gated_out": n_gated,
            "grid": ";".join(f"{a}x{b}" for a, b in tg),
            "min_fire_pixels": args.min_fire_pixels if args.level == "patch" else "",
            "exclude_nodata": nd_tag,
            "n_test_patch_esclusi_nodata": n_excl if args.exclude_nodata else "",
            "n_test_patch_fuoco_esclusi_nodata": n_excl_fire if args.exclude_nodata else "",
        }
        row.update({f"test_{k}": v for k, v in ci.items()})
        rows.append(row)

    print("\nLegenda: mIoU = IoU medio per immagine (solo immagini con fuoco); FAimg = frazione "
          "di immagini SENZA fuoco con almeno un falso allarme"
          + ("; evRec = frazione di fuochi (componenti connesse) toccati; FPreg = regioni "
             "predette senza fuoco per immagine." if args.level == "pixel" else "."))

    if args.output_csv:
        write_rows_csv(Path(args.output_csv), rows)
        print(f"[INFO] Righe scritte/aggiornate in: {args.output_csv}")
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

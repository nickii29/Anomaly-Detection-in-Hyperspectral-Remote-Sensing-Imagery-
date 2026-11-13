#!/usr/bin/env python3
"""
report_activefire_baby.py
=========================
Dati e figure per il REPORT di segmentazione su ActiveFire_baby, organizzati
IMMAGINE -> PATCH -> PIXEL. Usa SOLO file che esistono gia' (score PatchCore,
maschere, immagini): nessuna nuova estrazione e nessuna modifica agli altri script.

PROTOCOLLO (lo stesso di pixel_level_metrics.py): ogni soglia si sceglie sul VAL
(argmax F1) e si applica fissa al TEST; tutti i numeri sono del TEST.
  immagine : score immagine = media delle patch (file random/0.1.csv scritto da
             full_patchcore_pipeline.py); etichetta = has_burnt. Soglia argmax F1
             sugli score immagine del VAL.
  patch    : patch POSITIVA = contiene almeno 1 pixel di fuoco, NEGATIVA altrimenti.
             Soglia argmax F1 sulle patch del VAL (identica a
             pixel_level_metrics.py --level patch).
  pixel    : upsampling PatchCore (bilineare + gaussiano sigma 4). Soglia argmax F1
             sui pixel del VAL, letta da pixel_metrics_activefire_baby.csv (se manca
             viene ricalcolata).
  Due configurazioni: "base" e "nodata" (patch con pixel senza dati escluse, come
  --exclude-nodata).

NOMI: immagini anomale A01, A02, ... (ordinate per pixel di fuoco, dalla piu'
grande), normali N001, N002, ... (ordine alfabetico della scena). Patch:
<ID>_r<riga>c<colonna>, riga e colonna contate da 0 dall'angolo in alto a sinistra
(es. A07_r3c5).

OUTPUT (--out-dir, default segmentazione/Outputs/report):
  dataset_riepilogo.json            immagini normali/anomale, patch positive/negative, pixel
  oracolo_riepilogo.csv             oracolo per griglia e configurazione (frazione di
                                    pixel di fuoco nelle patch positive, F1, IoU, oracolo
                                    F1-ottimo)
  patch_positive_4x4.csv, _8x8.csv  tutte le patch positive del TEST, per nome
  immagini_anomale.csv              le immagini anomale: dati + esito per ogni backbone
  immagini_normali_falsi_allarmi.csv  normali sbagliate da almeno un backbone
  riepilogo_livelli.csv             metriche per backbone ai tre livelli (base e nodata)
  controlli.txt                     confronto con pixel_metrics_activefire_baby.csv
  fig_oracolo_frazioni.png, fig_oracolo_esempio.png, fig_matrice_anomale.png
  <backbone>/immagini.csv           tutte le immagini del TEST, esito ai tre livelli e
                                    nomi delle patch TP/FP/FN
  <backbone>/patch.csv              tutte le patch del TEST: nome, score, esito, motivo
  <backbone>/patch_esiti_non_tn.csv solo le patch TP, FP, FN (giuste e sbagliate)
  <backbone>/riepilogo.json
  <backbone>/fig_patch_distribuzione.png, fig_fp_motivi.png, fig_immagine_distribuzione.png
  solo per i backbone in --dettaglio:
  <backbone>/mosaico_*.png, panoramica_anomale.png
  <backbone>/immagini/<ID>__<scena>.png   una figura per immagine (anomale + normali
                                    con piu' falsi allarmi)

USO (dalla cartella principale del repo, nell'ambiente con numpy, scipy,
scikit-learn, matplotlib; i percorsi di default sono quelli del server):
  python3 segmentazione/report_activefire_baby.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pixel_level_metrics import (  # noqa: E402
    load_manifest, load_patch_grids, load_mask, load_nodata_mask, patch_fire_counts,
    upsample_nearest, upsample_scores, pick_threshold_argmax_f1,
)
from analisi_qualitativa_activefire_baby import load_image, false_color, cell_box  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Patch, Circle  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.ndimage import binary_dilation, center_of_mass, label as cc_label  # noqa: E402
from sklearn.metrics import roc_auc_score, precision_recall_curve  # noqa: E402

SIGMA = 4.0
MSHAPE = (256, 256)
CFGS = ("base", "nodata")
STRUCT8 = np.ones((3, 3), dtype=int)
COL = {"TP": "#2ca02c", "FP": "#d62728", "FN": "#ffbf00"}
FP_REASONS = ["bordo_senza_dati", "vicino_al_fuoco", "immagine_con_fuoco_lontano", "immagine_senza_fuoco"]
FP_REASON_LABEL = {
    "bordo_senza_dati": "bordo senza dati",
    "vicino_al_fuoco": "vicino al fuoco\n(patch adiacente)",
    "immagine_con_fuoco_lontano": "immagine con fuoco,\nlontano dal fuoco",
    "immagine_senza_fuoco": "immagine\nsenza fuoco",
}
PATCH_CATS = ["localizzata", "solo_falsi_allarmi", "nessuna_patch"]
SIZE_BINS = [(1, 4, "1-4 px"), (5, 19, "5-19 px"), (20, 99, "20-99 px"), (100, 10 ** 9, ">=100 px")]


def log(msg: str) -> None:
    print(msg, flush=True)


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


def safe_auc(y, s) -> float:
    y = np.asarray(y); s = np.asarray(s)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) if isinstance(v, (float, np.floating)) else v for k, v in r.items()})


def size_bin(px: int) -> str:
    for lo, hi, lab in SIZE_BINS:
        if lo <= px <= hi:
            return lab
    return "0 px"


# ---------------------------------------------------------------------------
# Dati condivisi (maschere, pixel senza dati, luminosita') con cache
# ---------------------------------------------------------------------------
class Data:
    def __init__(self, manifest: dict, root: Path):
        self.manifest, self.root = manifest, root
        self._mask, self._nd, self._bright = {}, {}, {}

    def mask(self, key: str) -> np.ndarray:
        if key not in self._mask:
            self._mask[key] = load_mask(self.root, self.manifest[key]["mask_path"], MSHAPE)
        return self._mask[key]

    def nodata(self, key: str) -> np.ndarray:
        if key not in self._nd:
            nd = load_nodata_mask(self.root, self.manifest[key].get("image_path", ""), MSHAPE)
            if nd is None:
                log(f"[WARN] {key}: immagine non leggibile, assumo nessun pixel senza dati.")
                nd = np.zeros(MSHAPE, bool)
            self._nd[key] = nd
        return self._nd[key]

    def image(self, key: str):
        return load_image(self.root, self.manifest, key)

    def brightness(self, key: str, g: int) -> np.ndarray:
        """Luminosita' media (media delle 3 bande, solo pixel con dati) per cella."""
        if (key, g) not in self._bright:
            img = self.image(key)
            nd = self.nodata(key)
            m = np.nanmean(img, axis=0) if img is not None else None
            for gg in sorted({4, 8, g}):
                b = np.full((gg, gg), np.nan)
                if m is not None:
                    for i in range(gg):
                        for j in range(gg):
                            y0, y1, x0, x1 = cell_box(i, j, gg)
                            ok = ~nd[y0:y1, x0:x1]
                            if ok.any():
                                b[i, j] = float(m[y0:y1, x0:x1][ok].mean())
                self._bright[(key, gg)] = b
        return self._bright[(key, g)]


def build_recs(patches_csv: Path, data: Data, split: str) -> list[dict]:
    grids = load_patch_grids(patches_csv)
    recs = []
    for key, grid in sorted(grids.items()):
        meta = data.manifest.get(key)
        if meta is None or meta["split"] != split:
            log(f"[WARN] {key}: assente nel manifest o split diverso da {split!r}; salto.")
            continue
        mask = data.mask(key)
        gh, gw = grid.shape
        counts = patch_fire_counts(mask, gh, gw)
        area = patch_fire_counts(np.ones(MSHAPE, np.uint8), gh, gw)
        ndc = patch_fire_counts(data.nodata(key).astype(np.uint8), gh, gw)
        recs.append({"key": key, "grid": grid, "counts": counts, "area": area,
                     "ndfrac": ndc / np.maximum(area, 1), "valid": ndc == 0,
                     "has_fire": bool(mask.any())})
    if not recs:
        raise RuntimeError(f"Nessuna immagine valida in {patches_csv} (split {split}).")
    return recs


def valid_of(r: dict, cfg: str) -> np.ndarray:
    return r["valid"] if cfg == "nodata" else np.ones_like(r["valid"])


def read_image_scores(img_csv: Path, recs: list[dict], manifest: dict):
    """Score e etichetta immagine dal random/0.1.csv di PatchCore (solo _post);
    per le immagini che mancano: media delle patch e has_burnt."""
    scores, labels, n_csv = {}, {}, 0
    if img_csv.is_file():
        with img_csv.open("r", newline="") as f:
            for row in csv.DictReader(f):
                stem = Path(row["image_name"]).stem
                if not stem.lower().endswith("_post"):
                    continue
                sc = row.get("anomaly_score", row.get("score"))
                scores[stem[:-5]] = float(sc)
                labels[stem[:-5]] = int(row["label"])
                n_csv += 1
    n_fb = 0
    for r in recs:
        if r["key"] not in scores:
            scores[r["key"]] = float(r["grid"].mean())
            labels[r["key"]] = int(manifest[r["key"]]["has_burnt"])
            n_fb += 1
    src = f"{img_csv.name} ({n_csv} righe)" if n_csv else "media delle patch (0.1.csv non trovato)"
    if n_csv and n_fb:
        src += f", {n_fb} immagini prese dalla media delle patch"
    return scores, labels, src


def read_metric_rows(path: Path) -> dict:
    """{(backbone, 'patch'|'pixel', 'base'|'nodata'): riga} per argmax_f1, norm none,
    senza gate (pixel = upsampling patchcore)."""
    out = {}
    if not path.is_file():
        return out
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("criterion") != "argmax_f1" or row.get("score_norm") != "none" \
                    or row.get("image_gate_tpr"):
                continue
            if row["level"] == "patch":
                lv = "patch"
            elif row["level"] == "pixel" and row.get("upsample") == "patchcore":
                lv = "pixel"
            else:
                continue
            cfg = "nodata" if row.get("exclude_nodata", "") else "base"
            out[(row["backbone"], lv, cfg)] = row
    return out


# ---------------------------------------------------------------------------
# Livelli
# ---------------------------------------------------------------------------
def patch_threshold(val_recs: list[dict], cfg: str) -> float:
    s = np.concatenate([r["grid"][valid_of(r, cfg)] for r in val_recs]).astype(np.float64)
    y = np.concatenate([(r["counts"] >= 1)[valid_of(r, cfg)] for r in val_recs]).astype(np.uint8)
    return pick_threshold_argmax_f1(s, y)[0]


def pixel_scores(r: dict) -> np.ndarray:
    return upsample_scores(r["grid"], MSHAPE, "patchcore", SIGMA).astype(np.float32)


def valid_pix(r: dict, cfg: str) -> np.ndarray:
    if cfg == "nodata":
        return upsample_nearest(r["valid"].astype(np.uint8), MSHAPE).astype(bool)
    return np.ones(MSHAPE, bool)


def pixel_threshold_val(val_recs: list[dict], data: Data, cfg: str) -> float:
    s, y = [], []
    for r in val_recs:
        vp = valid_pix(r, cfg)
        s.append(pixel_scores(r)[vp]); y.append(data.mask(r["key"])[vp])
    return pick_threshold_argmax_f1(np.concatenate(s).astype(np.float64),
                                    np.concatenate(y).astype(np.uint8))[0]


def patch_outcomes(r: dict, thr: float, cfg: str) -> np.ndarray:
    v = valid_of(r, cfg)
    gt = r["counts"] >= 1
    pred = (r["grid"] >= thr) & v
    out = np.full(gt.shape, "TN", dtype=object)
    out[pred & gt] = "TP"
    out[pred & ~gt] = "FP"
    out[~pred & gt & v] = "FN"
    out[~v] = "ESCLUSA"
    return out


def fp_reason(r: dict, i: int, j: int, near: np.ndarray, has_fire: bool) -> str:
    if r["ndfrac"][i, j] > 0:
        return "bordo_senza_dati"
    if has_fire:
        return "vicino_al_fuoco" if near[i, j] else "immagine_con_fuoco_lontano"
    return "immagine_senza_fuoco"


def pixel_eval(r: dict, mask: np.ndarray, thr: float, cfg: str) -> dict:
    vp = valid_pix(r, cfg)
    gt = mask.astype(bool) & vp
    pred = (pixel_scores(r) >= thr) & vp
    tp = int(np.sum(pred & gt)); fp = int(np.sum(pred & ~gt)); fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt & vp))
    lab, n_ev = cc_label(gt, structure=STRUCT8)
    hit = int(np.sum(np.unique(lab[pred & gt]) > 0)) if n_ev else 0
    on = upsample_nearest((r["counts"] > 0).astype(np.uint8), MSHAPE).astype(bool) & vp
    o_tp = int(np.sum(on & gt)); o_on = int(on.sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "eventi": int(n_ev), "eventi_rilevati": hit,
            "f1": prf(tp, fp, fn)[2] if gt.any() else float("nan"),
            "oracolo_f1": (2 * o_tp / (o_tp + o_on)) if o_tp else (float("nan") if not gt.any() else 0.0),
            "oracolo_tp": o_tp, "oracolo_on": o_on, "pred": pred, "gt": gt}


# ---------------------------------------------------------------------------
# Oracolo (dipende solo da maschere, griglia e pixel senza dati)
# ---------------------------------------------------------------------------
def oracle_stats(keys: list[str], data: Data, g: int, cfg: str):
    area = patch_fire_counts(np.ones(MSHAPE, np.uint8), g, g)
    t, n, rows, per_img = [], [], [], {}
    for key in keys:
        m = data.mask(key)
        counts = patch_fire_counts(m, g, g)
        ndc = patch_fire_counts(data.nodata(key).astype(np.uint8), g, g)
        valid = (ndc == 0) if cfg == "nodata" else np.ones((g, g), bool)
        pos = (counts > 0) & valid
        ti = int(counts[pos].sum()); ni = int(area[pos].sum())
        if m.any():
            per_img[key] = {"pixel_fuoco_validi": ti, "patch_positive": int(pos.sum()),
                            "oracolo_f1": (2 * ti / (ti + ni)) if ti else 0.0}
        for i, j in zip(*np.nonzero(pos)):
            t.append(int(counts[i, j])); n.append(int(area[i, j]))
            rows.append({"sample_key": key, "riga": int(i), "colonna": int(j),
                         "pixel_fuoco": int(counts[i, j]), "pixel_patch": int(area[i, j]),
                         "frazione_fuoco": counts[i, j] / area[i, j],
                         "frazione_senza_dati": ndc[i, j] / area[i, j]})
    t = np.array(t, dtype=np.int64); n = np.array(n, dtype=np.int64)
    P = int(t.sum()); on = int(n.sum())
    res = {"griglia": f"{g}x{g}", "configurazione": cfg, "pixel_per_patch": int(area[0, 0]),
           "patch_positive": int(t.size), "pixel_fuoco": P, "pixel_nelle_patch_positive": on,
           "pixel_non_fuoco_nelle_patch_positive": on - P,
           "frazione_fuoco_nelle_patch_positive": P / on if on else float("nan"),
           "oracolo_tp": P, "oracolo_fp": on - P, "oracolo_fn": 0,
           "oracolo_precision": P / on if on else float("nan"), "oracolo_recall": 1.0 if P else float("nan"),
           "oracolo_f1": 2 * P / (P + on) if P else float("nan"),
           "oracolo_iou": P / on if on else float("nan")}
    if t.size:
        fr = t / n
        res.update({"frazione_per_patch_min": float(fr.min()),
                    "frazione_per_patch_mediana": float(np.median(fr)),
                    "frazione_per_patch_max": float(fr.max()),
                    "pixel_fuoco_per_patch_mediana": float(np.median(t)),
                    "patch_con_meno_dell_1pct_di_fuoco": int(np.sum(fr < 0.01))})
        order = np.argsort(-fr, kind="stable")
        ct = np.cumsum(t[order]); cn = np.cumsum(n[order])
        f1k = 2 * ct / (cn + P)
        k = int(np.argmax(f1k))
        res.update({"oracolo_ottimo_f1": float(f1k[k]), "oracolo_ottimo_patch_accese": k + 1,
                    "oracolo_ottimo_recall": float(ct[k] / P), "oracolo_ottimo_precision": float(ct[k] / cn[k]),
                    "oracolo_ottimo_frazione_minima": float(fr[order][k])})
    return res, rows, per_img


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def rgb_of(data: Data, key: str) -> np.ndarray:
    img = data.image(key)
    return false_color(img) if img is not None else np.zeros((*MSHAPE, 3), np.float32)


def draw_cells(ax, outcome: np.ndarray, r: dict | None = None, names: bool = False, lw=1.3,
               fill=False, fs=5.0):
    g = outcome.shape[0]
    for (i, j), o in np.ndenumerate(outcome):
        y0, y1, x0, x1 = cell_box(i, j, g)
        if o in COL:
            border = r is not None and r["ndfrac"][i, j] > 0
            if fill:
                ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fc=COL[o], alpha=0.30, ec="none"))
                if border and o == "FP":
                    ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="white",
                                           lw=0, hatch="////", alpha=0.9))
            ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec=COL[o], lw=lw))
            if names:
                ax.text(x0 + 1.5, y0 + 1.5, f"r{i}c{j}", color="white", fontsize=fs, va="top",
                        ha="left", bbox=dict(fc=COL[o], ec="none", pad=0.5, alpha=0.85))
        elif o == "ESCLUSA":
            ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="0.7",
                                   lw=0, hatch="xx"))


def circle_fires(ax, mask, color="cyan", lw=1.0):
    """Cerchio attorno a ogni fuoco (componente connessa): i fuochi piccoli si vedono."""
    lab, n = cc_label(mask.astype(bool), structure=STRUCT8)
    if not n:
        return
    sizes = np.bincount(lab.ravel())[1:]
    for (cy, cx), sz in zip(center_of_mass(mask, lab, range(1, n + 1)), sizes):
        ax.add_patch(Circle((cx, cy), max(9.0, np.sqrt(sz) + 7), fill=False, ec=color, lw=lw))
    ax.set_xlim(-0.5, mask.shape[1] - 0.5); ax.set_ylim(mask.shape[0] - 0.5, -0.5)


def draw_thumb(ax, rgb, mask, outcome, r, title):
    ax.imshow(rgb, interpolation="nearest")
    if mask is not None and mask.any():
        circle_fires(ax, mask, lw=0.7)
    draw_cells(ax, outcome, r, lw=1.0)
    ax.set_title(title, fontsize=6.5)
    ax.set_xticks([]); ax.set_yticks([])


def mosaic(path: Path, items: list, data: Data, title: str, ncols: int = 6):
    """items: lista di (key, outcome, r, titolo)."""
    if not items:
        return False
    nrows = int(np.ceil(len(items) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 2.1, nrows * 2.6 + 0.8), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (key, outc, r, tt) in zip(axs.ravel(), items):
        ax.axis("on")
        draw_thumb(ax, rgb_of(data, key), data.mask(key), outc, r, tt)
    handles = [Patch(fc="none", ec=COL["TP"], label="patch TP (fuoco trovato)"),
               Patch(fc="none", ec=COL["FP"], label="patch FP (falso allarme)"),
               Patch(fc="none", ec=COL["FN"], label="patch FN (fuoco mancato)"),
               Patch(fc="none", ec="cyan", label="cerchio = fuoco vero")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def image_panel(path: Path, data: Data, r: dict, iid: str, outc: np.ndarray, pix: dict,
                info: dict, vmin: float, vmax: float, thr_patch: float, thr_pix: float):
    key = r["key"]
    rgb = rgb_of(data, key)
    mask = data.mask(key)
    g = r["grid"].shape[0]
    fig, axs = plt.subplots(1, 5, figsize=(21, 4.9))
    # (a) immagine
    axs[0].imshow(rgb)
    if mask.any():
        axs[0].contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
        circle_fires(axs[0], mask)
    axs[0].set_title("(a) immagine (falso colore B12-B11-B8A)\ncerchio azzurro = fuoco vero", fontsize=8)
    # (b) maschera vera + patch positive
    bg = np.zeros((*MSHAPE, 3)); bg[data.nodata(key)] = 0.35; bg[mask.astype(bool)] = (1, 0.2, 0.2)
    axs[1].imshow(bg, interpolation="nearest")
    if mask.any():
        circle_fires(axs[1], mask, color="#ff8080", lw=0.8)
    for k in range(1, g):
        axs[1].axhline(k * MSHAPE[0] / g - .5, color="0.6", lw=0.4)
        axs[1].axvline(k * MSHAPE[1] / g - .5, color="0.6", lw=0.4)
    for (i, j), c in np.ndenumerate(r["counts"]):
        if c > 0:
            y0, y1, x0, x1 = cell_box(i, j, g)
            axs[1].add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.2))
            axs[1].text(x0 + 1.5, y1 - 2, f"{c}px\n{100 * c / r['area'][i, j]:.1f}%", color="white",
                        fontsize=5.5, va="bottom")
    axs[1].set_title("(b) maschera vera: pixel di fuoco in rosso\npatch positive in bianco (px di fuoco, % della patch)",
                     fontsize=8)
    # (c) score delle patch
    im = axs[2].imshow(upsample_nearest(r["grid"], MSHAPE), cmap="inferno", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
    if g <= 8:
        for (i, j), s in np.ndenumerate(r["grid"]):
            y0, y1, x0, x1 = cell_box(i, j, g)
            axs[2].text((x0 + x1) / 2, (y0 + y1) / 2, f"{s:.3g}", fontsize=5 if g == 8 else 7,
                        ha="center", va="center", color="white" if s < (vmin + vmax) / 2 else "black")
    cb = fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.02)
    cb.ax.axhline(thr_patch, color="cyan", lw=2)
    cb.ax.tick_params(labelsize=6)
    axs[2].set_title(f"(c) score PatchCore delle patch (scala globale)\nlinea azzurra = soglia patch {thr_patch:.3g}",
                     fontsize=8)
    # (d) esito delle patch
    axs[3].imshow(rgb)
    draw_cells(axs[3], outc, r, names=True, fill=True, fs=5.5 if g == 8 else 7)
    axs[3].set_title("(d) esito patch: verde TP, rosso FP (tratteggio = bordo senza dati),\ngiallo FN; nome = riga, colonna",
                     fontsize=8)
    # (e) esito dei pixel
    gray = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.6
    pred, gt = pix["pred"], pix["gt"]
    gray[pred & ~gt] = (0.84, 0.15, 0.16)
    gray[~pred & gt] = (1.0, 0.75, 0.0)
    gray[pred & gt] = (0.17, 0.63, 0.17)
    axs[4].imshow(gray, interpolation="nearest")
    if mask.any():
        circle_fires(axs[4], mask, lw=0.8)
    axs[4].set_title(f"(e) esito pixel (upsampling PatchCore, soglia {thr_pix:.3g})\nverde TP, rosso FP, giallo FN",
                     fontsize=8)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(info["titolo"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_image_distribution(path: Path, s_norm, s_anom, thr, counts: dict, bb: str, id_norm=None, id_anom=None):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    rng = np.random.default_rng(0)
    ax.scatter(s_norm, 0 + rng.uniform(-0.25, 0.25, len(s_norm)), s=7, c="0.55", alpha=0.6,
               label=f"normali ({len(s_norm)})")
    ax.scatter(s_anom, 1 + rng.uniform(-0.25, 0.25, len(s_anom)), s=14, c="#e6550d", alpha=0.9,
               label=f"anomale ({len(s_anom)})")
    if id_anom is not None:
        for x, iid in zip(s_anom, id_anom):
            if x < thr:
                ax.annotate(iid, (x, 1), xytext=(0, 9), textcoords="offset points", fontsize=6,
                            ha="center", rotation=90, color="#a63603")
    if id_norm is not None and len(s_norm):
        for x, iid in sorted(zip(s_norm, id_norm), reverse=True)[:8]:
            if x >= thr:
                ax.annotate(iid, (x, 0), xytext=(0, -10), textcoords="offset points", fontsize=6,
                            ha="center", va="top", rotation=90, color="0.3")
    ax.axvline(thr, color="k", ls="--", lw=1.2)
    ax.text(thr, 1.45, f" soglia (dal VAL) = {thr:.4g}", fontsize=8, va="bottom")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["normali", "anomale"])
    ax.set_ylim(-0.9, 1.9)
    ax.set_xlabel("score immagine PatchCore (media delle patch)")
    ax.set_title(f"{bb} - livello IMMAGINE (TEST): TP={counts['tp']} FN={counts['fn']} "
                 f"FP={counts['fp']} TN={counts['tn']}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_patch_distribution(path: Path, recs, thr_base, thr_nd, bb: str):
    neg_n = np.concatenate([r["grid"][r["counts"] == 0] for r in recs if not r["has_fire"]])
    neg_f = np.concatenate([r["grid"][r["counts"] == 0] for r in recs if r["has_fire"]] or [np.array([])])
    pos = np.concatenate([r["grid"][r["counts"] > 0] for r in recs] or [np.array([])])
    allv = np.concatenate([neg_n, neg_f, pos])
    bins = np.linspace(np.percentile(allv, 0.1), allv.max(), 60)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(neg_n, bins=bins, density=True, alpha=0.5, color="0.5", label=f"negative, immagini normali ({neg_n.size})")
    if neg_f.size:
        ax.hist(neg_f, bins=bins, density=True, alpha=0.5, color="#6baed6",
                label=f"negative, immagini con fuoco ({neg_f.size})")
    if pos.size:
        ax.hist(pos, bins=bins, density=True, histtype="step", lw=2, color="#e6550d", label=f"positive ({pos.size})")
    ax.axvline(thr_base, color="k", ls="--", lw=1.2, label=f"soglia base {thr_base:.4g}")
    if abs(thr_nd - thr_base) > 1e-12:
        ax.axvline(thr_nd, color="purple", ls=":", lw=1.5, label=f"soglia senza bordo {thr_nd:.4g}")
    ax.set_yscale("log")
    ax.set_xlabel("score PatchCore della patch"); ax.set_ylabel("densita' (scala log)")
    ax.set_title(f"{bb} - livello PATCH (TEST): distribuzione degli score", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_fp_reasons(path: Path, reasons: dict, bb: str):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(FP_REASONS)); w = 0.38
    for k, (cfg, col) in enumerate((("base", "#d62728"), ("nodata", "#9467bd"))):
        vals = [reasons[cfg].get(rn, 0) for rn in FP_REASONS]
        b = ax.bar(x + (k - 0.5) * w, vals, w, color=col,
                   label="base" if cfg == "base" else "senza bordo (nodata escluse)")
        ax.bar_label(b, fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([FP_REASON_LABEL[r] for r in FP_REASONS], fontsize=8)
    ax.set_ylabel("patch FP (TEST)")
    ax.set_title(f"{bb} - dove cadono i falsi allarmi a livello patch", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_oracle_fractions(path: Path, rows_by_grid: dict, res_by_grid: dict):
    fig, axs = plt.subplots(1, len(rows_by_grid), figsize=(5.2 * len(rows_by_grid), 3.6), squeeze=False)
    for ax, (g, rows) in zip(axs.ravel(), rows_by_grid.items()):
        fr = np.array([100 * x["frazione_fuoco"] for x in rows])
        res = res_by_grid[g]
        bins = np.logspace(np.log10(max(fr.min(), 1e-3) * 0.8), np.log10(100), 30)
        ax.hist(fr, bins=bins, color="#e6550d", alpha=0.8)
        ax.set_xscale("log")
        ax.axvline(np.median(fr), color="k", ls="--", lw=1, label=f"mediana per patch {np.median(fr):.2f}%")
        ax.axvline(100 * res["frazione_fuoco_nelle_patch_positive"], color="b", ls=":", lw=1.5,
                   label=f"totale {100 * res['frazione_fuoco_nelle_patch_positive']:.2f}% -> oracolo F1 {res['oracolo_f1']:.4f}")
        ax.set_xlabel("% di pixel di fuoco dentro la patch positiva")
        ax.set_ylabel("numero di patch positive")
        ax.set_title(f"griglia {g} ({res['pixel_per_patch']} px per patch, {res['patch_positive']} patch positive)",
                     fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Oracolo: quanta parte di una patch positiva e' davvero fuoco (TEST)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_oracle_example(path: Path, data: Data, key: str, iid: str, grids=(4, 8)):
    mask = data.mask(key)
    rgb = rgb_of(data, key)
    fig, axs = plt.subplots(1, 1 + len(grids), figsize=(5 * (1 + len(grids)), 5))
    axs[0].imshow(rgb); axs[0].contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
    axs[0].set_title(f"{iid}: immagine, fuoco = {int(mask.sum())} px (cerchio azzurro)", fontsize=9)
    for ax, g in zip(axs[1:], grids):
        counts = patch_fire_counts(mask, g, g)
        area = MSHAPE[0] * MSHAPE[1] // (g * g)
        bg = np.zeros((*MSHAPE, 3)); bg[mask.astype(bool)] = (1, 0.2, 0.2)
        ax.imshow(bg, interpolation="nearest")
        for k in range(1, g):
            ax.axhline(k * MSHAPE[0] / g - .5, color="0.5", lw=0.5)
            ax.axvline(k * MSHAPE[1] / g - .5, color="0.5", lw=0.5)
        T = int(counts.sum()); on = int((counts > 0).sum()) * area
        for (i, j), c in np.ndenumerate(counts):
            if c > 0:
                y0, y1, x0, x1 = cell_box(i, j, g)
                ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fc="white", alpha=0.18, ec="white", lw=1.5))
                ax.text(x0 + 2, y0 + 2, f"{c}/{area}\n= {100 * c / area:.2f}%", color="white", fontsize=7, va="top")
        f1 = 2 * T / (T + on) if T else 0
        ax.set_title(f"griglia {g}x{g}: l'oracolo accende {int((counts > 0).sum())} patch = {on} px\n"
                     f"TP={T}, FP={on - T}, FN=0 -> F1 = 2*{T}/({T}+{on}) = {f1:.4f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    axs[0].set_xticks([]); axs[0].set_yticks([])
    circle_fires(axs[0], mask)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=110); plt.close(fig)


def fig_matrix(path: Path, anom_rows: list[dict], backbones: list[str]):
    cat_idx = {"localizzata": 0, "solo_falsi_allarmi": 1, "nessuna_patch": 2}
    M = np.array([[cat_idx[r[f"{bb}_patch"]] for bb in backbones] for r in anom_rows])
    cmap = ListedColormap(["#2ca02c", "#d62728", "#f0f0f0"])
    fig, ax = plt.subplots(figsize=(1.1 * len(backbones) + 5.5, 0.19 * len(anom_rows) + 2.0))
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto")
    for i, r in enumerate(anom_rows):
        for j, bb in enumerate(backbones):
            if r[f"{bb}_img"] == "FN":
                ax.text(j, i, "x", ha="center", va="center", fontsize=7, color="k", fontweight="bold")
    ax.set_yticks(range(len(anom_rows)))
    ax.set_yticklabels([f"{r['id']} ({r['pixel_fuoco']} px)" for r in anom_rows], fontsize=6)
    ax.set_xticks(range(len(backbones)))
    ax.set_xticklabels([b.replace("_", "\n") for b in backbones], fontsize=7)
    ax.set_xticks(np.arange(-.5, len(backbones)), minor=True)
    ax.set_yticks(np.arange(-.5, len(anom_rows)), minor=True)
    ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="minor", length=0)
    handles = [Patch(fc="#2ca02c", label="patch: fuoco trovato (>=1 TP)"),
               Patch(fc="#d62728", label="patch: solo falsi allarmi"),
               Patch(fc="#f0f0f0", ec="0.7", label="patch: nessuna patch accesa"),
               Patch(fc="white", ec="white", label="x = immagine classificata NORMALE")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1, fontsize=7, frameon=False)
    ax.set_title("Immagini anomale del TEST: esito per backbone (configurazione base)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------------------
# Analisi di una combinazione
# ---------------------------------------------------------------------------
def analyse(bb, td, vd, args, data, ids, metric_rows, checks, out_root, dettaglio, bright_ref):
    rroot = Path(args.results_root)
    tdir, vdir = rroot / td / "random", rroot / vd / "random"
    t_patch, v_patch = tdir / f"{args.ratio}_patches.csv", vdir / f"{args.ratio}_patches.csv"
    if not t_patch.is_file() or not v_patch.is_file():
        log(f"[SKIP] {bb}: manca {t_patch if not t_patch.is_file() else v_patch}")
        return None
    t0 = time.time()
    out = out_root / bb
    out.mkdir(parents=True, exist_ok=True)
    test = build_recs(t_patch, data, "test")
    val = build_recs(v_patch, data, "val")
    g = test[0]["grid"].shape[0]
    log(f"[INFO] {bb}: TEST {len(test)} img, VAL {len(val)} img, griglia {g}x{g}")

    # ---------------- IMMAGINE ----------------
    t_sc, t_lab, t_src = read_image_scores(tdir / f"{args.ratio}.csv", test, data.manifest)
    v_sc, v_lab, v_src = read_image_scores(vdir / f"{args.ratio}.csv", val, data.manifest)
    tk = [r["key"] for r in test]; vk = [r["key"] for r in val]
    ts = np.array([t_sc[k] for k in tk]); ty = np.array([t_lab[k] for k in tk])
    vs = np.array([v_sc[k] for k in vk]); vy = np.array([v_lab[k] for k in vk])
    mism = sum(int(t_lab[r["key"]]) != int(r["has_fire"]) for r in test)
    if mism:
        log(f"[WARN] {bb}: {mism} immagini con etichetta (0.1.csv) diversa dalla maschera.")
    thr_img = pick_threshold_argmax_f1(vs, vy)[0]
    pred_img = ts >= thr_img
    itp = int(np.sum(pred_img & (ty == 1))); ifn = int(np.sum(~pred_img & (ty == 1)))
    ifp = int(np.sum(pred_img & (ty == 0))); itn = int(np.sum(~pred_img & (ty == 0)))
    ip, ir, if1 = prf(itp, ifp, ifn)
    # stile image_level_metrics.py (soglia scelta sul TEST stesso, decisione score > soglia)
    prec_, rec_, thr_ = precision_recall_curve(ty, ts)
    f1_ = 2 * prec_ * rec_ / (prec_ + rec_ + 1e-8)
    thr_test = float(thr_[int(np.argmax(f1_))])
    pt = ts > thr_test
    f1_test_thr = prf(int(np.sum(pt & (ty == 1))), int(np.sum(pt & (ty == 0))), int(np.sum(~pt & (ty == 1))))[2]
    img_max = np.array([r["grid"].max() for r in test])
    img = {"auroc": safe_auc(ty, ts), "auroc_score_max": safe_auc(ty, img_max),
           "sorgente_score": t_src, "soglia_val": thr_img, "tp": itp, "fn": ifn, "fp": ifp, "tn": itn,
           "precision": ip, "recall": ir, "f1": if1, "accuracy": (itp + itn) / len(ts),
           "soglia_scelta_sul_test": thr_test, "f1_soglia_scelta_sul_test": f1_test_thr,
           "n_anomale": int((ty == 1).sum()), "n_normali": int((ty == 0).sum()),
           "auroc_val": safe_auc(vy, vs)}
    esito_img = {}
    for k, s, y in zip(tk, ts, ty):
        p = s >= thr_img
        esito_img[k] = ("TP" if p else "FN") if y == 1 else ("FP" if p else "TN")
    log(f"[INFO] {bb} IMMAGINE: AUROC={img['auroc']:.4f} (score da {t_src}) | soglia VAL={thr_img:.6g} | "
        f"TP={itp} FN={ifn} FP={ifp} TN={itn} | F1={if1:.4f}")

    # ---------------- PATCH + PIXEL ----------------
    vmin = float(np.percentile(np.concatenate([r["grid"].ravel() for r in test]), 1))
    vmax = float(np.percentile(np.concatenate([r["grid"].ravel() for r in test]), 99.5))
    thr_p, thr_x, lev = {}, {}, {}
    for cfg in CFGS:
        thr_p[cfg] = patch_threshold(val, cfg)
        mr = metric_rows.get((bb, "patch", cfg))
        if mr is not None:
            same = abs(float(mr["threshold"]) - thr_p[cfg]) <= 1e-6 * max(1.0, abs(thr_p[cfg]))
            checks.append(f"{bb} patch {cfg}: soglia ricalcolata {thr_p[cfg]:.6f} vs CSV {float(mr['threshold']):.6f} "
                          f"-> {'OK' if same else 'DIVERSA'}")
        mx = metric_rows.get((bb, "pixel", cfg))
        if mx is not None and mx.get("threshold"):
            thr_x[cfg] = float(mx["threshold"]); src = "pixel_metrics CSV"
        else:
            log(f"[INFO] {bb}: soglia pixel {cfg} non trovata nel CSV, la ricalcolo sul VAL (qualche minuto)...")
            thr_x[cfg] = pixel_threshold_val(val, data, cfg); src = "ricalcolata sul VAL"
        lev[cfg] = {"soglia_patch": thr_p[cfg], "soglia_pixel": thr_x[cfg], "soglia_pixel_da": src}

    img_rows, patch_rows, panels = [], [], []
    tot = {cfg: {k: 0 for k in ("ptp", "pfp", "pfn", "ptn", "xtp", "xfp", "xfn", "xtn", "ev", "evh",
                                "otp", "oon")} for cfg in CFGS}
    reasons = {cfg: {} for cfg in CFGS}
    cats = {cfg: {c: 0 for c in PATCH_CATS} for cfg in CFGS}
    cross = {cfg: {} for cfg in CFGS}
    norm_fa = {cfg: 0 for cfg in CFGS}
    bright_fp = {cfg: [] for cfg in CFGS}
    fn_bins = {cfg: {} for cfg in CFGS}
    for r in test:
        key = r["key"]; iid = ids.get(key, key); mask = data.mask(key)
        near = binary_dilation(r["counts"] >= 1, structure=STRUCT8)
        bri = data.brightness(key, g) if args.luminosita else np.full(r["grid"].shape, np.nan)
        row = {"id": iid, "sample_key": key, "anomala": int(r["has_fire"]), "etichetta_0.1csv": int(t_lab[key]),
               "pixel_fuoco": int(mask.sum()), "n_fuochi": int(cc_label(mask.astype(bool), structure=STRUCT8)[1]),
               "patch_positive": int((r["counts"] > 0).sum()),
               "frac_patch_senza_dati": float((~r["valid"]).mean()),
               "score_img": t_sc[key], "score_img_max_patch": float(r["grid"].max()),
               "soglia_img": thr_img, "esito_img": esito_img[key]}
        if r["has_fire"]:
            mf = r["grid"][r["counts"] > 0].max()
            row["rank_prima_patch_fuoco"] = int(1 + np.sum(r["grid"] > mf))
        outc_all = {}
        for cfg in CFGS:
            outc = patch_outcomes(r, thr_p[cfg], cfg); outc_all[cfg] = outc
            has_fire_cfg = bool(((r["counts"] > 0) & valid_of(r, cfg)).any())
            ntp, nfp, nfn = int((outc == "TP").sum()), int((outc == "FP").sum()), int((outc == "FN").sum())
            ntn = int((outc == "TN").sum())
            t_ = tot[cfg]; t_["ptp"] += ntp; t_["pfp"] += nfp; t_["pfn"] += nfn; t_["ptn"] += ntn
            sfx = "" if cfg == "base" else "_nodata"
            names = {o: ";".join(f"{iid}_r{i}c{j}" for (i, j), x in np.ndenumerate(outc) if x == o)
                     for o in ("TP", "FP", "FN")}
            row.update({f"patch_tp{sfx}": ntp, f"patch_fp{sfx}": nfp, f"patch_fn{sfx}": nfn,
                        f"patch_tp_nomi{sfx}": names["TP"], f"patch_fp_nomi{sfx}": names["FP"],
                        f"patch_fn_nomi{sfx}": names["FN"]})
            nfp_border = 0
            for (i, j), o in np.ndenumerate(outc):
                if o == "FP":
                    rn = fp_reason(r, i, j, near, has_fire_cfg)
                    reasons[cfg][rn] = reasons[cfg].get(rn, 0) + 1
                    nfp_border += rn == "bordo_senza_dati"
                    if np.isfinite(bri[i, j]):
                        bright_fp[cfg].append(bri[i, j])
                elif o == "FN":
                    sb = size_bin(int(r["counts"][i, j]))
                    fn_bins[cfg][sb] = fn_bins[cfg].get(sb, 0) + 1
            row[f"patch_fp_bordo{sfx}"] = nfp_border
            if has_fire_cfg:
                cat = "localizzata" if ntp else ("solo_falsi_allarmi" if nfp else "nessuna_patch")
                cats[cfg][cat] += 1
                ck = f"{esito_img[key]}|{cat}"
                cross[cfg][ck] = cross[cfg].get(ck, 0) + 1
            else:
                cat = "con_falsi_allarmi" if nfp else "pulita"
                norm_fa[cfg] += bool(nfp)
                ck = f"{esito_img[key]}|{cat}"
                cross[cfg][ck] = cross[cfg].get(ck, 0) + 1
            row[f"categoria_patch{sfx}"] = cat
            pe = pixel_eval(r, mask, thr_x[cfg], cfg)
            t_["xtp"] += pe["tp"]; t_["xfp"] += pe["fp"]; t_["xfn"] += pe["fn"]; t_["xtn"] += pe["tn"]
            t_["ev"] += pe["eventi"]; t_["evh"] += pe["eventi_rilevati"]
            t_["otp"] += pe["oracolo_tp"]; t_["oon"] += pe["oracolo_on"]
            row.update({f"pixel_tp{sfx}": pe["tp"], f"pixel_fp{sfx}": pe["fp"], f"pixel_fn{sfx}": pe["fn"],
                        f"pixel_f1{sfx}": pe["f1"], f"oracolo_f1{sfx}": pe["oracolo_f1"],
                        f"fuochi_rilevati{sfx}": f"{pe['eventi_rilevati']}/{pe['eventi']}" if pe["eventi"] else ""})
            if cfg == "base":
                pix_base = pe
        img_rows.append(row)
        # tabella delle patch
        valid_scores = {cfg: np.sort(r["grid"][valid_of(r, cfg)])[::-1] for cfg in CFGS}
        for (i, j), s in np.ndenumerate(r["grid"]):
            c = int(r["counts"][i, j])
            pr = {"nome": f"{iid}_r{i}c{j}", "id": iid, "sample_key": key, "riga": i, "colonna": j,
                  "immagine_anomala": int(r["has_fire"]), "esito_img": esito_img[key],
                  "pixel_fuoco": c, "frazione_fuoco": c / r["area"][i, j],
                  "frazione_senza_dati": float(r["ndfrac"][i, j]), "score": float(s),
                  "score_su_soglia": float(s / thr_p["base"]) if thr_p["base"] else float("nan"),
                  "rank_in_immagine": int(1 + np.sum(valid_scores["base"] > s)),
                  "luminosita": float(bri[i, j])}
            for cfg in CFGS:
                sfx = "" if cfg == "base" else "_nodata"
                o = outc_all[cfg][i, j]
                has_fire_cfg = bool(((r["counts"] > 0) & valid_of(r, cfg)).any())
                pr[f"esito{sfx}"] = o
                pr[f"motivo_fp{sfx}"] = fp_reason(r, i, j, near, has_fire_cfg) if o == "FP" else ""
            pr["dimensione_fuoco"] = size_bin(c) if c else ""
            patch_rows.append(pr)
        if bb in dettaglio:
            panels.append((r, iid, outc_all["base"], pix_base, row))

    # luminosita': percentile rispetto alle patch negative (con dati) del TEST
    ref = bright_ref.get(g)
    if ref is not None and ref.size:
        for pr in patch_rows:
            pr["luminosita_percentile"] = (float(100 * np.searchsorted(ref, pr["luminosita"], side="right") / ref.size)
                                           if np.isfinite(pr["luminosita"]) else float("nan"))

    for cfg in CFGS:
        t_ = tot[cfg]
        pp, prr, pf = prf(t_["ptp"], t_["pfp"], t_["pfn"])
        xp, xr, xf = prf(t_["xtp"], t_["xfp"], t_["xfn"])
        bf = np.array(bright_fp[cfg])
        lev[cfg].update({
            "patch_tp": t_["ptp"], "patch_fp": t_["pfp"], "patch_fn": t_["pfn"], "patch_tn": t_["ptn"],
            "patch_precision": pp, "patch_recall": prr, "patch_f1": pf,
            "anomale_localizzate": cats[cfg]["localizzata"], "anomale_solo_falsi_allarmi": cats[cfg]["solo_falsi_allarmi"],
            "anomale_nessuna_patch": cats[cfg]["nessuna_patch"], "normali_con_falsi_allarmi": norm_fa[cfg],
            "fp_motivi": reasons[cfg], "fn_per_dimensione_fuoco": fn_bins[cfg], "incrocio_immagine_patch": cross[cfg],
            "fp_frazione_molto_luminose_p90": (float(np.mean(np.searchsorted(ref, bf, side="right") / ref.size >= 0.9))
                                               if (ref is not None and ref.size and bf.size) else float("nan")),
            "pixel_tp": t_["xtp"], "pixel_fp": t_["xfp"], "pixel_fn": t_["xfn"],
            "pixel_precision": xp, "pixel_recall": xr, "pixel_f1": xf,
            "pixel_oracolo_f1": 2 * t_["otp"] / (t_["otp"] + t_["oon"]) if t_["otp"] else float("nan"),
            "fuochi_totali": t_["ev"], "fuochi_rilevati": t_["evh"]})
        mr = metric_rows.get((bb, "patch", cfg))
        if mr is not None:
            ok = all(int(float(mr[f"test_{k}"])) == t_[f"p{k}"] for k in ("tp", "fp", "fn", "tn"))
            checks.append(f"{bb} patch {cfg}: TEST TP/FP/FN/TN = {t_['ptp']}/{t_['pfp']}/{t_['pfn']}/{t_['ptn']} vs CSV "
                          f"{mr['test_tp']}/{mr['test_fp']}/{mr['test_fn']}/{mr['test_tn']} -> {'OK' if ok else 'DIVERSO'}")
        mx = metric_rows.get((bb, "pixel", cfg))
        if mx is not None:
            ok = all(int(float(mx[f"test_{k}"])) == t_[f"x{k}"] for k in ("tp", "fp", "fn"))
            checks.append(f"{bb} pixel {cfg}: TEST TP/FP/FN = {t_['xtp']}/{t_['xfp']}/{t_['xfn']} vs CSV "
                          f"{mx['test_tp']}/{mx['test_fp']}/{mx['test_fn']} -> {'OK' if ok else 'DIVERSO'}")
        log(f"[INFO] {bb} PATCH {cfg}: soglia={thr_p[cfg]:.6g} TP={t_['ptp']} FP={t_['pfp']} FN={t_['pfn']} "
            f"F1={pf:.4f} | PIXEL: soglia={thr_x[cfg]:.6g} TP={t_['xtp']} FP={t_['xfp']} FN={t_['xfn']} F1={xf:.4f}")

    write_csv(out / "immagini.csv", img_rows)
    write_csv(out / "patch.csv", patch_rows)
    write_csv(out / "patch_esiti_non_tn.csv",
              [p for p in patch_rows if p["esito"] in COL or p["esito_nodata"] in COL])
    summary = {"backbone": bb, "griglia": f"{g}x{g}", "immagine": img, "patch_pixel": lev,
               "heatmap_scala_globale": {"vmin": vmin, "vmax": vmax}}
    (out / "riepilogo.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # ---------------- figure ----------------
    tk_arr = np.array([ids.get(k, k) for k in tk])
    fig_image_distribution(out / "fig_immagine_distribuzione.png", ts[ty == 0], ts[ty == 1], thr_img, img, bb,
                           tk_arr[ty == 0], tk_arr[ty == 1])
    fig_patch_distribution(out / "fig_patch_distribuzione.png", test, thr_p["base"], thr_p["nodata"], bb)
    fig_fp_reasons(out / "fig_fp_motivi.png", reasons, bb)
    if bb in dettaglio:
        by_key = {p[0]["key"]: p for p in panels}
        anom = sorted([p for p in panels if p[0]["has_fire"]], key=lambda p: p[1])
        def item(p):
            r, iid, outc, pe, row = p
            return (r["key"], outc, r, f"{iid} {row['pixel_fuoco']}px s={row['score_img']:.3g}\n"
                                        f"patch TP{row['patch_tp']} FN{row['patch_fn']} FP{row['patch_fp']}")
        mosaic(out / "mosaico_anomale_classificate_normali.png", [item(p) for p in anom if p[4]["esito_img"] == "FN"],
               data, f"{bb}: immagini ANOMALE classificate NORMALI a livello immagine (FN), soglia {thr_img:.4g}")
        mosaic(out / "mosaico_anomale_classificate_anomale.png", [item(p) for p in anom if p[4]["esito_img"] == "TP"],
               data, f"{bb}: immagini ANOMALE classificate ANOMALE a livello immagine (TP), soglia {thr_img:.4g}")
        norm_fp = sorted([p for p in panels if p[4]["esito_img"] == "FP"], key=lambda p: -p[4]["score_img"])
        mosaic(out / "mosaico_normali_classificate_anomale.png", [item(p) for p in norm_fp[:args.n_mosaico_fp]],
               data, f"{bb}: immagini NORMALI classificate ANOMALE (FP), le {min(len(norm_fp), args.n_mosaico_fp)} "
                     f"con score piu' alto su {len(norm_fp)}")
        mosaic(out / "panoramica_anomale.png", [item(p) for p in anom], data,
               f"{bb}: tutte le {len(anom)} immagini anomale del TEST, esito a livello patch (base)", ncols=8)
        # una figura per immagine: tutte le anomale + normali con piu' falsi allarmi
        norm_patch = sorted([p for p in panels if not p[0]["has_fire"] and p[4]["patch_fp"] > 0],
                            key=lambda p: (-p[4]["patch_fp"], -p[4]["score_img"]))
        sel_norm = []
        for p in norm_fp[:args.n_normali] + norm_patch[:args.n_normali]:
            if p[0]["key"] not in [q[0]["key"] for q in sel_norm]:
                sel_norm.append(p)
        pdir = out / "immagini"; pdir.mkdir(exist_ok=True)
        for p in anom + sel_norm:
            r, iid, outc, pe, row = p
            esito_txt = {"TP": "ANOMALA classificata ANOMALA (TP)", "FN": "ANOMALA classificata NORMALE (FN)",
                         "FP": "NORMALE classificata ANOMALA (FP)", "TN": "NORMALE classificata NORMALE (TN)"}
            px_txt = (f"PIXEL: TP {row['pixel_tp']}  FN {row['pixel_fn']}  FP {row['pixel_fp']}, F1 {row['pixel_f1']:.3f} "
                      f"(oracolo {row['oracolo_f1']:.3f})" if r["has_fire"] else f"PIXEL: FP {row['pixel_fp']}")
            info = {"titolo": f"{bb} | {iid}  -  {r['key']}\n"
                              f"IMMAGINE: score {row['score_img']:.4g} vs soglia {thr_img:.4g} -> {esito_txt[row['esito_img']]}"
                              f"   |   PATCH: TP {row['patch_tp']}  FN {row['patch_fn']}  FP {row['patch_fp']} "
                              f"(di cui bordo {row['patch_fp_bordo']})   |   {px_txt}"}
            image_panel(pdir / f"{iid}__{r['key']}.png", data, r, iid, outc, pe, info, vmin, vmax,
                        thr_p["base"], thr_x["base"])
        log(f"[INFO] {bb}: {len(anom) + len(sel_norm)} figure per immagine in {pdir}")
    log(f"[INFO] {bb}: fatto in {time.time() - t0:.0f} s")
    return {"bb": bb, "g": g, "img_rows": img_rows, "summary": summary}


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combo-file", default="segmentazione/combinazioni.txt")
    ap.add_argument("--results-root", default="/data/datasets/ndepalma/patchcore/results")
    ap.add_argument("--manifest-csv", default="/data/datasets/ActiveFire_baby/manifest.csv")
    ap.add_argument("--dataset-root", default="/data/datasets/ActiveFire_baby")
    ap.add_argument("--metrics-csv", default="segmentazione/Outputs/pixel_metrics_activefire_baby.csv")
    ap.add_argument("--out-dir", default="segmentazione/Outputs/report")
    ap.add_argument("--ratio", default="0.1")
    ap.add_argument("--dettaglio", nargs="*", default=["universat_finetuned", "copernicus_finetuned"],
                    help="Backbone per cui fare mosaici e una figura per immagine.")
    ap.add_argument("--n-mosaico-fp", type=int, default=24, help="Normali classificate anomale nel mosaico.")
    ap.add_argument("--n-normali", type=int, default=8,
                    help="Figure per immagine delle normali: le N con score piu' alto + le N con piu' patch FP.")
    ap.add_argument("--no-luminosita", dest="luminosita", action="store_false",
                    help="Non calcolare la luminosita' delle patch (evita di leggere tutte le immagini).")
    args = ap.parse_args()

    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(Path(args.manifest_csv))
    data = Data(manifest, Path(args.dataset_root))
    combos = []
    for line in Path(args.combo_file).read_text(encoding="utf-8").splitlines():
        p = line.replace("\r", "").split()
        if len(p) >= 3 and not p[0].startswith("#"):
            combos.append(tuple(p[:3]))
    log(f"[INFO] {len(combos)} combinazioni da {args.combo_file}")
    metric_rows = read_metric_rows(Path(args.metrics_csv))
    log(f"[INFO] {len(metric_rows)} righe di riferimento lette da {args.metrics_csv}" if metric_rows else
        f"[WARN] {args.metrics_csv} non trovato: le soglie pixel verranno ricalcolate (piu' lento).")

    # chiavi del TEST e del VAL (dalla prima combinazione disponibile)
    rroot = Path(args.results_root)
    test_keys = val_keys = None
    for bb, td, vd in combos:
        tp_, vp_ = rroot / td / "random" / f"{args.ratio}_patches.csv", rroot / vd / "random" / f"{args.ratio}_patches.csv"
        if tp_.is_file() and vp_.is_file():
            test_keys = sorted(k for k in load_patch_grids(tp_) if manifest.get(k, {}).get("split") == "test")
            val_keys = sorted(k for k in load_patch_grids(vp_) if manifest.get(k, {}).get("split") == "val")
            break
    if not test_keys:
        raise SystemExit("[ERRORE] nessuna combinazione con i file _patches.csv di TEST e VAL.")

    # ---------------- dataset ----------------
    log("[INFO] Dataset: leggo maschere e pixel senza dati...")
    ds = {}
    for split, keys in (("test", test_keys), ("val", val_keys)):
        fire_px = np.array([int(data.mask(k).sum()) for k in keys])
        n_ev = sum(int(cc_label(data.mask(k).astype(bool), structure=STRUCT8)[1]) for k in keys)
        d = {"immagini": len(keys), "anomale": int((fire_px > 0).sum()), "normali": int((fire_px == 0).sum()),
             "anomale_has_burnt": int(sum(manifest[k]["has_burnt"] for k in keys)),
             "pixel_totali": len(keys) * MSHAPE[0] * MSHAPE[1], "pixel_fuoco": int(fire_px.sum()),
             "frazione_pixel_fuoco": float(fire_px.sum() / (len(keys) * MSHAPE[0] * MSHAPE[1])),
             "fuochi_componenti_connesse": n_ev,
             "pixel_fuoco_per_immagine_anomala": {
                 "min": int(fire_px[fire_px > 0].min()) if (fire_px > 0).any() else 0,
                 "mediana": float(np.median(fire_px[fire_px > 0])) if (fire_px > 0).any() else 0,
                 "max": int(fire_px.max())},
             "immagini_con_pixel_senza_dati": int(sum(bool(data.nodata(k).any()) for k in keys))}
        for g in (4, 8):
            area = patch_fire_counts(np.ones(MSHAPE, np.uint8), g, g)
            cnt = np.stack([patch_fire_counts(data.mask(k), g, g) for k in keys])
            ndc = np.stack([patch_fire_counts(data.nodata(k).astype(np.uint8), g, g) for k in keys])
            posv = cnt[cnt > 0]
            d[f"griglia_{g}x{g}"] = {
                "pixel_per_patch": int(area[0, 0]), "patch_totali": int(cnt.size),
                "patch_positive": int((cnt > 0).sum()), "patch_negative": int((cnt == 0).sum()),
                "frazione_patch_positive": float((cnt > 0).mean()),
                "patch_negative_in_immagini_anomale": int(((cnt == 0) & (cnt.reshape(len(keys), -1).sum(1) > 0)[:, None, None]).sum()),
                "patch_negative_in_immagini_normali": int(((cnt == 0) & (cnt.reshape(len(keys), -1).sum(1) == 0)[:, None, None]).sum()),
                "pixel_fuoco_per_patch_positiva": {
                    "min": int(posv.min()), "q25": float(np.percentile(posv, 25)), "mediana": float(np.median(posv)),
                    "q75": float(np.percentile(posv, 75)), "max": int(posv.max())} if posv.size else {},
                "patch_positive_per_immagine_anomala_mediana": float(np.median([(c > 0).sum() for c in cnt if c.sum() > 0]))
                if (cnt.sum(axis=(1, 2)) > 0).any() else 0,
                "patch_con_pixel_senza_dati": int((ndc > 0).sum()),
                "patch_positive_con_pixel_senza_dati": int(((ndc > 0) & (cnt > 0)).sum())}
        ds[split] = d
    (out_root / "dataset_riepilogo.json").write_text(json.dumps(ds, indent=2), encoding="utf-8")
    log(f"[INFO] TEST: {ds['test']['immagini']} immagini, {ds['test']['anomale']} anomale, {ds['test']['normali']} normali")

    # ---------------- id delle immagini ----------------
    anom = sorted([k for k in test_keys if data.mask(k).any()], key=lambda k: (-int(data.mask(k).sum()), k))
    norm = sorted(k for k in test_keys if not data.mask(k).any())
    ids = {k: f"A{i:02d}" for i, k in enumerate(anom, 1)}
    ids.update({k: f"N{i:03d}" for i, k in enumerate(norm, 1)})

    # ---------------- oracolo ----------------
    orc_rows, orc_res, orc_img = [], {}, {}
    rows_by_grid = {}
    for g in (4, 8):
        for cfg in CFGS:
            res, prow, per_img = oracle_stats(test_keys, data, g, cfg)
            orc_rows.append(res)
            if cfg == "base":
                orc_res[f"{g}x{g}"] = res
                rows_by_grid[f"{g}x{g}"] = prow
                orc_img[g] = per_img
                for x in prow:
                    x["nome"] = f"{ids[x['sample_key']]}_r{x['riga']}c{x['colonna']}"
                    x["id"] = ids[x["sample_key"]]
                write_csv(out_root / f"patch_positive_{g}x{g}.csv", prow,
                          ["nome", "id", "sample_key", "riga", "colonna", "pixel_fuoco", "pixel_patch",
                           "frazione_fuoco", "frazione_senza_dati"])
    write_csv(out_root / "oracolo_riepilogo.csv", orc_rows)
    fig_oracle_fractions(out_root / "fig_oracolo_frazioni.png", rows_by_grid, orc_res)
    if anom:
        med = float(np.median([data.mask(k).sum() for k in anom]))
        ex = min(anom, key=lambda k: (abs(float(data.mask(k).sum()) - med), k))
        fig_oracle_example(out_root / "fig_oracolo_esempio.png", data, ex, ids[ex])
    for res in orc_rows:
        log(f"[INFO] ORACOLO {res['griglia']} {res['configurazione']}: {res['pixel_fuoco']} px di fuoco in "
            f"{res['patch_positive']} patch positive = {res['pixel_nelle_patch_positive']} px -> "
            f"frazione {res['frazione_fuoco_nelle_patch_positive']:.5f}, F1 {res['oracolo_f1']:.4f} "
            f"(F1-ottimo {res.get('oracolo_ottimo_f1', float('nan')):.4f})")

    # luminosita' di riferimento: patch negative con dati del TEST
    bright_ref = {}
    if args.luminosita:
        log("[INFO] Luminosita' delle patch: leggo le immagini del TEST...")
        for g in (4, 8):
            vals = []
            for k in test_keys:
                b = data.brightness(k, g)
                cnt = patch_fire_counts(data.mask(k), g, g)
                ndc = patch_fire_counts(data.nodata(k).astype(np.uint8), g, g)
                ok = (cnt == 0) & (ndc == 0) & np.isfinite(b)
                vals.append(b[ok])
            bright_ref[g] = np.sort(np.concatenate(vals))

    # ---------------- backbone ----------------
    checks, results = [], []
    dettaglio = set(args.dettaglio or [])
    for bb, td, vd in combos:
        res = analyse(bb, td, vd, args, data, ids, metric_rows, checks, out_root, dettaglio, bright_ref)
        if res is not None:
            results.append(res)

    # ---------------- tabelle globali ----------------
    backbones = [r["bb"] for r in results]
    by_bb = {r["bb"]: {x["sample_key"]: x for x in r["img_rows"]} for r in results}
    anom_rows = []
    for k in anom:
        row = {"id": ids[k], "sample_key": k, "pixel_fuoco": int(data.mask(k).sum()),
               "n_fuochi": int(cc_label(data.mask(k).astype(bool), structure=STRUCT8)[1]),
               "patch_positive_4x4": orc_img[4].get(k, {}).get("patch_positive", 0),
               "patch_positive_8x8": orc_img[8].get(k, {}).get("patch_positive", 0),
               "oracolo_f1_4x4": orc_img[4].get(k, {}).get("oracolo_f1", float("nan")),
               "oracolo_f1_8x8": orc_img[8].get(k, {}).get("oracolo_f1", float("nan")),
               "frac_pixel_senza_dati": float(data.nodata(k).mean())}
        for bb in backbones:
            x = by_bb[bb].get(k, {})
            row[f"{bb}_img"] = x.get("esito_img", "")
            row[f"{bb}_patch"] = x.get("categoria_patch", "nessuna_patch")
            row[f"{bb}_pixel_f1"] = x.get("pixel_f1", float("nan"))
        row["n_backbone_img_anomala"] = sum(row[f"{bb}_img"] == "TP" for bb in backbones)
        row["n_backbone_patch_localizzata"] = sum(row[f"{bb}_patch"] == "localizzata" for bb in backbones)
        anom_rows.append(row)
    write_csv(out_root / "immagini_anomale.csv", anom_rows)
    if anom_rows and backbones:
        fig_matrix(out_root / "fig_matrice_anomale.png", anom_rows, backbones)
    norm_rows = []
    for k in norm:
        row = {"id": ids[k], "sample_key": k, "frac_pixel_senza_dati": float(data.nodata(k).mean())}
        for bb in backbones:
            x = by_bb[bb].get(k, {})
            row[f"{bb}_img"] = x.get("esito_img", "")
            row[f"{bb}_score_img"] = x.get("score_img", float("nan"))
            row[f"{bb}_patch_fp"] = x.get("patch_fp", 0)
            row[f"{bb}_patch_fp_nodata"] = x.get("patch_fp_nodata", 0)
        row["n_backbone_img_anomala"] = sum(row[f"{bb}_img"] == "FP" for bb in backbones)
        row["n_backbone_con_patch_fp"] = sum(row[f"{bb}_patch_fp"] > 0 for bb in backbones)
        if row["n_backbone_img_anomala"] or row["n_backbone_con_patch_fp"]:
            norm_rows.append(row)
    norm_rows.sort(key=lambda r: (-r["n_backbone_img_anomala"], -r["n_backbone_con_patch_fp"], r["id"]))
    write_csv(out_root / "immagini_normali_falsi_allarmi.csv", norm_rows)

    liv = []
    for r in results:
        s = r["summary"]; im = s["immagine"]
        row = {"backbone": r["bb"], "griglia": s["griglia"], "img_auroc": im["auroc"],
               "img_auroc_score_max": im["auroc_score_max"], "img_soglia_val": im["soglia_val"],
               "img_tp": im["tp"], "img_fn": im["fn"], "img_fp": im["fp"], "img_tn": im["tn"],
               "img_precision": im["precision"], "img_recall": im["recall"], "img_f1": im["f1"],
               "img_accuracy": im["accuracy"], "img_f1_soglia_scelta_sul_test": im["f1_soglia_scelta_sul_test"]}
        for cfg in CFGS:
            L = s["patch_pixel"][cfg]; sfx = "" if cfg == "base" else "_nodata"
            for k in ("soglia_patch", "patch_tp", "patch_fp", "patch_fn", "patch_tn", "patch_precision",
                      "patch_recall", "patch_f1", "anomale_localizzate", "anomale_solo_falsi_allarmi",
                      "anomale_nessuna_patch", "normali_con_falsi_allarmi", "fp_frazione_molto_luminose_p90",
                      "soglia_pixel", "pixel_tp", "pixel_fp", "pixel_fn", "pixel_precision", "pixel_recall",
                      "pixel_f1", "pixel_oracolo_f1", "fuochi_totali", "fuochi_rilevati"):
                row[f"{k}{sfx}"] = L[k]
            for rn in FP_REASONS:
                row[f"fp_{rn}{sfx}"] = L["fp_motivi"].get(rn, 0)
        liv.append(row)
    write_csv(out_root / "riepilogo_livelli.csv", liv)
    (out_root / "controlli.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    n_bad = sum(("DIVERS" in c) for c in checks)
    log("\n".join(["[CHECK] " + c for c in checks]))
    log(f"[OK] report pronto in {out_root} | controlli: {len(checks) - n_bad} OK, {n_bad} diversi")


if __name__ == "__main__":
    main()

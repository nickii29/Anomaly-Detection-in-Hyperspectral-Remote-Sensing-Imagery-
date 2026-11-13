#!/usr/bin/env python3
"""
analisi_qualitativa_activefire_baby.py
======================================
Analisi esplicative (numeriche + qualitative) dei risultati di segmentazione di
PatchCore su ActiveFire_baby. Legge gli stessi _patches.csv di VAL/TEST e le
stesse maschere di pixel_level_metrics.py. Non modifica nulla.

Per ogni combinazione (backbone) produce, in <out-dir>/<backbone>/:

 0. diagnostica (stampata e in riepilogo.json / riepilogo_diagnostica.csv):
    AUROC patch con griglia normale e TRASPOSTA (controllo orientamento: se la
    trasposta e' molto meglio c'e' un bug), AUROC immagine (score = max patch),
    ORACOLO pixel (F1/IoU accendendo esattamente le patch con fuoco = tetto
    massimo con quella griglia), patch con fuoco e pixel di fuoco per patch.

 1. auroc_per_dimensione_fuoco.csv / .png
    AUROC a livello di PATCH separando le patch con fuoco per numero di pixel di
    fuoco contenuti (1-4, 5-19, 20-99, >=100), contro tutte le patch senza fuoco.
    -> se l'AUROC cresce con la dimensione, il problema dei fuochi piccoli e' la
       "diluizione" del segnale nella patch (prova numerica).
    Stessa cosa a livello IMMAGINE (score immagine = max patch).

 2. distribuzioni_score.png
    Istogrammi degli score delle patch: senza fuoco in immagini senza fuoco,
    senza fuoco in immagini con fuoco, con fuoco (per dimensione).

 3. falsi_positivi_galleria.png + falsi_positivi.csv
    Le K patch SENZA fuoco con score piu' alto nel TEST (i falsi allarmi piu'
    "convinti"): immagine falso colore (R=B12, G=B11, B=B8A) con il blocco
    evidenziato. Il CSV ha una colonna 'categoria' vuota da compilare a mano
    (nuvola, acqua/costa, urbano, suolo chiaro, artefatto, ...).

 4. descrittori_spettrali.csv
    Statistiche spettrali (media B12, B11, B8A, luminosita' SWIR, indice
    (B8A-B12)/(B8A+B12)) di: falsi positivi top-K, patch con fuoco, patch
    negative casuali. -> spiega numericamente "cosa" scambia per fuoco il modello.

 5. pointing_game.csv (metriche SENZA soglia, una riga per immagine con fuoco)
    rank della prima patch con fuoco, hit@1 (la patch col massimo e' fuoco),
    hit@3, valori attesi a caso, AUROC intra-immagine, se e' rilevato alla soglia.
    Riassunto in riepilogo_diagnostica.csv e confronto_pointing_game.csv/.png.

 6. casi_studio/*.png  (heatmap con scala di colore GLOBALE per backbone e
    linea della soglia sulla colorbar) + mosaico_casi_studio.png. Categorie:
    A buona segmentazione, B fuoco al 1o posto ma sotto soglia, C fuoco grande
    non localizzato, D fuoco piccolo mancato, E immagine senza fuoco con falsi
    allarmi (--n-casi per categoria). Sotto: descrizione originale.
 5b. casi_studio/*.png
    Figure RGB | heatmap (upsampling PatchCore) | blocchi predetti (TP/FP/FN) |
    GT per: miglior fuoco rilevato, fuoco grande mancato, fuoco piccolo mancato,
    immagine senza fuoco con piu' falsi allarmi.
    Soglia: argmax F1 a livello PATCH calcolata sul VAL (oppure --criterion tpr@X).

In <out-dir>/ produce anche il confronto tra backbone:
    confronto_auroc_per_dimensione.csv / .png

USO:
  python3 segmentazione/analisi_qualitativa_activefire_baby.py \
    --combo hyperfree_frozen   VAL.csv TEST.csv \
    --combo copernicus_finetuned VAL.csv TEST.csv \
    --manifest-csv /data/datasets/ActiveFire_baby/manifest.csv \
    --dataset-root /data/datasets/ActiveFire_baby \
    --out-dir segmentazione/Outputs/analisi_qualitativa
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pixel_level_metrics import (  # noqa: E402
    load_manifest, load_split, upsample_scores, upsample_nearest,
    pick_threshold_argmax_f1, pick_threshold_at_tpr, oracle_pixel,
)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

SIZE_BINS = [(1, 4), (5, 19), (20, 99), (100, 10 ** 9)]
BIN_LABELS = ["1-4 px", "5-19 px", "20-99 px", ">=100 px"]
BAND_NAMES = ["B12", "B11", "B8A"]


# ---------------------------------------------------------------------------
_LAYOUT_COUNT = {"chw": 0, "hwc": 0}


def _roughness(img: np.ndarray) -> float:
    """Differenza media tra pixel adiacenti (orizzontali e verticali), normalizzata:
    un'immagine letta con il layout sbagliato ha un pattern a righe/moire e
    quindi una "rugosita'" molto piu' alta."""
    d = np.nanmean(np.abs(np.diff(img, axis=2))) + np.nanmean(np.abs(np.diff(img, axis=1)))
    return float(d / (np.nanstd(img) + 1e-8))


def load_image(dataset_root: Path, manifest: dict, key: str) -> np.ndarray | None:
    """Immagine POST (3,256,256) dal .bin del manifest. Il layout su disco
    (band-sequential CHW o band-interleaved HWC) viene riconosciuto in automatico
    scegliendo la lettura senza pattern a righe (vedi _roughness)."""
    p = manifest.get(key, {}).get("image_path", "")
    if not p:
        return None
    arr = np.fromfile(dataset_root / p, dtype=np.float32)
    if arr.size != 3 * 256 * 256:
        return None
    chw = arr.reshape(3, 256, 256)
    hwc = arr.reshape(256, 256, 3).transpose(2, 0, 1)
    if _roughness(hwc) < _roughness(chw):
        _LAYOUT_COUNT["hwc"] += 1
        return np.ascontiguousarray(hwc)
    _LAYOUT_COUNT["chw"] += 1
    return chw


def false_color(img: np.ndarray) -> np.ndarray:
    """R=B12, G=B11, B=B8A (ordine gia' del file), stretch 2-98 percentile per banda."""
    out = np.zeros((img.shape[1], img.shape[2], 3), dtype=np.float32)
    for c in range(3):
        b = img[c]
        lo, hi = np.nanpercentile(b, 2), np.nanpercentile(b, 98)
        out[..., c] = np.clip((b - lo) / (hi - lo + 1e-8), 0, 1)
    return out


def safe_auc(y, s) -> float:
    y = np.asarray(y); s = np.asarray(s)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def cell_box(i: int, j: int, g: int, size: int = 256):
    y0, y1 = (i * size) // g, ((i + 1) * size) // g
    x0, x1 = (j * size) // g, ((j + 1) * size) // g
    return y0, y1, x0, x1


# ---------------------------------------------------------------------------
def analyse_combo(name, val_csv, test_csv, manifest, root, out_dir: Path, args) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    val = load_split(Path(val_csv), manifest, root, "val")
    test = load_split(Path(test_csv), manifest, root, "test")
    g = test[0]["grid"].shape[0]
    print(f"\n===== {name}: VAL {len(val)} img, TEST {len(test)} img, griglia {g}x{g}")

    # --- 0) diagnostica: orientamento, AUROC immagine, oracolo
    ys = np.concatenate([(r["counts"] > 0).ravel() for r in test]).astype(int)
    auc_n = safe_auc(ys, np.concatenate([r["grid"].ravel() for r in test]))
    auc_t = safe_auc(ys, np.concatenate([r["grid"].T.ravel() for r in test]))
    auc_img = safe_auc([int(r["has_fire"]) for r in test], [r["grid"].max() for r in test])
    orc = oracle_pixel(test, (256, 256))
    fpp = np.concatenate([r["counts"][r["counts"] > 0] for r in test]) if ys.any() else np.array([0])
    diag = {"grid": f"{g}x{g}", "n_img_test": len(test),
            "n_img_con_fuoco": int(sum(r["has_fire"] for r in test)),
            "patch_con_fuoco": int(ys.sum()), "patch_totali": int(ys.size),
            "pixel_fuoco_per_patch_mediana": float(np.median(fpp)),
            "auroc_patch_normale": auc_n, "auroc_patch_trasposta": auc_t,
            "auroc_immagine": auc_img, "oracolo_pixel_f1": orc["f1"], "oracolo_pixel_iou": orc["iou"]}
    print(f"[DIAG] patch con fuoco {diag['patch_con_fuoco']}/{diag['patch_totali']} "
          f"(mediana {diag['pixel_fuoco_per_patch_mediana']:.0f} px di fuoco per patch)")
    print(f"[DIAG] AUROC patch normale={auc_n:.4f} trasposta={auc_t:.4f}"
          + ("   <-- ATTENZIONE: possibile orientamento sbagliato" if auc_t - auc_n > 0.05 else ""))
    print(f"[DIAG] AUROC immagine={auc_img:.4f} | ORACOLO pixel F1={orc['f1']:.4f} IoU={orc['iou']:.4f}")

    # --- soglia a livello patch, dal VAL
    vs = np.concatenate([r["grid"].ravel() for r in val])
    vy = np.concatenate([(r["counts"] > 0).ravel() for r in val]).astype(np.uint8)
    if args.criterion == "argmax_f1":
        thr = pick_threshold_argmax_f1(vs, vy)[0]
    else:
        thr = pick_threshold_at_tpr(vs, vy, float(args.criterion.split("@")[1]))
    print(f"[INFO] soglia patch ({args.criterion}, dal VAL) = {thr:.5f}")

    # --- tabella patch del TEST
    rows = []  # (img_idx, i, j, score, fire_px, img_has_fire)
    for k, r in enumerate(test):
        for i in range(g):
            for j in range(g):
                rows.append((k, i, j, r["grid"][i, j], int(r["counts"][i, j]), r["has_fire"]))
    P = np.array([(a, b, c, d, e, f) for a, b, c, d, e, f in rows], dtype=np.float64)
    score, firepx, imgfire = P[:, 3], P[:, 4], P[:, 5].astype(bool)
    neg = firepx == 0

    # 1) AUROC per dimensione del fuoco (patch) + immagine
    res = {"backbone": name, "grid": f"{g}x{g}", "threshold_patch": thr, "criterion": args.criterion,
           "diagnostica": diag}
    auc_rows = []
    for (lo, hi), lab in zip(SIZE_BINS, BIN_LABELS):
        pos = (firepx >= lo) & (firepx <= hi)
        a = safe_auc(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]])
        det = float(np.mean(score[pos] >= thr)) if pos.any() else float("nan")
        auc_rows.append({"bin": lab, "n_patch_fuoco": int(pos.sum()), "auroc_patch": a,
                         "frac_rilevate_alla_soglia": det})
    all_pos = firepx > 0
    auc_rows.append({"bin": "tutte", "n_patch_fuoco": int(all_pos.sum()),
                     "auroc_patch": safe_auc(all_pos.astype(int), score),
                     "frac_rilevate_alla_soglia": float(np.mean(score[all_pos] >= thr))})
    # immagine
    img_score = np.array([r["grid"].max() for r in test])
    img_fpx = np.array([int(r["mask"].sum()) for r in test])
    img_neg = img_fpx == 0
    for (lo, hi), lab in zip(SIZE_BINS, BIN_LABELS):
        pos = (img_fpx >= lo) & (img_fpx <= hi)
        auc_rows.append({"bin": f"IMMAGINE {lab}", "n_patch_fuoco": int(pos.sum()),
                         "auroc_patch": safe_auc(np.r_[np.ones(pos.sum()), np.zeros(img_neg.sum())],
                                                 np.r_[img_score[pos], img_score[img_neg]]),
                         "frac_rilevate_alla_soglia": float(np.mean(img_score[pos] >= thr)) if pos.any() else float("nan")})
    with (out_dir / "auroc_per_dimensione_fuoco.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(auc_rows[0])); w.writeheader(); w.writerows(auc_rows)
    for rr in auc_rows:
        print(f"  {rr['bin']:>18}: n={rr['n_patch_fuoco']:>5}  AUROC={rr['auroc_patch']:.3f}  "
              f"rilevate@soglia={rr['frac_rilevate_alla_soglia']:.2f}")
    res["auroc_per_bin"] = {rr["bin"]: rr["auroc_patch"] for rr in auc_rows}

    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [rr["auroc_patch"] for rr in auc_rows[:4]]
    ns = [rr["n_patch_fuoco"] for rr in auc_rows[:4]]
    ax.bar(BIN_LABELS, vals, color="#c0504d")
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="caso (0.5)")
    for x, (v, n) in enumerate(zip(vals, ns)):
        ax.text(x, (v if np.isfinite(v) else 0) + 0.01, f"n={n}", ha="center", fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("AUROC patch"); ax.set_xlabel("pixel di fuoco nella patch")
    ax.set_title(f"{name}: AUROC per dimensione del fuoco"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out_dir / "auroc_per_dimensione_fuoco.png", dpi=150); plt.close(fig)

    # 2) distribuzioni degli score
    fig, ax = plt.subplots(figsize=(7, 4))
    lo_, hi_ = np.percentile(score, 0.5), np.percentile(score, 99.9)
    bins = np.linspace(lo_, hi_, 60)
    ax.hist(score[neg & ~imgfire], bins=bins, density=True, alpha=.45, label="senza fuoco, img senza fuoco")
    ax.hist(score[neg & imgfire], bins=bins, density=True, alpha=.45, label="senza fuoco, img con fuoco")
    small = (firepx >= 1) & (firepx < 20); big = firepx >= 20
    if small.any():
        ax.hist(score[small], bins=bins, density=True, histtype="step", lw=2, label="fuoco 1-19 px")
    if big.any():
        ax.hist(score[big], bins=bins, density=True, histtype="step", lw=2, label="fuoco >=20 px")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"soglia ({args.criterion})")
    ax.set_xlabel("score patch"); ax.set_ylabel("densita'"); ax.set_title(f"{name}: distribuzione degli score")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out_dir / "distribuzioni_score.png", dpi=150); plt.close(fig)

    # 3) galleria falsi positivi
    neg_idx = np.where(neg)[0]
    top = neg_idx[np.argsort(-score[neg_idx])][: args.top_k]
    n_fp_total = int(np.sum(neg & (score >= thr)))
    res["n_patch_negative_sopra_soglia"] = n_fp_total
    res["frac_positivi_predetti_senza_fuoco"] = (
        n_fp_total / max(int(np.sum(score >= thr)), 1))
    fp_rows, fp_desc = [], []
    ncol = 8; nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.9 * nrow + 0.6))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for n_, pidx in enumerate(top):
        k, i, j = int(P[pidx, 0]), int(P[pidx, 1]), int(P[pidx, 2])
        r = test[k]
        img = load_image(root, manifest, r["key"])
        y0, y1, x0, x1 = cell_box(i, j, g)
        ax = axes.ravel()[n_]
        if img is not None:
            ax.imshow(false_color(img))
            crop = img[:, y0:y1, x0:x1]
            d = {f"mean_{b}": float(np.nanmean(crop[c])) for c, b in enumerate(BAND_NAMES)}
            d["swir_brightness"] = float(np.nanmean(crop[0] + crop[1]) / 2)
            d["nbr_like"] = float(np.nanmean((crop[2] - crop[0]) / (crop[2] + crop[0] + 1e-6)))
            fp_desc.append(d)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.5))
        ax.set_title(f"#{n_ + 1} s={score[pidx]:.3g}\n{'img con fuoco' if r['has_fire'] else 'img senza fuoco'}",
                     fontsize=6)
        fp_rows.append({"rank": n_ + 1, "sample_key": r["key"], "patch_row": i, "patch_col": j,
                        "score": float(score[pidx]), "sopra_soglia": bool(score[pidx] >= thr),
                        "img_con_fuoco": r["has_fire"], "categoria": ""})
    fig.suptitle(f"{name}: top-{len(top)} falsi positivi (patch senza fuoco con score piu' alto) - "
                 f"falso colore R=B12 G=B11 B=B8A", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir / "falsi_positivi_galleria.png", dpi=150); plt.close(fig)
    with (out_dir / "falsi_positivi.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fp_rows[0])); w.writeheader(); w.writerows(fp_rows)

    # 4) descrittori spettrali: FP top-K vs fuoco vs negativi casuali
    rng = np.random.default_rng(0)

    def describe(indices):
        out = []
        for pidx in indices:
            k, i, j = int(P[pidx, 0]), int(P[pidx, 1]), int(P[pidx, 2])
            img = load_image(root, manifest, test[k]["key"])
            if img is None:
                continue
            y0, y1, x0, x1 = cell_box(i, j, g)
            crop = img[:, y0:y1, x0:x1]
            d = {f"mean_{b}": float(np.nanmean(crop[c])) for c, b in enumerate(BAND_NAMES)}
            d["swir_brightness"] = float(np.nanmean(crop[0] + crop[1]) / 2)
            d["nbr_like"] = float(np.nanmean((crop[2] - crop[0]) / (crop[2] + crop[0] + 1e-6)))
            out.append(d)
        return out

    groups = {
        f"falsi_positivi_top{len(top)}": fp_desc,
        "patch_con_fuoco": describe(np.where(all_pos)[0]),
        "patch_negative_casuali": describe(rng.choice(neg_idx, size=min(300, neg_idx.size), replace=False)),
    }
    desc_rows = []
    for gname, ds in groups.items():
        if not ds:
            continue
        row = {"gruppo": gname, "n": len(ds)}
        for key in ds[0]:
            v = np.array([d[key] for d in ds])
            row[f"{key}_mediana"] = float(np.median(v))
            row[f"{key}_p25"] = float(np.percentile(v, 25))
            row[f"{key}_p75"] = float(np.percentile(v, 75))
        desc_rows.append(row)
    if desc_rows:
        with (out_dir / "descrittori_spettrali.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(desc_rows[0])); w.writeheader(); w.writerows(desc_rows)
        for row in desc_rows:
            print(f"  [{row['gruppo']:>24}] n={row['n']:>4}  B12={row['mean_B12_mediana']:.4f}  "
                  f"B11={row['mean_B11_mediana']:.4f}  B8A={row['mean_B8A_mediana']:.4f}  "
                  f"NBR~={row['nbr_like_mediana']:.3f}")
    else:
        print("  [WARN] immagini non leggibili dal manifest (image_path): descrittori saltati.")

    # 5) POINTING GAME (metriche SENZA soglia, per immagine con fuoco)
    #    Per ogni immagine con fuoco si ordinano le sue patch per score:
    #    hit@1 = la patch con score massimo contiene fuoco; hit@3 = almeno una
    #    delle prime 3 contiene fuoco; auroc_intra = AUROC tra le patch della
    #    STESSA immagine (fuoco vs non fuoco). Sono indipendenti dalla soglia e
    #    dalla scala degli score dell'immagine: misurano se il modello mette il
    #    fuoco "in cima" dentro l'immagine. hit@k_caso = valore atteso a caso.
    from math import comb
    pg_rows, per_img = [], []
    for k, r in enumerate(test):
        s = r["grid"].ravel(); fz = (r["counts"] > 0).ravel()
        pred = r["grid"] >= thr; gt = r["counts"] > 0
        tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
        n, nf = s.size, int(fz.sum())
        rank = hit1 = hit3 = None; a_in = float("nan")
        if nf > 0:
            order = np.argsort(-s, kind="stable")
            rank = int(np.argmax(fz[order])) + 1
            hit1, hit3 = rank == 1, rank <= 3
            a_in = safe_auc(fz.astype(int), s) if nf < n else float("nan")
            pg_rows.append({"sample_key": r["key"], "pixel_fuoco": int(r["mask"].sum()),
                            "patch_con_fuoco": nf, "patch_totali": n,
                            "rank_prima_patch_fuoco": rank, "hit@1": hit1, "hit@3": hit3,
                            "hit@1_caso": nf / n,
                            "hit@3_caso": 1 - comb(n - nf, min(3, n)) / comb(n, min(3, n)),
                            "auroc_intra_immagine": a_in,
                            "score_max_img": float(s.max()), "score_max_patch_fuoco": float(s[fz].max()),
                            "soglia": thr, "rilevato_alla_soglia": tp > 0})
        per_img.append({"k": k, "iou": iou, "tp": tp, "fp": fp, "fn": fn,
                        "fire_px": int(r["mask"].sum()), "hit1": hit1, "rank": rank,
                        "max": float(s.max())})
    if pg_rows:
        with (out_dir / "pointing_game.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pg_rows[0])); w.writeheader(); w.writerows(pg_rows)
        h1 = np.array([x["hit@1"] for x in pg_rows]); h3 = np.array([x["hit@3"] for x in pg_rows])
        det = np.array([x["rilevato_alla_soglia"] for x in pg_rows])
        big = np.array([x["pixel_fuoco"] >= 20 for x in pg_rows])
        ai = np.array([x["auroc_intra_immagine"] for x in pg_rows], dtype=float)
        pg = {"pointing_hit1": float(h1.mean()), "pointing_hit3": float(h3.mean()),
              "pointing_hit1_caso": float(np.mean([x["hit@1_caso"] for x in pg_rows])),
              "pointing_hit3_caso": float(np.mean([x["hit@3_caso"] for x in pg_rows])),
              "pointing_hit1_fuochi_ge20px": float(h1[big].mean()) if big.any() else float("nan"),
              "pointing_hit1_fuochi_lt20px": float(h1[~big].mean()) if (~big).any() else float("nan"),
              "auroc_intra_immagine_media": float(np.nanmean(ai)) if np.isfinite(ai).any() else float("nan"),
              "frac_img_fuoco_rilevate_alla_soglia": float(det.mean()),
              "frac_img_fuoco_hit1_ma_sotto_soglia": float(np.mean(h1 & ~det))}
        diag.update(pg)
        res["pointing_game"] = pg
        print(f"[DIAG] POINTING GAME (senza soglia): hit@1={pg['pointing_hit1']:.3f} "
              f"(caso {pg['pointing_hit1_caso']:.3f}) | hit@3={pg['pointing_hit3']:.3f} "
              f"(caso {pg['pointing_hit3_caso']:.3f}) | AUROC intra-immagine={pg['auroc_intra_immagine_media']:.3f}")
        print(f"[DIAG] immagini con fuoco rilevate alla soglia={pg['frac_img_fuoco_rilevate_alla_soglia']:.3f} | "
              f"fuoco al 1o posto ma sotto soglia={pg['frac_img_fuoco_hit1_ma_sotto_soglia']:.3f}")

    # 6) casi studio: buoni E difficili, heatmap con scala di colore GLOBALE
    #    (stessi vmin/vmax per tutte le immagini di questa backbone, linea della
    #    soglia sulla colorbar): i colori sono confrontabili tra immagini e si
    #    vede subito se il picco supera la soglia.
    cs_dir = out_dir / "casi_studio"; cs_dir.mkdir(exist_ok=True)
    for old in cs_dir.glob("*.png"):
        old.unlink()
    vmin = float(np.percentile(score, 1)); vmax = float(np.percentile(score, 99.5))
    vmax = max(vmax, thr * 1.05 if thr > 0 else thr + 1e-6)
    res["heatmap_scala_globale"] = {"vmin": vmin, "vmax": vmax}
    fire = [d for d in per_img if d["fire_px"] > 0]
    nofire = [d for d in per_img if d["fire_px"] == 0]
    used, cases = set(), {}

    def take(cands, key, n, prefix, reverse=True):
        cands = sorted([d for d in cands if d["k"] not in used], key=key, reverse=reverse)
        for m_, d in enumerate(cands[:n], 1):
            used.add(d["k"]); cases[f"{prefix}_{m_}"] = d["k"]

    n_c = args.n_casi
    take([d for d in fire if d["tp"] > 0], lambda d: (d["iou"], d["fire_px"]), n_c, "A_buona_segmentazione")
    take([d for d in fire if d["tp"] == 0 and d["hit1"]], lambda d: d["fire_px"], n_c, "B_localizzato_ma_sotto_soglia")
    take([d for d in fire if d["tp"] == 0 and not d["hit1"]], lambda d: d["fire_px"], max(1, n_c - 1), "C_fuoco_grande_non_localizzato")
    take([d for d in fire if d["tp"] == 0], lambda d: d["fire_px"], max(1, n_c - 1), "D_fuoco_piccolo_mancato", reverse=False)
    take(nofire, lambda d: (d["fp"], d["max"]), max(1, n_c - 1), "E_img_senza_fuoco_falsi_allarmi")

    descr = {"A": "buona segmentazione", "B": "fuoco al 1o posto nell'immagine ma sotto soglia",
             "C": "fuoco grande non localizzato", "D": "fuoco piccolo mancato",
             "E": "immagine senza fuoco con falsi allarmi"}
    panels = []
    for cname, k in cases.items():
        r = test[k]
        img = load_image(root, manifest, r["key"])
        heat = upsample_scores(r["grid"], (256, 256), "patchcore", 4.0)
        predb = upsample_nearest((r["grid"] >= thr).astype(np.uint8), (256, 256)).astype(bool)
        gtb = upsample_nearest((r["counts"] > 0).astype(np.uint8), (256, 256)).astype(bool)
        m = r["mask"].astype(bool)
        col = np.zeros((256, 256, 3))
        col[predb & gtb] = (0.1, 0.8, 0.1)      # blocco TP
        col[predb & ~gtb] = (0.9, 0.2, 0.2)     # blocco FP
        col[~predb & gtb] = (1.0, 0.8, 0.0)     # blocco FN
        col[m] = (1, 1, 1)                      # pixel di fuoco GT
        fc = false_color(img) if img is not None else np.zeros((256, 256, 3))
        d = next(x for x in per_img if x["k"] == k)
        info = (f"max img={r['grid'].max():.3g}  soglia={thr:.3g}"
                + (f"  | rank 1a patch fuoco={d['rank']}" if d["rank"] else ""))
        panels.append((cname, r, fc, heat, col, m, info))
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.8))
        axs[0].imshow(fc); axs[0].set_title("falso colore (B12,B11,B8A)")
        im = axs[1].imshow(heat, cmap="inferno", vmin=vmin, vmax=vmax)
        if m.any():
            axs[1].contour(m, levels=[0.5], colors="cyan", linewidths=0.8)
        axs[1].set_title("heatmap, scala GLOBALE\n+ contorno GT")
        cb = fig.colorbar(im, ax=axs[1], fraction=0.046)
        cb.ax.axhline(thr, color="cyan", lw=2); cb.ax.text(1.6, thr, "soglia", va="center", fontsize=7,
                                                          color="black", transform=cb.ax.get_yaxis_transform())
        axs[2].imshow(col); axs[2].set_title("blocchi: verde TP, rosso FP,\ngiallo FN, bianco = pixel fuoco")
        axs[3].imshow(m, cmap="gray"); axs[3].set_title(f"GT ({int(m.sum())} pixel di fuoco)")
        for a in axs:
            a.axis("off")
        fig.suptitle(f"{name} | {descr[cname[0]]} | {r['key']}\n{info} ({args.criterion})", fontsize=9)
        fig.tight_layout(); fig.savefig(cs_dir / f"{cname}.png", dpi=150); plt.close(fig)

    # mosaico unico (comodo per le slide): una riga per caso
    if panels:
        short = {"A": "A) buona", "B": "B) 1o posto,\nsotto soglia", "C": "C) grande non\nlocalizzato",
                 "D": "D) piccolo\nmancato", "E": "E) senza fuoco,\nfalsi allarmi"}
        nr = len(panels); h = 2.7 * nr + 0.8
        fig, axs = plt.subplots(nr, 3, figsize=(9.5, h))
        axs = np.atleast_2d(axs)
        fig.subplots_adjust(left=0.12, right=0.86, top=1 - 0.7 / h, bottom=0.2 / h, hspace=0.25, wspace=0.05)
        for row, (cname, r, fc, heat, col, m, info) in enumerate(panels):
            axs[row, 0].imshow(fc)
            axs[row, 0].set_ylabel(short[cname[0]], fontsize=8)
            im = axs[row, 1].imshow(heat, cmap="inferno", vmin=vmin, vmax=vmax)
            if m.any():
                axs[row, 1].contour(m, levels=[0.5], colors="cyan", linewidths=0.8)
            axs[row, 2].imshow(col)
            axs[row, 1].set_title(info, fontsize=6.5)
            for a in axs[row]:
                a.set_xticks([]); a.set_yticks([])
        axs[0, 0].set_title("falso colore", fontsize=8)
        axs[0, 2].set_title("verde TP, rosso FP, giallo FN", fontsize=8)
        cax = fig.add_axes([0.88, 0.35, 0.015, 0.3])
        cb = fig.colorbar(im, cax=cax); cb.ax.axhline(thr, color="cyan", lw=2)
        cb.set_label("score patch (scala globale); linea = soglia", fontsize=7)
        fig.suptitle(f"{name}: casi studio, soglia {args.criterion}={thr:.3g}", fontsize=10, y=1 - 0.2 / h)
        fig.savefig(cs_dir / "mosaico_casi_studio.png", dpi=130); plt.close(fig)
    res["casi_studio"] = {c: test[k]["key"] for c, k in cases.items()}
    (out_dir / "riepilogo.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combo", nargs=3, action="append", required=True, metavar=("NOME", "VAL_CSV", "TEST_CSV"))
    ap.add_argument("--manifest-csv", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out-dir", default="analisi_qualitativa")
    ap.add_argument("--criterion", default="argmax_f1", help="argmax_f1 oppure tpr@0.80 ecc. (livello patch, dal VAL)")
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--n-casi", type=int, default=3, help="casi studio per categoria (A e B; C, D, E ne hanno uno in meno)")
    args = ap.parse_args()

    manifest = load_manifest(Path(args.manifest_csv))
    root = Path(args.dataset_root)
    out = Path(args.out_dir)
    results = []
    for name, v, t in args.combo:
        if not (os.path.isfile(v) and os.path.isfile(t)):
            print(f"[SKIP] {name}: manca {v if not os.path.isfile(v) else t}")
            continue
        results.append(analyse_combo(name, v, t, manifest, root, out / name, args))
    if not results:
        raise SystemExit("Nessuna combinazione analizzata.")

    # diagnostica di tutte le backbone
    dkeys = list(results[0]["diagnostica"])
    with (out / "riepilogo_diagnostica.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["backbone"] + dkeys)
        for r in results:
            w.writerow([r["backbone"]] + [r["diagnostica"][k] for k in dkeys])

    # confronto tra backbone
    keys = BIN_LABELS + ["tutte"]
    with (out / "confronto_auroc_per_dimensione.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["backbone", "grid"] + keys)
        for r in results:
            w.writerow([r["backbone"], r["grid"]] + [r["auroc_per_bin"].get(k, float("nan")) for k in keys])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(results)
    for n, r in enumerate(results):
        ax.bar(np.arange(4) + n * width - 0.4 + width / 2,
               [r["auroc_per_bin"].get(k, np.nan) for k in BIN_LABELS], width, label=f"{r['backbone']} ({r['grid']})")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(BIN_LABELS); ax.set_ylim(0, 1)
    ax.set_xlabel("pixel di fuoco nella patch"); ax.set_ylabel("AUROC patch")
    ax.set_title("AUROC per dimensione del fuoco - confronto backbone"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "confronto_auroc_per_dimensione.png", dpi=150); plt.close(fig)
    # confronto POINTING GAME (senza soglia) tra backbone
    pgr = [r for r in results if "pointing_game" in r]
    if pgr:
        pk = ["pointing_hit1", "pointing_hit1_caso", "pointing_hit3", "pointing_hit3_caso",
              "pointing_hit1_fuochi_ge20px", "pointing_hit1_fuochi_lt20px", "auroc_intra_immagine_media",
              "frac_img_fuoco_rilevate_alla_soglia", "frac_img_fuoco_hit1_ma_sotto_soglia"]
        with (out / "confronto_pointing_game.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["backbone", "grid"] + pk)
            for r in pgr:
                w.writerow([r["backbone"], r["grid"]] + [r["pointing_game"][k] for k in pk])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(pgr)); wd = 0.25
        ax.bar(x - wd, [r["pointing_game"]["pointing_hit1"] for r in pgr], wd, label="hit@1")
        ax.bar(x, [r["pointing_game"]["pointing_hit3"] for r in pgr], wd, label="hit@3")
        ax.bar(x + wd, [r["pointing_game"]["frac_img_fuoco_rilevate_alla_soglia"] for r in pgr], wd,
               label="rilevate alla soglia (TP>0)")
        ax.scatter(x - wd, [r["pointing_game"]["pointing_hit1_caso"] for r in pgr], color="k", marker="_", s=200,
                   zorder=3, label="hit@1 a caso")
        ax.scatter(x, [r["pointing_game"]["pointing_hit3_caso"] for r in pgr], color="gray", marker="_", s=200,
                   zorder=3, label="hit@3 a caso")
        ax.set_xticks(x); ax.set_xticklabels([f"{r['backbone']}\n({r['grid']})" for r in pgr], fontsize=7)
        ax.set_ylim(0, 1); ax.set_ylabel("frazione di immagini con fuoco")
        ax.set_title("Pointing game (senza soglia) vs rilevamento alla soglia"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "confronto_pointing_game.png", dpi=150); plt.close(fig)

    print(f"[INFO] layout dei .bin riconosciuto: {_LAYOUT_COUNT['chw']} letture CHW, "
          f"{_LAYOUT_COUNT['hwc']} letture HWC (band-interleaved)")
    print(f"\n[OK] Output in {out}")


if __name__ == "__main__":
    main()

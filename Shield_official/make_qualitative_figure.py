"""
Genera una figura qualitativa in stile Fig. 8/10 del paper Shield: per due
tile "con incendio" scelte automaticamente (una dove Shield va bene, una
dove va male), mostra Pre-disastro RGB | Post-disastro RGB | Ground truth |
Predizione Shield colorata (bianco=TP, nero=TN, rosso=FP, verde=FN).

Come sceglie le tile: rilancia Shield (il main.py UFFICIALE, invariato) su
un piccolo pool di tile "con incendio" del test set (--pool), calcola l'F1
pixel-level di ciascuna rispetto alla sua GT, e tiene quella con F1 più alto
(buon esempio) e quella con F1 più basso tra le valide (caso difficile).

Non tocca il metodo Shield: riusa solo prepare_tiles.py e le funzioni di
lettura output di run_shield_batch.py (stesso repo).

Uso (dentro il repo clonato, env shield attivo):
    python make_qualitative_figure.py --dataset floga --pool 15
    python make_qualitative_figure.py --dataset activefire --pool 15 --gt-method intersection

Output: qualitative_<dataset>.png nella cartella corrente.
"""
from __future__ import annotations
import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import prepare_tiles as P
from run_shield_batch import resize_nn, read_pred_and_anom


def run_one_tile(dataset, repo, cfg_path, key, gt_method, env, timeout=180):
    """Prepara + lancia Shield su UNA tile. Ritorna un dict con pred/gt/F1/RGB, o None se fallisce."""
    cfg = yaml.safe_load(open(cfg_path))
    name, ps, nc, epoch = cfg["dataset"], cfg["patch_size"], cfg["n_clusters"], cfg["epoch"]
    out = Path(repo) / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)
    visual = Path(repo) / "experiments" / f"experiments_{name}_p{ps}_c{nc}" / "visual"

    if dataset == "floga":
        k, pre, post, gt, rgb = P.pick_floga(key, only_change=False)
    else:
        k, pre, post, gt, rgb = P.pick_activefire(key, only_change=False, method=gt_method)

    # file ufficiali richiesti dal repo
    P.write_tif(pre, out / "im1.tif"); P.write_tif(post, out / "im2.tif")
    P.write_rgb(pre, out / "im1.png", rgb); P.write_gt(gt, out / "GT.png")
    # anteprima RGB del post, solo per la nostra figura (non richiesta dal repo)
    P.write_rgb(post, out / "im2_rgb_preview.png", rgb)

    # pulizia cache/output stale di un run precedente, senza toccare i file appena scritti
    for f in glob.glob(str(out / "im1_*")) + glob.glob(str(out / "im2_*")):
        if "rgb_preview" not in f:
            os.remove(f)
    if visual.exists():
        for f in glob.glob(str(visual / "*")):
            os.remove(f)

    try:
        subprocess.run([sys.executable, "main.py", "--config", cfg_path],
                       cwd=repo, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None

    pred, anom = read_pred_and_anom(visual, epoch)
    if pred is None:
        return None

    gtb = gt.astype(bool)
    pred_r = resize_nn(pred, gtb.shape).astype(bool)
    tp = int(np.sum(pred_r & gtb)); fp = int(np.sum(pred_r & ~gtb)); fn = int(np.sum(~pred_r & gtb))
    p_ = 100 * tp / (tp + fp) if (tp + fp) else 0.0
    r_ = 100 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0

    pre_rgb = np.asarray(Image.open(out / "im1.png"))
    post_rgb = np.asarray(Image.open(out / "im2_rgb_preview.png"))

    return {"key": k, "pred": pred_r, "gt": gtb, "f1": f1,
            "pre_rgb": pre_rgb, "post_rgb": post_rgb}


def tp_tn_fp_fn_image(pred, gt):
    """Bianco=TP, nero=TN, rosso=FP, verde=FN -- stessa legenda di Fig. 8/10 del paper."""
    h, w = gt.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    tp = pred & gt; tn = (~pred) & (~gt); fp = pred & (~gt); fn = (~pred) & gt
    img[tp] = [255, 255, 255]
    img[tn] = [0, 0, 0]
    img[fp] = [220, 0, 0]
    img[fn] = [0, 180, 0]
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["floga", "activefire"], required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--pool", type=int, default=15,
                     help="quante tile 'con incendio' provare per scegliere buon esempio e caso difficile")
    ap.add_argument("--gt-method", default="intersection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile-timeout", type=int, default=180)
    args = ap.parse_args()

    env = dict(os.environ)
    env.setdefault("TMPDIR", "/data/datasets/ndepalma/tmp")
    env.setdefault("MPLCONFIGDIR", "/data/datasets/ndepalma/mplconfig")
    os.makedirs(env["TMPDIR"], exist_ok=True); os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)

    cfg_path = os.path.join(args.repo, "configs", f"{args.dataset}.yaml")

    if args.dataset == "floga":
        keys, nchg, _ = P.list_floga_keys(args.pool, 0, seed=args.seed)
    else:
        keys, nchg, _ = P.list_activefire_keys(args.pool, 0, args.gt_method, seed=args.seed)
    print(f"Provo {nchg} tile 'con incendio' per scegliere gli esempi...")

    results = []
    for i, k in enumerate(keys, 1):
        r = run_one_tile(args.dataset, args.repo, cfg_path, k, args.gt_method, env, args.tile_timeout)
        if r is not None:
            results.append(r)
            print(f"  [{i}/{len(keys)}] {r['key']}: F1={r['f1']:.1f}")
        else:
            print(f"  [{i}/{len(keys)}] {k}: fallita/scaduta, salto")

    if len(results) < 2:
        raise SystemExit("Non ho abbastanza tile valide per costruire la figura (ne servono almeno 2). "
                          "Prova ad alzare --pool.")

    results.sort(key=lambda r: r["f1"])
    worst, best = results[0], results[-1]
    print(f"\nBuon esempio: {best['key']} (F1={best['f1']:.1f})")
    print(f"Caso difficile: {worst['key']} (F1={worst['f1']:.1f})")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row, (r, label) in enumerate([(best, "Buon esempio"), (worst, "Caso difficile")]):
        axes[row, 0].imshow(r["pre_rgb"]);  axes[row, 0].set_title(f"{label}: {r['key']}\nPre-disastro")
        axes[row, 1].imshow(r["post_rgb"]); axes[row, 1].set_title("Post-disastro")
        axes[row, 2].imshow(r["gt"], cmap="gray"); axes[row, 2].set_title("Ground truth")
        axes[row, 3].imshow(tp_tn_fp_fn_image(r["pred"], r["gt"])); axes[row, 3].set_title(f"Shield (F1={r['f1']:.1f})")
        for ax in axes[row]:
            ax.axis("off")

    handles = [mpatches.Patch(facecolor=[1, 1, 1], edgecolor="black", label="True Positive"),
               mpatches.Patch(facecolor="black", label="True Negative"),
               mpatches.Patch(facecolor=[220/255, 0, 0], label="False Positive"),
               mpatches.Patch(facecolor=[0, 180/255, 0], label="False Negative")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    out_path = f"qualitative_{args.dataset}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nSalvata: {out_path}")


if __name__ == "__main__":
    main()

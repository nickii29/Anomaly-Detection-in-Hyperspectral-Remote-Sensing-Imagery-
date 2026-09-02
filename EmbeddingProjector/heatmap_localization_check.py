#!/usr/bin/env python3
"""
heatmap_localization_check.py

Verifica QUANTITATIVA se le heatmap PatchCore localizzano il bruciato.
Per ogni immagine POST con una GT mask non vuota confronta lo score medio delle
patch DENTRO il bruciato vs FUORI, e calcola hit@1 (la patch col punteggio
massimo cade dentro il bruciato?). Testa anche l'orientamento trasposto, cosi'
un eventuale scambio righe/colonne non nasconde un segnale reale.

Uso (nell'env con pandas+torch):
    conda activate embeddingprojector
    python heatmap_localization_check.py <patches.csv> [MASK_ROOT]

Esempi:
    python heatmap_localization_check.py \
      /home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1_patches.csv
    python heatmap_localization_check.py \
      /data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1_patches.csv

Interpretazione:
    rapporto dentro/fuori > ~1.3  e  hit@1 alto  -> la heatmap localizza il bruciato
    rapporto ~1  e  hit@1 ~ frazione-area-bruciata -> NON localizza (nessun segnale utile)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

MASK_ROOT_DEFAULT = "/data/datasets/FLOGA/FLOGA_GT"
BURN_FRAC = 0.20   # una patch e' "bruciata" se >20% della sua area e' bruciata


def load_mask(base, mask_root):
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


def downsample_mask(m, side):
    """frazione bruciata per patch, su griglia side x side."""
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def eval_orientation(hm, burned):
    inside = hm[burned].mean() if burned.any() else np.nan
    outside = hm[~burned].mean() if (~burned).any() else np.nan
    idx = np.unravel_index(np.argmax(hm), hm.shape)
    hit = bool(burned[idx])
    return inside, outside, hit


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Verifica localizzazione heatmap PatchCore")
    ap.add_argument("csv_path")
    ap.add_argument("--mask-root", default=MASK_ROOT_DEFAULT)
    ap.add_argument("--max", type=int, default=500,
                    help="ferma dopo N immagini bruciate valutate (0 = tutte). Default 500.")
    ap.add_argument("--seed", type=int, default=42, help="seed per il campionamento casuale")
    ap.add_argument("--diff", action="store_true",
                    help="usa la differenza post-pre (isola il bruciato) invece del solo score post")
    args = ap.parse_args()
    csv_path, mask_root, max_eval, use_diff = args.csv_path, args.mask_root, args.max, args.diff

    df = pd.read_csv(csv_path)
    # auto-detect colonne
    def pick(cs):
        for c in cs:
            if c in df.columns:
                return c
    img = pick(["image_name", "image", "filename", "name"])
    idx = pick(["patch_index", "patch_id", "index", "idx"])
    sc  = pick(["patch_score", "score", "anomaly_score", "value"])
    df = df.rename(columns={img: "image_name", idx: "patch_index", sc: "patch_score"})

    # Pre-costruzione veloce (in memoria): stem-normalizzato -> array score per patch_index.
    # Teniamo sia _pre che _post: servono entrambi per la modalita' --diff.
    df["_key"] = df["image_name"].map(lambda x: os.path.splitext(os.path.basename(str(x)))[0])
    df = df.sort_values(["_key", "patch_index"])
    by_key = {k: g["patch_score"].to_numpy(float)
              for k, g in df.groupby("_key", sort=False)}
    post_keys = [k for k in by_key if k.endswith("_post")]
    np.random.RandomState(args.seed).shuffle(post_keys)   # campione casuale

    res = {"normal": [], "transpose": []}
    area_frac = []
    n_burned = 0
    n_seen = 0
    n_nopre = 0
    for key in post_keys:
        n_seen += 1
        if n_seen % 500 == 0:
            print(f"  ...scansionate {n_seen} immagini, {n_burned} bruciate valutate", flush=True)
        post = by_key[key]
        base = key[:-5]   # toglie '_post'
        if use_diff:
            pre = by_key.get(base + "_pre")
            if pre is None or len(pre) != len(post):
                n_nopre += 1
                continue
            s = np.clip(post - pre, 0.0, None)   # solo aumenti = bruciato
        else:
            s = post
        n = len(s)
        side = int(round(np.sqrt(n)))
        if side * side != n:
            continue
        mask = load_mask(base, mask_root)
        if mask is None or mask.sum() == 0:
            continue
        md = downsample_mask(mask, side)
        burned = md > BURN_FRAC
        if not burned.any() or burned.all():
            continue
        n_burned += 1
        area_frac.append(burned.mean())
        hm = s.reshape(side, side)
        res["normal"].append(eval_orientation(hm, burned))
        res["transpose"].append(eval_orientation(hm.T, burned))
        if max_eval and n_burned >= max_eval:
            break

    if n_burned == 0:
        print("Nessuna immagine bruciata valutabile (mask mancanti o vuote).")
        if use_diff and n_nopre:
            print(f"(nota: {n_nopre} immagini POST senza PRE corrispondente nel CSV)")
        return

    print(f"\nCSV: {csv_path}")
    print(f"MODALITA': {'DIFFERENZA post-pre' if use_diff else 'anomalia post (grezza)'}")
    print(f"immagini bruciate valutate: {n_burned}"
          + (f"  (saltate {n_nopre} senza PRE)" if use_diff and n_nopre else ""))
    print(f"frazione media area bruciata (baseline random hit@1): {np.mean(area_frac)*100:.1f}%\n")

    for orient in ("normal", "transpose"):
        arr = np.array([(i, o) for i, o, _ in res[orient]], dtype=float)
        hits = np.mean([h for _, _, h in res[orient]])
        ins, outs = np.nanmean(arr[:, 0]), np.nanmean(arr[:, 1])
        ratio = ins / outs if outs > 1e-9 else float("nan")
        tag = "  <-- righe (default viewer)" if orient == "normal" else "  <-- trasposto"
        print(f"[{orient}]{tag}")
        print(f"   score medio DENTRO bruciato : {ins:.4f}")
        print(f"   score medio FUORI  bruciato : {outs:.4f}")
        print(f"   rapporto dentro/fuori       : {ratio:.3f}   (>1.3 = localizza)")
        print(f"   hit@1 (patch max nel bruciato): {hits*100:.1f}%   "
              f"(random ~ {np.mean(area_frac)*100:.1f}%)\n")

    print("Regola pratica: se in NESSUNO dei due orientamenti il rapporto supera ~1.3 "
          "e l'hit@1 batte la baseline, quel backbone/run non localizza il bruciato.")


if __name__ == "__main__":
    main()
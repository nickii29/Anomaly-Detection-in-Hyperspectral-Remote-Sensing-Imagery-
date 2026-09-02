#!/usr/bin/env python3
"""
feature_change_heatmap.py

Heatmap di localizzazione del bruciato basata sul CAMBIAMENTO delle feature
PRE -> POST (change detection nello spazio degli embedding), NON sullo score
di anomalia. Per ogni patch calcola la distanza tra il vettore-feature della
tile _pre e quello della tile _post: dove la scena e' cambiata (il bruciato) i
due vettori differiscono molto -> heatmap alta.

Fa due cose:
  1) verifica QUANTITATIVA (come heatmap_localization_check.py): rapporto score
     medio dentro/fuori il bruciato + hit@1, su tutte le tile _post con GT mask.
  2) salva N heatmap di esempio sovrapposte alla maschera GT.

Uso (env con torch+numpy+matplotlib, es. embeddingprojector):
    python feature_change_heatmap.py \
        --features-folder /home/ndepalma/anysat_features/patch \
        --mask-root /data/datasets/FLOGA/FLOGA_GT \
        --out-dir /data/datasets/ndepalma/feature_change_heatmaps_anysat_ft \
        --metric cosine --examples 20

Interpretazione: rapporto dentro/fuori > ~1.3 e hit@1 ben sopra la frazione
d'area bruciata -> il cambiamento di feature localizza il bruciato.
"""

import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BURN_FRAC = 0.20  # una patch e' "bruciata" se >20% della sua area lo e'


def load_map(path):
    t = torch.load(path, map_location="cpu")
    if not isinstance(t, torch.Tensor) or t.dim() != 3:
        raise ValueError(f"{path}: atteso [C,H,W], trovato {getattr(t,'shape',None)}")
    return t.float()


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
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def patch_change(pre, post, metric):
    """pre, post: [C,H,W] -> mappa [H,W] di distanza per patch."""
    C, H, W = pre.shape
    a = pre.reshape(C, -1).T   # [P, C]
    b = post.reshape(C, -1).T
    if metric == "cosine":
        an = a / (a.norm(dim=1, keepdim=True) + 1e-8)
        bn = b / (b.norm(dim=1, keepdim=True) + 1e-8)
        d = 1.0 - (an * bn).sum(dim=1)
    else:  # l2
        d = (a - b).norm(dim=1)
    return d.reshape(H, W).numpy()


def eval_orientation(hm, burned):
    inside = hm[burned].mean() if burned.any() else np.nan
    outside = hm[~burned].mean() if (~burned).any() else np.nan
    idx = np.unravel_index(np.argmax(hm), hm.shape)
    hit = bool(burned[idx])
    return inside, outside, hit


def save_example(hm, md, base, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    hn = (hm - hm.min()) / (hm.max() - hm.min() + 1e-9)
    ax[0].imshow(hn, cmap="hot", interpolation="nearest", vmin=0, vmax=1)
    ax[0].set_title("Feature change (PRE→POST)")
    ax[0].axis("off")
    ax[1].imshow(md, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    ax[1].set_title("GT burn mask (downsampled)")
    ax[1].axis("off")
    fig.suptitle(base, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{base}_change_vs_mask.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Heatmap change-detection PRE→POST nello spazio feature")
    ap.add_argument("--features-folder", required=True, help="Cartella con .pt _pre e _post [C,H,W]")
    ap.add_argument("--mask-root", default="/data/datasets/FLOGA/FLOGA_GT")
    ap.add_argument("--out-dir", default="feature_change_heatmaps")
    ap.add_argument("--metric", choices=["cosine", "l2"], default="cosine")
    ap.add_argument("--max", type=int, default=500, help="max tile bruciate valutate (0=tutte)")
    ap.add_argument("--examples", type=int, default=20, help="quante heatmap di esempio salvare")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    feats = args.features_folder

    post_files = [f for f in os.listdir(feats) if f.endswith(".pt") and "_post" in f]
    np.random.RandomState(args.seed).shuffle(post_files)

    res = {"normal": [], "transpose": []}
    area_frac = []
    n_burned = n_seen = n_nopre = n_saved = 0

    for fpost in post_files:
        n_seen += 1
        if n_seen % 500 == 0:
            print(f"  ...scansionate {n_seen}, {n_burned} bruciate valutate", flush=True)

        base = os.path.splitext(fpost)[0][:-5]  # toglie '_post'
        fpre = base + "_pre.pt"
        ppre = os.path.join(feats, fpre)
        if not os.path.exists(ppre):
            n_nopre += 1
            continue

        mask = load_mask(base, args.mask_root)
        if mask is None or mask.sum() == 0:
            continue

        pre = load_map(ppre)
        post = load_map(os.path.join(feats, fpost))
        if pre.shape != post.shape:
            continue

        hm = patch_change(pre, post, args.metric)   # [side, side]
        side = hm.shape[0]
        md = downsample_mask(mask, side)
        burned = md > BURN_FRAC
        if not burned.any() or burned.all():
            continue

        n_burned += 1
        area_frac.append(burned.mean())
        res["normal"].append(eval_orientation(hm, burned))
        res["transpose"].append(eval_orientation(hm.T, burned))

        if n_saved < args.examples:
            save_example(hm, md, base, args.out_dir)
            n_saved += 1

        if args.max and n_burned >= args.max:
            break

    if n_burned == 0:
        print("Nessuna tile bruciata valutabile.")
        if n_nopre:
            print(f"(nota: {n_nopre} tile _post senza _pre corrispondente nella cartella)")
        return

    print(f"\nCartella feature: {feats}")
    print(f"METRICA change: {args.metric}")
    print(f"tile bruciate valutate: {n_burned}"
          + (f"  (saltate {n_nopre} senza _pre)" if n_nopre else ""))
    print(f"frazione media area bruciata (baseline hit@1): {np.mean(area_frac)*100:.1f}%")
    print(f"heatmap di esempio salvate in: {args.out_dir}\n")

    for orient in ("normal", "transpose"):
        arr = np.array([(i, o) for i, o, _ in res[orient]], dtype=float)
        hits = np.mean([h for _, _, h in res[orient]])
        ins, outs = np.nanmean(arr[:, 0]), np.nanmean(arr[:, 1])
        ratio = ins / outs if outs > 1e-9 else float("nan")
        tag = "  <-- righe (default viewer)" if orient == "normal" else "  <-- trasposto"
        print(f"[{orient}]{tag}")
        print(f"   change medio DENTRO bruciato : {ins:.4f}")
        print(f"   change medio FUORI  bruciato : {outs:.4f}")
        print(f"   rapporto dentro/fuori        : {ratio:.3f}   (>1.3 = localizza)")
        print(f"   hit@1 (patch max nel bruciato): {hits*100:.1f}%   "
              f"(random ~ {np.mean(area_frac)*100:.1f}%)\n")


if __name__ == "__main__":
    main()

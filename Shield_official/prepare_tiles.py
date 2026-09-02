"""
Adattatore: converte UN tile (FLOGA o Active Fire) nel formato che il codice
UFFICIALE di Shield si aspetta, dentro la cartella del repo clonato:

    <repo>/dataset/<name>/im1.tif    immagine PRE  (bande x H x W, uint16, GTiff)
    <repo>/dataset/<name>/im2.tif    immagine POST
    <repo>/dataset/<name>/im1.png    RGB del PRE (serve al CRF come guida)
    <repo>/dataset/<name>/GT.png     ground truth (255 = cambiamento, 0 = no)

Poi si lancia il LORO main.py:  python main.py configs/<dataset>.yaml
(con 'dataset: <name>' nel config).

Uso (sul server, in un env con osgeo/gdal + Pillow + numpy + tifffile):
    # FLOGA: primo tile con incendio
    python prepare_tiles.py --dataset floga --repo /home/ndepalma/Shield_repo --only-change
    # Active Fire: un tile specifico
    python prepare_tiles.py --dataset activefire --repo /home/ndepalma/Shield_repo --only-change
    # oppure scegli la chiave:
    python prepare_tiles.py --dataset floga --repo ... --key <base_del_tile>
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image

# ---- percorsi dei dataset (adatta se necessario) --------------------------
FLOGA = dict(pre="/data/datasets/FLOGA/FLOGA_PRE", post="/data/datasets/FLOGA/FLOGA_POST",
             gt="/data/datasets/FLOGA/FLOGA_GT", n_bands=9, rgb=(2, 1, 0),
             csv="/data/datasets/ndepalma/new_split/images_test_semisupervised.csv")
ACTIVEFIRE = dict(root="/data/datasets/ndepalma/new_split_activefire",
                  csv="/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv",
                  masks="/data/datasets/ActiveFire/*_masks", n_bands=8, rgb=(3, 2, 1),
                  gt_method="intersection")


# ---- lettura ---------------------------------------------------------------
def load_pt(p):
    import torch
    t = torch.load(p, map_location="cpu")
    return t.float().numpy() if hasattr(t, "numpy") else np.asarray(t, dtype=np.float32)


def load_tif(p, n_bands):
    import tifffile
    a = np.asarray(tifffile.imread(p)).astype(np.float32)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[0] > a.shape[-1]:
        a = np.moveaxis(a, -1, 0)
    return a[:n_bands]


def load_gt(p):
    if str(p).endswith(".pt"):
        m = load_pt(p)
    else:
        import tifffile
        m = np.asarray(tifffile.imread(p))
    m = np.squeeze(m)
    if m.ndim == 3:
        m = m[0] if m.shape[0] <= m.shape[-1] else m[..., 0]
    return (m > 0).astype(np.uint8)


# ---- scrittura nel formato del repo ---------------------------------------
def write_tif(img, path):
    """img [C,H,W] -> TIFF multibanda uint16 (letto dall'imread patchato con tifffile)."""
    import tifffile
    arr = np.clip(img, 0, 65535).astype(np.uint16)   # [C,H,W]
    tifffile.imwrite(str(path), arr)


def write_rgb(img, path, rgb_idx):
    r, g, b = rgb_idx
    st = np.stack([img[r], img[g], img[b]], axis=-1).astype(np.float32)
    lo, hi = np.percentile(st, 2), np.percentile(st, 98)
    st = np.clip((st - lo) / (hi - lo + 1e-6), 0, 1) * 255
    Image.fromarray(st.astype(np.uint8)).save(path)


def write_gt(gt01, path):
    Image.fromarray((gt01 * 255).astype(np.uint8)).save(path)   # grayscale 0/255


# ---- selezione del tile ----------------------------------------------------
def pick_floga(key, only_change):
    d = FLOGA
    pres = {Path(f).name[:-len("_pre.pt")]: f for f in glob.glob(d["pre"] + "/*_pre.pt")}
    keys = [key] if key else sorted(pres)
    for k in keys:
        pp, qp = pres.get(k), os.path.join(d["post"], k + "_post.pt")
        gp = os.path.join(d["gt"], k + "_mask.pt")
        if not (pp and os.path.exists(qp) and os.path.exists(gp)):
            continue
        gt = load_gt(gp)
        if only_change and not gt.any():
            continue
        return k, load_pt(pp)[:d["n_bands"]], load_pt(qp)[:d["n_bands"]], gt, d["rgb"]
    raise SystemExit("Nessun tile FLOGA adatto trovato")


def pick_activefire(key, only_change, method):
    d = ACTIVEFIRE
    rows = list(csv.DictReader(open(d["csv"])))
    bykey = {}
    for r in rows:
        base = r["sample_name"].replace("_pre", "").replace("_post", "")
        tag = "pre" if r["folder"].endswith("PRE") else "post"
        bykey.setdefault(base, {})[tag] = (r["sample_name"], r["folder"], str(r.get("label")))
    keys = [key] if key else sorted(bykey)
    for k in keys:
        v = bykey.get(k, {})
        if "pre" not in v or "post" not in v:
            continue
        pp = os.path.join(d["root"], v["pre"][1], v["pre"][0] + ".tif")
        qp = os.path.join(d["root"], v["post"][1], v["post"][0] + ".tif")
        if not (os.path.exists(pp) and os.path.exists(qp)):
            continue
        patch = k.split("_")[-1]; scene = "_".join(k.split("_")[:-1])
        cand = glob.glob(f"{d['masks']}/{scene}_{method}_{patch}.tif")
        gt = load_gt(cand[0]) if cand else None
        if only_change and (gt is None or not gt.any()):
            continue
        if gt is None:
            gt = np.zeros((256, 256), np.uint8)
        return k, load_tif(pp, d["n_bands"]), load_tif(qp, d["n_bands"]), gt, d["rgb"]
    raise SystemExit("Nessun tile Active Fire adatto trovato")


def _keys_from_csv(csv_path, n_change, n_normal, seed=0):
    """Legge un test-split CSV (sample_name, folder, label) e ritorna chiavi
    (base senza _pre/_post) bilanciate: n_change con label post=1, n_normal con 0."""
    import random
    rows = list(csv.DictReader(open(csv_path)))
    bykey = {}
    for r in rows:
        base = r["sample_name"].replace("_pre", "").replace("_post", "")
        tag = "pre" if r["folder"].upper().endswith("PRE") else "post"
        bykey.setdefault(base, {})[tag] = str(r.get("label"))
    keys = [k for k, v in bykey.items() if "pre" in v and "post" in v]
    random.Random(seed).shuffle(keys)
    chg, nrm = [], []
    for k in keys:
        if len(chg) >= n_change and len(nrm) >= n_normal:
            break
        label = bykey[k]["post"]
        if label == "1" and len(chg) < n_change:
            chg.append(k)
        elif label == "0" and len(nrm) < n_normal:
            nrm.append(k)
    return chg + nrm, len(chg), len(nrm)


def list_floga_keys(n_change, n_normal, seed=0):
    # usa lo STESSO test split dei backbone, per un confronto coerente
    return _keys_from_csv(FLOGA["csv"], n_change, n_normal, seed)


def list_activefire_keys(n_change, n_normal, method, seed=0):
    # stesso test split usato per i backbone
    return _keys_from_csv(ACTIVEFIRE["csv"], n_change, n_normal, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["floga", "activefire"], required=True)
    ap.add_argument("--repo", required=True, help="cartella del repo Shield clonato")
    ap.add_argument("--name", default=None, help="nome cartella dataset (default: <dataset>_run)")
    ap.add_argument("--key", default=None, help="chiave del tile (default: primo con incendio)")
    ap.add_argument("--only-change", action="store_true")
    ap.add_argument("--gt-method", default=ACTIVEFIRE["gt_method"])
    args = ap.parse_args()

    name = args.name or f"{args.dataset}_run"
    out = Path(args.repo) / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "floga":
        key, pre, post, gt, rgb = pick_floga(args.key, args.only_change)
    else:
        key, pre, post, gt, rgb = pick_activefire(args.key, args.only_change, args.gt_method)

    write_tif(pre, out / "im1.tif")
    write_tif(post, out / "im2.tif")
    write_rgb(pre, out / "im1.png", rgb)
    write_gt(gt, out / "GT.png")

    print(f"[OK] tile '{key}' scritto in {out}")
    print(f"     im1.tif/im2.tif: {pre.shape[0]} bande {pre.shape[1]}x{pre.shape[2]}")
    print(f"     pixel di cambiamento nella GT: {int(gt.sum())}")
    print(f"\nOra lancia il LORO codice:  cd {args.repo} && python main.py configs/{args.dataset}.yaml")


if __name__ == "__main__":
    main()

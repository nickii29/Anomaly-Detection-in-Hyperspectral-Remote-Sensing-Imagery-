"""
Verifica (senza lanciare Shield): mostra i percorsi pre/post/GT reali che
l'adattatore userebbe per un piccolo campione di tile, per entrambi i
dataset, e controlla che esistano sul disco.

Uso (dentro il repo clonato, dove sono anche prepare_tiles.py/run_shield_batch.py):
    python check_pairs.py --dataset both --n 5
    python check_pairs.py --dataset floga --n 10
    python check_pairs.py --dataset activefire --n 10
"""
from __future__ import annotations
import argparse
import csv
import glob
import os

import prepare_tiles as P


def _mark(ok):
    return "OK" if ok else "MANCA"


def check_floga(n):
    d = P.FLOGA
    print("\n=== FLOGA ===")
    print(f"pre : {d['pre']}/<key>_pre.pt")
    print(f"post: {d['post']}/<key>_post.pt")
    print(f"gt  : {d['gt']}/<key>_mask.pt")
    print(f"csv : {d['csv']}\n")

    keys, nchg, nnrm = P.list_floga_keys(n, n)
    print(f"({nchg} con incendio, {nnrm} normali, dal test split)\n")

    pres = {os.path.basename(f)[:-len("_pre.pt")]: f for f in glob.glob(d["pre"] + "/*_pre.pt")}
    for k in keys:
        pp = pres.get(k)
        qp = os.path.join(d["post"], k + "_post.pt")
        gp = os.path.join(d["gt"], k + "_mask.pt")
        print(f"[{k}]")
        print(f"  pre : {pp}  [{_mark(pp and os.path.exists(pp))}]")
        print(f"  post: {qp}  [{_mark(os.path.exists(qp))}]")
        print(f"  gt  : {gp}  [{_mark(os.path.exists(gp))}]")


def check_activefire(n, method):
    d = P.ACTIVEFIRE
    print("\n=== ACTIVE FIRE ===")
    print(f"root : {d['root']}/<folder>/<sample_name>.tif")
    print(f"masks: {d['masks']}/<scene>_<method>_<patch>.tif")
    print(f"csv  : {d['csv']}\n")

    keys, nchg, nnrm = P.list_activefire_keys(n, n, method)
    print(f"({nchg} con incendio, {nnrm} normali, dal test split)\n")

    rows = list(csv.DictReader(open(d["csv"])))
    bykey = {}
    for r in rows:
        base = r["sample_name"].replace("_pre", "").replace("_post", "")
        tag = "pre" if r["folder"].endswith("PRE") else "post"
        bykey.setdefault(base, {})[tag] = (r["sample_name"], r["folder"])

    for k in keys:
        v = bykey.get(k, {})
        pp = os.path.join(d["root"], v["pre"][1], v["pre"][0] + ".tif") if "pre" in v else None
        qp = os.path.join(d["root"], v["post"][1], v["post"][0] + ".tif") if "post" in v else None
        patch = k.split("_")[-1]; scene = "_".join(k.split("_")[:-1])
        cand = glob.glob(f"{d['masks']}/{scene}_{method}_{patch}.tif")
        print(f"[{k}]")
        print(f"  pre : {pp}  [{_mark(pp and os.path.exists(pp))}]")
        print(f"  post: {qp}  [{_mark(qp and os.path.exists(qp))}]")
        print(f"  gt  : {cand[0] if cand else '(nessuna maschera trovata)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["floga", "activefire", "both"], default="both")
    ap.add_argument("--n", type=int, default=5, help="quante tile con incendio + quante normali mostrare")
    ap.add_argument("--gt-method", default="intersection")
    args = ap.parse_args()
    if args.dataset in ("floga", "both"):
        check_floga(args.n)
    if args.dataset in ("activefire", "both"):
        check_activefire(args.n, args.gt_method)


if __name__ == "__main__":
    main()

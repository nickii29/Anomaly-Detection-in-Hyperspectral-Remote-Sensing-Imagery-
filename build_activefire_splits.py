"""
make_split.py
=============

Crea lo split train/val/test in stile FLOGA per il dataset Active Fire post+pre,
tenendo le coppie PRE/POST insieme.

ETICHETTATURA DEI POST (scelta metodologica):
  - Normale (label 0): patch SENZA nessuna maschera (nessun metodo ha visto fuoco)
                       -> normali "puliti".
  - Anomalo (label 1): patch con maschera 'intersection' che ha >=1 pixel di fuoco
                       (tutti i metodi concordano) -> anomalie "sicure".
  - Incerto: patch che ha una maschera di qualche metodo ma NON un fuoco confermato
             da intersection -> SCARTATO (non entra nello split), per non sporcare
             ne' i normali ne' gli anomali.
I PRE sono sempre normali (label 0) per costruzione (immagine prima dell'incendio).

SPLIT:
  - stratificato per classe (coppie normali NN vs anomale NA)
  - train 60% / val 8% / test 32%, selezione casuale con seed fisso (riproducibile)
  - le due immagini di una coppia (pre e post) finiscono nello STESSO split.

OUTPUT (in --output-dir), identico a FLOGA:
  - ActiveFire_PRE/   symlink a tutti i pre usati   (nome: <stem>_pre.tif)
  - ActiveFire_POST/  symlink a tutti i post usati  (nome: <stem>_post.tif)
  - images_train_semisupervised.csv
  - images_val_semisupervised.csv
  - images_test_semisupervised.csv
    con colonne:  sample_name,folder,label
  - split_summary.txt  (riepilogo conteggi)

Nel test, a valle: le righe con folder=ActiveFire_PRE sono la Memory Bank (normalita'
di riferimento), quelle con folder=ActiveFire_POST sono il Test Set (label 0 = normal
test, label 1 = anomaly test). Il Coreset e' un passo successivo, non fatto qui.

USO:
    python make_split.py \
        --active-fire /data/datasets/ActiveFire \
        --pre-dir     /data/datasets/ActiveFire/ActiveFire_pre \
        --output-dir  /data/datasets/ndepalma/new_split_activefire \
        --seed 42
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from collections import Counter
from pathlib import Path

import rasterio

CONTINENTS = ["Africa", "Asia", "Europe", "North_America", "Oceania", "South_America"]


def key(fname: str) -> tuple[str, str, str]:
    """Chiave patch = (pathrow, data, numero_patch), indipendente da tier e metodo."""
    p = Path(fname).stem.split("_")
    return (p[2], p[3], p[-1])


def build_pairs(active_fire: Path, pre_dir: Path):
    """Ritorna la lista delle coppie usabili e i conteggi degli scarti.

    Ogni elemento: dict(stem, continent, post_path, pre_path, label)
    """
    pairs = []
    stats = Counter()
    for c in CONTINENTS:
        img_dir = active_fire / c
        mask_dir = active_fire / f"{c}_masks"
        pre_c = pre_dir / c
        if not img_dir.is_dir():
            print(f"  {c}: cartella immagini assente, salto")
            continue

        # chiavi di TUTTE le maschere (qualunque metodo) -> patch "con fuoco (qualche metodo)"
        any_mask = set()
        inter_paths = {}
        if mask_dir.is_dir():
            for m in mask_dir.glob("*.tif"):
                any_mask.add(key(m.name))
            for m in mask_dir.glob("*intersection*.tif"):
                inter_paths[key(m.name)] = m

        # patch anomali sicuri: intersection con >=1 pixel di fuoco
        inter_fire = set()
        for k, m in inter_paths.items():
            try:
                with rasterio.open(m) as src:
                    if int(src.read(1).max()) > 0:
                        inter_fire.add(k)
            except Exception:  # noqa: BLE001
                pass  # maschera illeggibile: la ignoriamo (finira' tra gli scartati)

        for post in sorted(img_dir.glob("*.tif")):
            stem = post.stem
            k = key(post.name)
            pre_path = pre_c / f"{stem}_PRE.tif"
            if not pre_path.exists():
                stats["no_pre"] += 1
                continue  # senza pre non c'e' coppia
            if k not in any_mask:
                label = 0                       # normale pulito
            elif k in inter_fire:
                label = 1                       # anomalo sicuro
            else:
                stats["scartati_incerti"] += 1  # ha una maschera ma non intersection
                continue
            pairs.append({"stem": stem, "continent": c,
                          "post_path": post, "pre_path": pre_path, "label": label})
        print(f"  {c}: fatto")
    return pairs, stats


def stratified_split(pairs, frac_train, frac_val, seed):
    """Split stratificato per label. Ritorna dict split -> lista di coppie."""
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for p in pairs:
        by_label[p["label"]].append(p)
    out = {"train": [], "val": [], "test": []}
    for label, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_tr = int(round(n * frac_train))
        n_va = int(round(n * frac_val))
        out["train"] += items[:n_tr]
        out["val"] += items[n_tr:n_tr + n_va]
        out["test"] += items[n_tr + n_va:]
    for s in out:
        rng.shuffle(out[s])
    return out


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(src.resolve(), dst)


def write_outputs(splits, out_dir: Path, make_symlinks: bool):
    pre_folder, post_folder = "ActiveFire_PRE", "ActiveFire_POST"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        csv_path = out_dir / f"images_{split}_semisupervised.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_name", "folder", "label"])
            for p in rows:
                pre_name = f"{p['stem']}_pre"
                post_name = f"{p['stem']}_post"
                w.writerow([pre_name, pre_folder, 0])
                w.writerow([post_name, post_folder, p["label"]])
                if make_symlinks:
                    _link(p["pre_path"], out_dir / pre_folder / f"{pre_name}.tif")
                    _link(p["post_path"], out_dir / post_folder / f"{post_name}.tif")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--active-fire", required=True,
                    help="Cartella con i continenti e le *_masks (es. /data/datasets/ActiveFire)")
    ap.add_argument("--pre-dir", required=True,
                    help="Cartella con i pre per continente (es. .../ActiveFire_pre)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--frac-train", type=float, default=0.60)
    ap.add_argument("--frac-val", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-symlinks", action="store_true",
                    help="Non creare le cartelle di symlink (solo CSV)")
    args = ap.parse_args()

    print("Costruzione coppie ed etichettatura...")
    pairs, stats = build_pairs(Path(args.active_fire), Path(args.pre_dir))
    n0 = sum(1 for p in pairs if p["label"] == 0)
    n1 = sum(1 for p in pairs if p["label"] == 1)
    print(f"\nCoppie usabili: {len(pairs)}  (normali {n0}, anomale {n1})")
    print(f"Scartate: senza pre={stats['no_pre']}, incerte={stats['scartati_incerti']}")

    splits = stratified_split(pairs, args.frac_train, args.frac_val, args.seed)

    write_outputs(splits, Path(args.output_dir), not args.no_symlinks)

    # riepilogo
    lines = ["Split Active Fire (stile FLOGA) - coppie PRE/POST insieme",
             f"seed={args.seed}  train={args.frac_train}  val={args.frac_val}  "
             f"test={round(1-args.frac_train-args.frac_val,4)}",
             "",
             f"{'split':<8}{'coppie':>8}{'normali':>9}{'anomale':>9}"
             f"{'righe CSV':>11}"]
    for s in ["train", "val", "test"]:
        rows = splits[s]
        c0 = sum(1 for p in rows if p["label"] == 0)
        c1 = sum(1 for p in rows if p["label"] == 1)
        lines.append(f"{s:<8}{len(rows):>8}{c0:>9}{c1:>9}{len(rows)*2:>11}")
    total = len(pairs)
    lines.append(f"{'TOTALE':<8}{total:>8}{n0:>9}{n1:>9}{total*2:>11}")
    summary = "\n".join(lines)
    print("\n" + summary)
    (Path(args.output_dir) / "split_summary.txt").write_text(summary + "\n")
    print(f"\nCSV e cartelle in: {args.output_dir}")


if __name__ == "__main__":
    main()
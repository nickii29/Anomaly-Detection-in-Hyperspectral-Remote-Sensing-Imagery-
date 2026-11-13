"""
build_activefire_3bands.py
==========================

Crea "ActiveFire grande a 3 bande": la stessa versione FLOGA-style di ActiveFire
prodotta da build_activefire_splits.py (new_split_activefire: stessi tile,
stesso split train/val/test, stesse etichette), ma con SOLO le 3 bande di
ActiveFire_baby ("ActiveFire geomatched"), nello stesso ordine.

Serve per l'ablation sul numero di bande (SHIELD e AnySat): ActiveFire grande a
10 bande vs grande a 3 bande vs geomatched a 3 bande. Cambiano solo le bande.

BANDE
  ActiveFire, ordine su disco (10 bande Landsat-8 OLI/TIRS, manca la
  pancromatica B8):
      idx  0   1   2   3   4   5   6   7   8    9
           B1  B2  B3  B4  B5  B6  B7  B9  B10  B11
  Si tengono gli idx (6, 5, 4) = [B7, B6, B5] = [SWIR2, SWIR1, NIR]: le 3 bande
  di ActiveFire_baby, nel suo ordine su disco. In baby si chiamano
  [B12, B11, B8A] (nomenclatura S2 della pipeline AI4SEC), ma le scene sono
  Landsat-8 (LC08_L1TP_...): B12 = B7, B11 = B6, B8A = B5.
  Il canale 0 e' SWIR2 sia qui sia in baby, quindi le impostazioni a 3 bande di
  baby valgono uguali (SHIELD rgb=(0,1,2); AnySat band_map (2,2,2,2,2,2,2,2,1,0)
  oppure input_bands (B7, B6, B5)).

COSA RESTA UGUALE rispetto a new_split_activefire
  - I CSV images_{train,val,test}_semisupervised.csv sono copiati IDENTICI:
    stessi sample_name, stesse cartelle ActiveFire_PRE / ActiveFire_POST,
    stesse label. PatchCore, SubspaceAD, compute_margins_all.py e SHIELD vedono
    lo stesso split e gli stessi nomi.
  - I pixel sono copiati senza conversioni: stesso dtype della sorgente (DN
    uint16, NON riflettanza come baby). La normalizzazione resta quella di ogni
    metodo (SHIELD: z-score per banda calcolato sul pre; AnySat: mean/std del
    train).

OUTPUT (in --dst-root, default /data/datasets/ndepalma/new_split_activefire_3b)
    ActiveFire_PRE/<sample_name>.tif    (3, H, W), stesso dtype della sorgente
    ActiveFire_POST/<sample_name>.tif
    images_<split>_semisupervised.csv   copia identica, solo per gli split fatti
    split_summary.txt                   copia, se c'e' nella sorgente
    bands_3b.json                       provenienza: bande tenute, indici, split

I .tif sono scritti con tifffile, channel-first (3, H, W), come quelli di
ActiveFire_baby_split: il dataloader AnySat, lo script di fine-tuning, gli
script delle statistiche e l'adattatore SHIELD li leggono gia' cosi'. Non c'e'
georeferenziazione: nessuno di questi script la usa.

Lo script e' RIPETIBILE: salta i .tif gia' presenti. La scrittura e' atomica
(file .part rinominato alla fine), quindi un file interrotto non viene mai preso
per buono. Alla fine rilegge un campione di file e controlla che siano identici
alle bande 6, 5, 4 della sorgente.

SPAZIO SU DISCO: circa 385 KB per tile 256x256 uint16. Lo spazio viene stimato e
controllato prima di partire; --compress (zlib, senza perdita) occupa di meno.

USO (sul server):
    python3 build_activefire_3bands.py --dry-run        # solo controlli, non scrive
    python3 build_activefire_3bands.py                  # train + val + test
    python3 build_activefire_3bands.py --splits test    # solo il test (SHIELD, frozen)
    python3 build_activefire_3bands.py --workers 16 --compress
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import filecmp
import json
import logging
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile

# tifffile avvisa (innocuo) sul tag GDAL_NODATA di alcuni GeoTIFF di ActiveFire
logging.getLogger("tifffile").setLevel(logging.ERROR)

DEFAULT_SRC = Path("/data/datasets/ndepalma/new_split_activefire")
DEFAULT_DST = Path("/data/datasets/ndepalma/new_split_activefire_3b")

# ordine delle bande nei .tif di ActiveFire (10 bande, manca la pancromatica B8)
SRC_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11")
# bande da tenere, nell'ordine di ActiveFire_baby su disco ([B12, B11, B8A] in nomi S2)
KEEP_BANDS = ("B7", "B6", "B5")
BABY_NAMES = {"B7": "B12 (SWIR2)", "B6": "B11 (SWIR1)", "B5": "B8A (NIR)"}

SPLITS = ("train", "val", "test")
CSV_NAME = "images_{}_semisupervised.csv"
INFO_NAME = "bands_3b.json"


# -----------------------------------------------------------------------------
# lettura / scrittura
# -----------------------------------------------------------------------------
def to_chw(a: np.ndarray, n_bands: int) -> np.ndarray:
    """Porta un tile a (C, H, W), qualunque sia il layout su disco."""
    if a.ndim != 3:
        raise ValueError(f"attese 3 dimensioni (bande, H, W), trovata shape {a.shape}")
    if a.shape[0] == n_bands and a.shape[-1] != n_bands:
        return a                                  # gia' (C, H, W)
    if a.shape[-1] == n_bands and a.shape[0] != n_bands:
        return np.moveaxis(a, -1, 0)              # (H, W, C) -> (C, H, W)
    raise ValueError(f"non trovo un asse con {n_bands} bande nella shape {a.shape}")


def read_chw(path: Path, n_bands: int) -> np.ndarray:
    return to_chw(np.asarray(tifffile.imread(str(path))), n_bands)


def write_tif(path: Path, arr: np.ndarray, compress: bool) -> None:
    """(3, H, W) -> un'unica pagina TIFF a 3 campioni, planare (channel-first)."""
    kw = dict(photometric="minisblack", planarconfig="separate")
    if not compress:
        tifffile.imwrite(str(path), arr, **kw)
        return
    try:
        tifffile.imwrite(str(path), arr, compression="zlib", **kw)
    except TypeError:  # tifffile vecchio (< 2021): il parametro si chiama 'compress'
        tifffile.imwrite(str(path), arr, compress=6, **kw)


def convert_one(src: Path, dst: Path, idx: tuple[int, ...], n_src: int,
                compress: bool, overwrite: bool) -> str:
    if dst.exists() and not overwrite:
        return "skip"
    out = np.ascontiguousarray(read_chw(src, n_src)[list(idx)])
    tmp = dst.with_name(dst.name + ".part")
    write_tif(tmp, out, compress)
    os.replace(tmp, dst)                          # atomico: niente file a meta'
    return "ok"


# -----------------------------------------------------------------------------
# CSV dello split
# -----------------------------------------------------------------------------
def read_split_rows(src_root: Path, splits) -> dict[str, list[dict]]:
    rows = {}
    for s in splits:
        p = src_root / CSV_NAME.format(s)
        if not p.is_file():
            raise SystemExit(f"[ERRORE] manca {p}")
        with p.open(newline="") as f:
            r = csv.DictReader(f)
            need = {"sample_name", "folder", "label"}
            if not need.issubset(r.fieldnames or []):
                raise SystemExit(f"[ERRORE] {p}: colonne attese {sorted(need)}, "
                                 f"trovate {r.fieldnames}")
            rows[s] = list(r)
    return rows


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _existing_parent(p: Path) -> Path:
    p = p.resolve()
    while not p.exists():
        p = p.parent
    return p


# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-root", type=Path, default=DEFAULT_SRC,
                    help="split a 10 bande (CSV + ActiveFire_PRE/POST), default %(default)s")
    ap.add_argument("--dst-root", type=Path, default=DEFAULT_DST,
                    help="dove scrivere la versione a 3 bande, default %(default)s")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--compress", action="store_true",
                    help="TIFF compressi zlib (senza perdita): meno spazio, scrittura piu' lenta")
    ap.add_argument("--overwrite", action="store_true",
                    help="riscrive anche i .tif gia' presenti (default: li salta)")
    ap.add_argument("--verify", type=int, default=50,
                    help="quanti file ricontrollare alla fine contro la sorgente (0 = nessuno)")
    ap.add_argument("--dry-run", action="store_true",
                    help="fa solo i controlli (CSV, primo tile, spazio) e non scrive niente")
    ap.add_argument("--force", action="store_true",
                    help="parte anche se lo spazio libero stimato non basta")
    args = ap.parse_args()

    src_root, dst_root = args.src_root, args.dst_root
    if src_root.resolve() == dst_root.resolve():
        raise SystemExit("[ERRORE] --dst-root deve essere diverso da --src-root")
    idx = tuple(SRC_BANDS.index(b) for b in KEEP_BANDS)          # (6, 5, 4)
    n_src = len(SRC_BANDS)

    print(f"[INFO] sorgente : {src_root}")
    print(f"[INFO] output   : {dst_root}")
    print(f"[INFO] bande    : {', '.join(f'{b} (idx {i})' for b, i in zip(KEEP_BANDS, idx))}"
          f"  = ordine di ActiveFire_baby "
          f"[{', '.join(BABY_NAMES[b] for b in KEEP_BANDS)}]")

    # --- 1) elenco dei file dai CSV -----------------------------------------
    rows = read_split_rows(src_root, args.splits)
    jobs: dict[tuple[str, str], tuple[Path, Path]] = {}
    for s in args.splits:
        n_pre = sum(1 for r in rows[s] if r["folder"].upper().endswith("PRE"))
        n_anom = sum(1 for r in rows[s] if str(r["label"]) == "1")
        print(f"[INFO] {s:5s}: {len(rows[s])} righe ({n_pre} pre, "
              f"{len(rows[s]) - n_pre} post, di cui {n_anom} anomale)")
        for r in rows[s]:
            k = (r["folder"], r["sample_name"])
            jobs[k] = (src_root / r["folder"] / f"{r['sample_name']}.tif",
                       dst_root / r["folder"] / f"{r['sample_name']}.tif")

    missing = [src for src, _ in jobs.values() if not src.is_file()]
    if missing:
        print(f"[WARN] {len(missing)} file sorgente mancanti (nella copia mancheranno "
              f"anche loro, come nell'originale). Primi:")
        for p in missing[:10]:
            print(f"         {p}")
    todo = [(s, d) for s, d in jobs.values() if s.is_file()]
    if not todo:
        raise SystemExit("[ERRORE] nessun file sorgente trovato: controlla --src-root")

    # --- 2) primo tile: layout, dtype, bande --------------------------------
    first_src = todo[0][0]
    raw = np.asarray(tifffile.imread(str(first_src)))
    chw = to_chw(raw, n_src)
    sel = chw[list(idx)]
    print(f"[CHECK] {first_src.name}: su disco {raw.shape} {raw.dtype} -> (C,H,W) {chw.shape}")
    for b, i, band in zip(KEEP_BANDS, idx, sel):
        print(f"          {b:>3} (idx {i}): min={band.min()} max={band.max()} "
              f"mean={band.astype(np.float64).mean():.1f}")
    if not np.issubdtype(raw.dtype, np.integer):
        print(f"[WARN] dtype {raw.dtype}: mi aspettavo DN interi (uint16). Copio comunque "
              f"i valori cosi' come sono.")

    # --- 3) spazio su disco --------------------------------------------------
    pending = [(s, d) for s, d in todo if args.overwrite or not d.exists()]
    per_file = sel.nbytes + 4096
    need = per_file * len(pending)
    free = shutil.disk_usage(_existing_parent(dst_root)).free
    print(f"[INFO] da scrivere: {len(pending)} file (gia' presenti: {len(todo) - len(pending)}) "
          f"-> ~{_fmt_bytes(need)} non compressi; liberi: {_fmt_bytes(free)}")
    if need > free * 0.95:
        msg = ("lo spazio libero stimato non basta: usa --compress, --splits, un altro "
               "--dst-root oppure --force")
        if args.force or args.compress or args.dry_run:
            print(f"[WARN] {msg}")
        else:
            raise SystemExit(f"[ERRORE] {msg}")

    if args.dry_run:
        print("[DRY-RUN] controlli finiti, non ho scritto niente.")
        return

    # --- 4) conversione ------------------------------------------------------
    for folder in {k[0] for k in jobs}:
        (dst_root / folder).mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "skip": 0}
    errors: list[tuple[Path, str]] = []
    t0 = last = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(convert_one, s, d, idx, n_src, args.compress, args.overwrite): s
                for s, d in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:  # noqa: BLE001
                errors.append((futs[fut], f"{type(e).__name__}: {e}"))
            now = time.time()
            if now - last > 30 or i == len(futs):
                last = now
                rate = i / max(now - t0, 1e-6)
                eta = (len(futs) - i) / max(rate, 1e-6)
                print(f"  {i}/{len(futs)}  ({rate:.0f} file/s, mancano ~{eta / 60:.1f} min)",
                      flush=True)
    print(f"[INFO] scritti {counts['ok']}, gia' presenti {counts['skip']}, errori {len(errors)}")
    for p, e in errors[:10]:
        print(f"  [ERRORE] {p}: {e}")

    # --- 5) CSV (identici) + provenienza --------------------------------------
    for s in args.splits:
        a, b = src_root / CSV_NAME.format(s), dst_root / CSV_NAME.format(s)
        shutil.copyfile(a, b)
        if not filecmp.cmp(a, b, shallow=False):
            raise SystemExit(f"[ERRORE] copia di {a.name} non identica")
    if (src_root / "split_summary.txt").is_file():
        shutil.copyfile(src_root / "split_summary.txt", dst_root / "split_summary.txt")

    info_path = dst_root / INFO_NAME
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    done_splits = sorted(set(info.get("splits", [])) | set(args.splits),
                         key=SPLITS.index)
    info.update({
        "source_root": str(src_root),
        "source_bands": list(SRC_BANDS),
        "kept_bands": list(KEEP_BANDS),
        "kept_indices": list(idx),
        "activefire_baby_equivalent": [BABY_NAMES[b] for b in KEEP_BANDS],
        "dtype": str(sel.dtype),
        "layout": "CHW (3, H, W)",
        "compressed": bool(args.compress),
        "splits": done_splits,
        "updated": dt.datetime.now().isoformat(timespec="seconds"),
    })
    info_path.write_text(json.dumps(info, indent=2) + "\n")

    # --- 6) verifica a campione ------------------------------------------------
    written = [(s, d) for s, d in todo if d.is_file()]
    sample = random.Random(0).sample(written, min(args.verify, len(written)))
    bad = 0
    for s, d in sample:
        ref = read_chw(s, n_src)[list(idx)]
        out = np.asarray(tifffile.imread(str(d)))
        if out.shape != ref.shape or out.dtype != ref.dtype or not np.array_equal(out, ref):
            bad += 1
            print(f"  [VERIFICA FALLITA] {d}: shape {out.shape} {out.dtype}, "
                  f"attesa {ref.shape} {ref.dtype}")
    if sample:
        print(f"[VERIFICA] {len(sample) - bad}/{len(sample)} file identici alle bande "
              f"{list(idx)} della sorgente")

    n_missing_out = len(todo) - len(written)
    print(f"\n[FATTO] {dst_root}: {len(written)} tile a 3 bande "
          f"(mancanti nella sorgente: {len(missing)}, non scritti per errore: {n_missing_out})")
    if errors or bad or n_missing_out:
        raise SystemExit("[ATTENZIONE] ci sono errori: rilancia lo stesso comando "
                         "(riprende da dove si era fermato)")


if __name__ == "__main__":
    main()

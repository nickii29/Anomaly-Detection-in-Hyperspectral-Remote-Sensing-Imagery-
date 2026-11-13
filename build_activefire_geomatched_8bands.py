#!/usr/bin/env python3
"""
build_activefire_geomatched_8bands.py
=====================================

Crea "ActiveFire geomatched a 8 bande": LO STESSO dataset di
new_split_activefire_baby (stessi sample, stesso split train/val/test, stesse
etichette, stesse acquisizioni PRE, stessa scala DN/65535), ma con le 8 bande
Landsat-8 non termiche invece di 3. Cambiano SOLO le bande.

DA DOVE VENGONO I PIXEL
  POST  patch dell'Active Fire originale (check_geomatched_vs_activefire.py:
        3157/3157 identici bit a bit sulle 3 bande del geomatched).
  PRE   riscaricati da Google Earth Engine: per ogni sample l'acquisizione
        ESATTA scelta da GMATICS (pre_acq_id del manifest, Landsat-8
        Collection 2 Livello-1, T1 o T2), sulla griglia del patch Active Fire.

BANDE, nell'ordine su disco
    idx  0   1   2   3   4   5   6   7
         B1  B2  B3  B4  B5  B6  B7  B9
  = le prime 8 bande dei .tif di Active Fire, cioe' lo stesso ordine del
  dataset grande senza termiche (wavelengths_landsat8_no_thermal.npy,
  keep_first_n_bands=8). I canali 6, 5, 4 (B7, B6, B5) sono IDENTICI bit a bit
  ai canali 0, 1, 2 del geomatched a 3 bande ([B12, B11, B8A] nei nomi S2
  della pipeline AI4SEC).

SCALA
  float32 = DN / 65535, calcolato come GMATICS (float64 / 65535 -> float32):
  riproduce esattamente i valori del geomatched. NON e' riflettanza.

COSA RESTA UGUALE
  - images_{train,val,test}_semisupervised.csv sono copiati IDENTICI da
    new_split_activefire_baby: stessi sample_name, stesse cartelle
    (ActiveFire_baby_PRE / ActiveFire_baby_POST), stesse label. Per usare il
    dataset a 8 bande basta cambiare la cartella dei dati.
  - le maschere pixel-level non cambiano: restano quelle di
    /data/datasets/ActiveFire_baby (manifest.csv + .bin), che gli script di
    segmentazione leggono gia'.

VERIFICA, su OGNI tile
  I canali B7, B6, B5 del tile a 8 bande devono coincidere bit a bit con il
  tile del geomatched.
  - POST: se non coincide il tile non viene scritto (non deve succedere: il
    controllo [2] e' passato su tutti).
  - PRE: si scarica un margine di --margin pixel per lato e si cerca la
    posizione in cui le 3 bande coincidono: se la griglia di GMATICS fosse
    spostata di un pixel, la si ritrova. Esito di ogni PRE in pre_log.csv:
        identico   coincide nella posizione nominale
        spostato   coincide, ma spostato di (dy, dx) pixel: ritagliato li'
        diverso    non coincide in nessuna posizione: scritto nella posizione
                   con errore minimo e segnalato (con --strict non si scrive)
        errore     download fallito: rilancia lo script, riprende da li'

OUTPUT (in --dst-root)
    ActiveFire_baby_POST/<sample_key>_post.tif   (8, 256, 256) float32
    ActiveFire_baby_PRE/<sample_key>_pre.tif     (8, 256, 256) float32
    images_<split>_semisupervised.csv            copia identica
    split_summary.txt, manifest.csv              copie (provenienza)
    pre_log.csv                                  esito di ogni PRE
    bands_8b.json                                provenienza e conteggi

I .tif sono scritti con tifffile, channel-first (8, H, W), una pagina con 8
campioni planari: i dataloader (tifffile.imread) li leggono gia' cosi'.

Lo script e' RIPETIBILE: salta i .tif gia' scritti (scrittura atomica: file
.part rinominato alla fine) e rifa' solo quello che manca o e' fallito.

PREREQUISITI: tifffile, rasterio, earthengine-api, requests (come per
download_landsat_pre.py) e lo stesso progetto Earth Engine.

USO (sul server, dentro tmux: il download dei PRE richiede un po' di tempo)
    python3 build_activefire_geomatched_8bands.py --dry-run --gee-project PROGETTO
    python3 build_activefire_geomatched_8bands.py --gee-project PROGETTO
    python3 build_activefire_geomatched_8bands.py --gee-project PROGETTO --splits test
    python3 build_activefire_geomatched_8bands.py --no-pre        # solo i POST, niente rete
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import filecmp
import io
import json
import logging
import os
import random
import shutil
import sys
import time
import warnings
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

try:
    import tifffile
except ImportError:
    sys.exit("[ERRORE] manca tifffile: attiva l'ambiente giusto (es. conda activate hyperfree)")
try:
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
except ImportError:
    rasterio = None
    MemoryFile = None

logging.getLogger("tifffile").setLevel(logging.ERROR)
logging.getLogger("rasterio").setLevel(logging.ERROR)

DEFAULT_MANIFEST = Path("/data/datasets/ActiveFire_baby/manifest.csv")
DEFAULT_GEO = Path("/data/datasets/ndepalma/new_split_activefire_baby")
DEFAULT_AF = Path("/data/datasets/ActiveFire")
DEFAULT_AF_INDEX = Path("/data/datasets/ndepalma/check_geomatched/indice_af.csv")
DEFAULT_DST = Path("/data/datasets/ndepalma/new_split_activefire_geomatched_8b")

TILE = 256
AF_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11")  # .tif Active Fire
BANDS_8 = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9")                 # output
GEO_BANDS = ("B7", "B6", "B5")                                              # geomatched
IDX_AF_TO_8 = tuple(AF_BANDS.index(b) for b in BANDS_8)                     # (0, ..., 7)
IDX_GEO_IN_8 = tuple(BANDS_8.index(b) for b in GEO_BANDS)                   # (6, 5, 4)
CONTINENTS = ("Africa", "Asia", "Europe", "North_America", "Oceania", "South_America")
SPLITS = ("train", "val", "test")
CSV_NAME = "images_{}_semisupervised.csv"
POST_DIR, PRE_DIR = "ActiveFire_baby_POST", "ActiveFire_baby_PRE"
LOG_COLS = ["sample_key", "split", "pre_slot", "pre_acq_id", "status", "dy", "dx",
            "frac_uguali", "mae_dn", "errore", "quando"]


# -----------------------------------------------------------------------------
# lettura / scrittura
# -----------------------------------------------------------------------------
def to_chw(a, n_bands: int) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 3:
        raise ValueError(f"attese 3 dimensioni, trovata shape {a.shape}")
    if a.shape[0] == n_bands:
        return a
    if a.shape[-1] == n_bands:
        return np.moveaxis(a, -1, 0)
    raise ValueError(f"nessun asse con {n_bands} bande nella shape {a.shape}")


def dn_to_geo(dn: np.ndarray) -> np.ndarray:
    """DN -> scala del geomatched (stessa formula di GMATICS, verificata bit a bit)."""
    return (np.asarray(dn).astype(np.float64) / 65535.0).astype(np.float32)


def geo_to_dn(x: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(x, dtype=np.float64) * 65535.0).astype(np.int64)


def read_geo(path: Path) -> np.ndarray:
    a = to_chw(tifffile.imread(str(path)), 3).astype(np.float32, copy=False)
    if a.shape != (3, TILE, TILE):
        raise ValueError(f"{path.name}: shape {a.shape}, attesa (3, {TILE}, {TILE})")
    return a


def write_tif(path: Path, arr: np.ndarray, compress: bool) -> None:
    """(8, H, W) -> una pagina TIFF con 8 campioni planari, scrittura atomica."""
    tmp = path.with_name(path.name + ".part")
    kw = dict(photometric="minisblack", planarconfig="separate")
    if compress:
        try:
            tifffile.imwrite(str(tmp), arr, compression="zlib", **kw)
        except TypeError:          # tifffile vecchio (< 2021)
            tifffile.imwrite(str(tmp), arr, compress=6, **kw)
    else:
        tifffile.imwrite(str(tmp), arr, **kw)
    os.replace(tmp, path)


# -----------------------------------------------------------------------------
# indice dei patch Active Fire
# -----------------------------------------------------------------------------
def load_af_index(index_csv: Path | None, af_root: Path) -> dict[str, Path]:
    """sample_key -> .tif Active Fire. Usa indice_af.csv del controllo se c'e',
    altrimenti indicizza af_root/<continente>/."""
    idx: dict[str, Path] = {}
    if index_csv is not None and index_csv.is_file():
        with index_csv.open(newline="") as f:
            for r in csv.DictReader(f):
                if r.get("af_path"):
                    idx[r["sample_key"]] = Path(r["af_path"])
        print(f"[INFO] indice Active Fire da {index_csv}: {len(idx)} patch")
        return idx
    print(f"[INFO] indicizzo Active Fire in {af_root} (nessun indice_af.csv) ...")
    for c in CONTINENTS:
        d = af_root / c
        if d.is_dir():
            for p in d.rglob("*.tif"):
                parts = p.stem.split("_")
                if len(parts) == 8 and parts[0].startswith("LC0") and parts[-1].startswith("p"):
                    idx.setdefault(p.stem, p)
    print(f"[INFO] {len(idx)} patch indicizzati")
    return idx


# -----------------------------------------------------------------------------
# POST
# -----------------------------------------------------------------------------
def build_post(af_path: Path, geo_tif: Path, dst: Path | None, compress: bool) -> str:
    """dst=None -> solo prova (dry-run), non scrive."""
    af = to_chw(tifffile.imread(str(af_path)), len(AF_BANDS))
    if af.shape != (len(AF_BANDS), TILE, TILE):
        raise ValueError(f"{af_path.name}: shape {af.shape}")
    out = np.ascontiguousarray(dn_to_geo(af[list(IDX_AF_TO_8)]))
    if not np.array_equal(out[list(IDX_GEO_IN_8)], read_geo(geo_tif)):
        return "diverso"
    if dst is not None:
        write_tif(dst, out, compress)
    return "ok"


# -----------------------------------------------------------------------------
# PRE da Earth Engine
# -----------------------------------------------------------------------------
def gee_image_id(pre_acq_id: str) -> str:
    """'LC08_L1TP_181063_20200622_20200823_02_T1' -> 'LANDSAT/LC08/C02/T1/LC08_181063_20200622'."""
    p = pre_acq_id.split("_")
    if len(p) != 7 or p[5] != "02" or p[6] not in ("T1", "T2"):
        raise ValueError(f"pre_acq_id inatteso: {pre_acq_id}")
    return f"LANDSAT/LC08/C02/{p[6]}/{p[0]}_{p[2]}_{p[3]}"


def read_geotiff_bytes(content: bytes) -> np.ndarray:
    if content[:2] == b"PK":                         # zip con un tif per banda
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".tif")]
            if len(names) == 1:
                content = z.read(names[0])
            else:
                def band_pos(n):
                    for i, b in enumerate(BANDS_8):
                        if f".{b}." in n:
                            return i
                    return 99
                names.sort(key=band_pos)
                return np.stack([np.squeeze(tifffile.imread(io.BytesIO(z.read(n))))
                                 for n in names])
    with MemoryFile(content) as mf, mf.open() as ds:
        return ds.read()


def find_alignment(big: np.ndarray, ref_dn: np.ndarray, margin: int):
    """big: (8, T+2m, T+2m) DN scaricato con margine; ref_dn: (3, T, T) DN del
    geomatched. Cerca la finestra (oy, ox) in cui B7, B6, B5 coincidono.
    Ritorna (oy, ox, esatto, frazione_uguali, errore_medio_DN)."""
    g = big[list(IDX_GEO_IN_8)].astype(np.int64)
    nominal = (margin, margin)
    stats = {}
    for oy in range(2 * margin + 1):
        for ox in range(2 * margin + 1):
            w = g[:, oy:oy + TILE, ox:ox + TILE]
            eq = (w == ref_dn)
            stats[(oy, ox)] = (bool(eq.all()), float(eq.mean()),
                               float(np.abs(w - ref_dn).mean()))
    exact = [k for k, v in stats.items() if v[0]]
    if exact:
        k = min(exact, key=lambda s: abs(s[0] - nominal[0]) + abs(s[1] - nominal[1]))
    else:
        k = min(stats, key=lambda s: (stats[s][2], -stats[s][1]))
    return k[0], k[1], stats[k][0], stats[k][1], stats[k][2]


def is_not_found(e: Exception) -> bool:
    msg = str(e).lower()
    return "not found" in msg or "does not exist" in msg


def with_retries(fn, tries: int = 5, base: float = 3.0):
    """Riprova con attesa crescente (quote di Earth Engine, rete). Un'immagine
    inesistente non si riprova."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1 or is_not_found(e):
                raise
            time.sleep(base * (2 ** attempt) + random.random())


def build_pre(row: dict, af_path: Path, geo_tif: Path, dst: Path | None, ee, requests,
              margin: int, compress: bool, strict: bool) -> dict:
    """Scarica il PRE a 8 bande, lo allinea sul geomatched e lo scrive.
    dst=None -> solo prova (dry-run)."""
    res = {"sample_key": row["sample_key"], "split": row["split"],
           "pre_slot": row["pre_slot"], "pre_acq_id": row["pre_acq_id"]}
    with rasterio.open(af_path) as src:
        epsg = src.crs.to_epsg() if src.crs else None
        tr = src.transform
    if epsg is None:
        raise RuntimeError(f"{af_path.name}: nessun CRS EPSG")
    if tr.b != 0 or tr.d != 0:
        raise RuntimeError(f"{af_path.name}: griglia ruotata, non gestita")
    # griglia del patch AF allargata di `margin` pixel per lato
    size = TILE + 2 * margin
    x0, y0 = tr.c - margin * tr.a, tr.f - margin * tr.e        # angolo in alto a sinistra
    transform = [tr.a, 0.0, x0, 0.0, tr.e, y0]
    img = ee.Image(gee_image_id(row["pre_acq_id"])).select(list(BANDS_8))
    base = {"bands": list(BANDS_8), "crs": f"EPSG:{epsg}",
            "dimensions": f"{size}x{size}", "format": "GEO_TIFF"}

    def _url():
        try:
            return img.getDownloadURL({**base, "crs_transform": transform})
        except Exception as e:  # noqa: BLE001
            if is_not_found(e):
                raise
            # ripiego come download_landsat_pre.py: regione + dimensioni, stessa griglia
            x1, y1 = x0 + size * tr.a, y0 + size * tr.e
            region = ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                           proj=f"EPSG:{epsg}", geodesic=False)
            return img.getDownloadURL({**base, "region": region})
    url = with_retries(_url)

    def _get():
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        return r.content
    big = read_geotiff_bytes(with_retries(_get))
    if big.shape != (len(BANDS_8), size, size):
        raise RuntimeError(f"scaricato {big.shape}, atteso ({len(BANDS_8)}, {size}, {size})")

    geo = read_geo(geo_tif)
    oy, ox, exact, frac, mae = find_alignment(big, geo_to_dn(geo), margin)
    out = np.ascontiguousarray(dn_to_geo(big[:, oy:oy + TILE, ox:ox + TILE]))
    exact = exact and np.array_equal(out[list(IDX_GEO_IN_8)], geo)
    res.update(dy=oy - margin, dx=ox - margin, frac_uguali=round(frac, 6),
               mae_dn=round(mae, 2))
    if exact:
        res["status"] = "identico" if (oy, ox) == (margin, margin) else "spostato"
    else:
        res["status"] = "diverso"
    if dst is not None and (exact or not strict):
        write_tif(dst, out, compress)
    return res


# -----------------------------------------------------------------------------
# split e log
# -----------------------------------------------------------------------------
def read_jobs(geo_root: Path, splits) -> tuple[list[dict], dict[str, list]]:
    """Righe dei CSV di new_split_activefire_baby: la lista ufficiale dei tile."""
    jobs, rows_by_split = [], {}
    for s in splits:
        p = geo_root / CSV_NAME.format(s)
        if not p.is_file():
            sys.exit(f"[ERRORE] manca {p}")
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows_by_split[s] = rows
        for r in rows:
            name, folder = r["sample_name"], r["folder"]
            if folder == POST_DIR and name.endswith("_post"):
                kind, sk = "post", name[: -len("_post")]
            elif folder == PRE_DIR and name.endswith("_pre"):
                kind, sk = "pre", name[: -len("_pre")]
            else:
                sys.exit(f"[ERRORE] riga inattesa in {p.name}: {r}")
            jobs.append({"split": s, "kind": kind, "sample_key": sk, "sample_name": name,
                         "folder": folder})
    return jobs, rows_by_split


def load_log(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(newline="") as f:
        return {r["sample_key"]: r for r in csv.DictReader(f)}


def save_log(path: Path, log: dict[str, dict]) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(log):
            w.writerow(log[k])
    os.replace(tmp, path)


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def existing_parent(p: Path) -> Path:
    p = p.resolve()
    while not p.exists():
        p = p.parent
    return p


# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                    help="manifest.csv di ActiveFire_baby (pre_acq_id), default %(default)s")
    ap.add_argument("--geo-root", type=Path, default=DEFAULT_GEO,
                    help="geomatched a 3 bande (CSV + tif), default %(default)s")
    ap.add_argument("--af-root", type=Path, default=DEFAULT_AF,
                    help="Active Fire originale, default %(default)s")
    ap.add_argument("--af-index", type=Path, default=DEFAULT_AF_INDEX,
                    help="indice_af.csv del controllo (se manca si indicizza --af-root)")
    ap.add_argument("--dst-root", type=Path, default=DEFAULT_DST,
                    help="dove scrivere il dataset a 8 bande, default %(default)s")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--gee-project", default=None, help="progetto Earth Engine (per i PRE)")
    ap.add_argument("--no-pre", action="store_true", help="fa solo i POST (niente rete)")
    ap.add_argument("--workers", type=int, default=8, help="thread per i POST")
    ap.add_argument("--gee-workers", type=int, default=4, help="download PRE in parallelo")
    ap.add_argument("--margin", type=int, default=2,
                    help="pixel di margine per cercare l'allineamento dei PRE")
    ap.add_argument("--strict", action="store_true",
                    help="non scrive i PRE che non coincidono con il geomatched")
    ap.add_argument("--compress", action="store_true", help="TIFF zlib (senza perdita)")
    ap.add_argument("--overwrite", action="store_true", help="riscrive anche i tif gia' fatti")
    ap.add_argument("--verify", type=int, default=50,
                    help="tile da ricontrollare alla fine (0 = nessuno)")
    ap.add_argument("--dry-run", action="store_true",
                    help="solo controlli + un POST e alcuni PRE di prova, non scrive niente")
    ap.add_argument("--dry-run-n", type=int, default=5,
                    help="quanti PRE di prova scaricare con --dry-run (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="parte anche se lo spazio non basta")
    args = ap.parse_args()

    dst = args.dst_root
    if dst.resolve() == args.geo_root.resolve():
        sys.exit("[ERRORE] --dst-root deve essere diverso da --geo-root")
    do_pre = not args.no_pre

    # --- 1) lista dei tile, manifest, indice AF --------------------------------
    jobs, _ = read_jobs(args.geo_root, args.splits)
    with args.manifest.open(newline="", encoding="utf-8") as f:
        man = {r["sample_key"]: r for r in csv.DictReader(f)}
    post_jobs = [j for j in jobs if j["kind"] == "post"]
    pre_jobs = [j for j in jobs if j["kind"] == "pre"]
    for s in args.splits:
        print(f"[INFO] {s:5s}: {sum(j['split'] == s for j in post_jobs)} POST, "
              f"{sum(j['split'] == s for j in pre_jobs)} PRE")
    bad = [j["sample_key"] for j in jobs if j["sample_key"] not in man]
    if bad:
        sys.exit(f"[ERRORE] {len(bad)} sample dei CSV non sono nel manifest (es. {bad[0]})")
    bad = [j["sample_key"] for j in pre_jobs if man[j["sample_key"]].get("has_pre") != "1"
           or not man[j["sample_key"]].get("pre_acq_id")]
    if bad:
        sys.exit(f"[ERRORE] {len(bad)} PRE senza pre_acq_id nel manifest (es. {bad[0]})")

    af_index = load_af_index(args.af_index, args.af_root)
    miss = sorted({j["sample_key"] for j in jobs if j["sample_key"] not in af_index})
    if miss:
        sys.exit(f"[ERRORE] {len(miss)} sample senza patch Active Fire (es. {miss[0]}): "
                 f"rilancia check_geomatched_vs_activefire.py o passa --af-root")
    miss = [j for j in jobs if not (args.geo_root / j["folder"] / f"{j['sample_name']}.tif").is_file()]
    if miss:
        sys.exit(f"[ERRORE] {len(miss)} tif del geomatched mancanti (es. {miss[0]['sample_name']})")

    def geo_tif(j):
        return args.geo_root / j["folder"] / f"{j['sample_name']}.tif"

    def out_tif(j):
        return dst / j["folder"] / f"{j['sample_name']}.tif"

    # --- 2) Earth Engine ------------------------------------------------------
    ee = requests = None
    if do_pre and pre_jobs:
        if not args.gee_project:
            sys.exit("[ERRORE] per i PRE serve --gee-project (oppure --no-pre per i soli POST)")
        if rasterio is None:
            sys.exit("[ERRORE] per i PRE serve rasterio (georeferenziazione dei patch AF)")
        try:
            import ee as _ee
            import requests as _requests
        except ImportError:
            sys.exit("[ERRORE] manca earthengine-api o requests: "
                     "pip install --user earthengine-api requests")
        ee, requests = _ee, _requests
        ee.Initialize(project=args.gee_project)
        print(f"[INFO] Earth Engine inizializzato (progetto {args.gee_project})")

    # --- 3) prova su un POST e un PRE -----------------------------------------
    j0 = post_jobs[0]
    st = build_post(af_index[j0["sample_key"]], geo_tif(j0), None, False)
    print(f"[CHECK] POST di prova {j0['sample_name']}: {st}")
    if st != "ok":
        sys.exit("[ERRORE] il POST di prova non coincide con il geomatched: fermati")
    if ee is not None:
        # dry-run: qualche PRE a caso per farsi un'idea; run vero: uno solo
        n_try = min(args.dry_run_n if args.dry_run else 1, len(pre_jobs))
        tries = random.Random(0).sample(pre_jobs, n_try)
        for jp in tries:
            try:
                r = build_pre({**man[jp["sample_key"]], "split": jp["split"]},
                              af_index[jp["sample_key"]], geo_tif(jp), None, ee, requests,
                              args.margin, False, args.strict)
                print(f"[CHECK] PRE di prova {jp['sample_name']} ({r['pre_acq_id']}): "
                      f"{r['status']} (spostamento {r['dy']},{r['dx']}, "
                      f"pixel uguali {r['frac_uguali']}, errore medio {r['mae_dn']} DN)")
            except Exception as e:  # noqa: BLE001
                print(f"[CHECK] PRE di prova {jp['sample_name']}: ERRORE {type(e).__name__}: {e}")

    # --- 4) spazio su disco ----------------------------------------------------
    todo_post = [j for j in post_jobs if args.overwrite or not out_tif(j).exists()]
    todo_pre = [j for j in pre_jobs if args.overwrite or not out_tif(j).exists()] if do_pre else []
    per_file = len(BANDS_8) * TILE * TILE * 4 + 4096
    need = per_file * (len(todo_post) + len(todo_pre))
    free = shutil.disk_usage(existing_parent(dst)).free
    print(f"[INFO] da scrivere: {len(todo_post)} POST, {len(todo_pre)} PRE "
          f"-> ~{fmt_bytes(need)} non compressi; liberi: {fmt_bytes(free)}")
    if need > free * 0.95 and not (args.force or args.compress or args.dry_run):
        sys.exit("[ERRORE] spazio insufficiente: usa --compress, --splits, un altro "
                 "--dst-root oppure --force")
    if args.dry_run:
        print("[DRY-RUN] controlli finiti, non ho scritto niente.")
        return

    for folder in (POST_DIR, PRE_DIR):
        (dst / folder).mkdir(parents=True, exist_ok=True)

    # --- 5) POST ----------------------------------------------------------------
    post_count = Counter(skip=len(post_jobs) - len(todo_post))
    post_err = []
    t0 = last = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(build_post, af_index[j["sample_key"]], geo_tif(j), out_tif(j),
                          args.compress): j for j in todo_post}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                st = fut.result()
                post_count[st] += 1
                if st != "ok":
                    post_err.append((j["sample_name"], st))
            except Exception as e:  # noqa: BLE001
                post_count["errore"] += 1
                post_err.append((j["sample_name"], f"{type(e).__name__}: {e}"))
            if time.time() - last > 30 or i == len(futs):
                last = time.time()
                print(f"  POST {i}/{len(futs)} ({i / max(last - t0, 1e-6):.0f} tile/s)", flush=True)
    print(f"[INFO] POST: {dict(post_count)}")
    for name, e in post_err[:10]:
        print(f"  [ERRORE POST] {name}: {e}")

    # --- 6) PRE -----------------------------------------------------------------
    log_path = dst / "pre_log.csv"
    log = load_log(log_path)
    if todo_pre:
        print(f"[INFO] scarico {len(todo_pre)} PRE da Earth Engine "
              f"({args.gee_workers} in parallelo) ...", flush=True)
        t0 = last = time.time()

        def one(j):
            row = {**man[j["sample_key"]], "split": j["split"]}
            try:
                return build_pre(row, af_index[j["sample_key"]], geo_tif(j), out_tif(j),
                                 ee, requests, args.margin, args.compress, args.strict)
            except Exception as e:  # noqa: BLE001
                return {"sample_key": j["sample_key"], "split": j["split"],
                        "pre_slot": row["pre_slot"], "pre_acq_id": row["pre_acq_id"],
                        "status": "errore", "errore": f"{type(e).__name__}: {e}"[:300]}

        with ThreadPoolExecutor(max_workers=max(1, args.gee_workers)) as ex:
            futs = [ex.submit(one, j) for j in todo_pre]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                r["quando"] = dt.datetime.now().isoformat(timespec="seconds")
                log[r["sample_key"]] = r
                if i % 100 == 0 or i == len(futs):
                    save_log(log_path, log)
                if time.time() - last > 30 or i == len(futs):
                    last = time.time()
                    rate = i / max(last - t0, 1e-6)
                    c = Counter(x["status"] for x in log.values())
                    print(f"  PRE {i}/{len(futs)}  ({rate * 60:.0f}/min, mancano "
                          f"~{(len(futs) - i) / max(rate, 1e-6) / 60:.0f} min)  {dict(c)}",
                          flush=True)
        save_log(log_path, log)

    # --- 7) CSV identici + provenienza ------------------------------------------
    for s in args.splits:
        a, b = args.geo_root / CSV_NAME.format(s), dst / CSV_NAME.format(s)
        shutil.copyfile(a, b)
        if not filecmp.cmp(a, b, shallow=False):
            sys.exit(f"[ERRORE] copia di {a.name} non identica")
    for extra in (args.geo_root / "split_summary.txt", args.manifest):
        if extra.is_file():
            shutil.copyfile(extra, dst / extra.name)

    pre_status = Counter(log[j["sample_key"]]["status"] for j in pre_jobs
                         if j["sample_key"] in log) if do_pre else Counter()
    info_path = dst / "bands_8b.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    info.update({
        "descrizione": "ActiveFire geomatched (ActiveFire_baby) a 8 bande: stessi sample, "
                       "split, etichette e acquisizioni PRE del geomatched a 3 bande",
        "bands": list(BANDS_8),
        "geomatched_bands_in_8b": {b: BANDS_8.index(b) for b in GEO_BANDS},
        "scale": "float32 = DN / 65535 (float64 / 65535 -> float32), come il geomatched",
        "layout": "CHW (8, 256, 256)",
        "post_source": f"Active Fire originale ({args.af_root})",
        "pre_source": "Google Earth Engine LANDSAT/LC08/C02/{T1,T2}, pre_acq_id del manifest, "
                      "griglia del patch Active Fire, allineamento verificato su B7/B6/B5",
        "geo_root": str(args.geo_root),
        "manifest": str(args.manifest),
        "splits": sorted(set(info.get("splits", [])) | set(args.splits), key=SPLITS.index),
        "compressed": bool(args.compress),
        "post_status": dict(post_count),
        "pre_status": dict(pre_status),
        "updated": dt.datetime.now().isoformat(timespec="seconds"),
    })
    info_path.write_text(json.dumps(info, indent=2) + "\n")

    # --- 8) verifica a campione --------------------------------------------------
    written = [j for j in jobs if out_tif(j).is_file()]
    sample = random.Random(0).sample(written, min(args.verify, len(written)))
    bad_v = exempt = 0
    for j in sample:
        out = tifffile.imread(str(out_tif(j)))
        ok = (out.shape == (len(BANDS_8), TILE, TILE) and out.dtype == np.float32)
        known_diff = (j["kind"] == "pre"
                      and log.get(j["sample_key"], {}).get("status") == "diverso")
        exempt += int(known_diff)
        if ok and not known_diff:
            ok = np.array_equal(out[list(IDX_GEO_IN_8)], read_geo(geo_tif(j)))
        if not ok:
            bad_v += 1
            print(f"  [VERIFICA FALLITA] {out_tif(j)}: {out.shape} {out.dtype}")
    if sample:
        print(f"[VERIFICA] {len(sample) - bad_v}/{len(sample)} tile riletti: 8 bande, float32, "
              f"B7/B6/B5 identiche al geomatched"
              + (f" (esclusi {exempt} PRE gia' segnalati come 'diverso')" if exempt else ""))

    # --- 9) riepilogo --------------------------------------------------------------
    n_post = sum(out_tif(j).is_file() for j in post_jobs)
    n_pre = sum(out_tif(j).is_file() for j in pre_jobs)
    print(f"\n[RIEPILOGO] {dst}")
    print(f"  POST scritti: {n_post}/{len(post_jobs)}   {dict(post_count)}")
    if do_pre:
        print(f"  PRE  scritti: {n_pre}/{len(pre_jobs)}   {dict(pre_status)}")
        moved = Counter(f"({r.get('dy')}, {r.get('dx')})" for r in log.values()
                        if r.get("status") == "spostato")
        if moved:
            print(f"  PRE spostati, (dy, dx): numero -> {dict(moved)}")
        if pre_status.get("diverso"):
            print(f"  ATTENZIONE: {pre_status['diverso']} PRE non coincidono con il geomatched "
                  f"(dettagli in pre_log.csv)")
    else:
        print("  PRE: saltati (--no-pre)")
    incomplete = (n_post < len(post_jobs) or bad_v
                  or (do_pre and (n_pre < len(pre_jobs) or pre_status.get("errore"))))
    if incomplete:
        only_strict = (do_pre and args.strict and n_post == len(post_jobs) and not bad_v
                       and not pre_status.get("errore")
                       and n_pre + pre_status.get("diverso", 0) >= len(pre_jobs))
        if only_strict:
            sys.exit("[ATTENZIONE] mancano solo i PRE 'diverso', non scritti per --strict "
                     "(dettagli in pre_log.csv)")
        sys.exit("[ATTENZIONE] dataset incompleto: rilancia lo stesso comando "
                 "(riprende da dove si era fermato)")
    if do_pre:
        print("[FATTO] dataset completo")
    else:
        print("[FATTO] POST completi; i PRE non sono stati fatti (--no-pre)")


if __name__ == "__main__":
    main()

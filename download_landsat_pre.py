"""
download_landsat_pre.py
=======================

Per ogni patch del dataset Active Fire (Landsat-8, Livello-1), scarica UNA immagine
"pre-evento": la scena Landsat-8 Collection 2 Livello-1 piu' recente e con poche
nuvole ANTECEDENTE alla data dell'incendio, riproiettata sulla STESSA identica
griglia del patch (stesso CRS, stessa risoluzione 30 m, stesso allineamento pixel,
stessa dimensione 256x256).

Sorgente: Google Earth Engine, collezione 'LANDSAT/LC08/C02/T1' (DN grezzi, Livello-1,
lo stesso prodotto delle immagini dell'Active Fire). Il download avviene via
getDownloadURL (GeoTIFF diretto), leggero perche' ogni patch e' 256x256.

------------------------------------------------------------------------------------
PREREQUISITI (una tantum)
------------------------------------------------------------------------------------
1. Attiva l'ambiente conda che ha rasterio (nel tuo caso):
       source /data/datasets/ndepalma/miniconda3/bin/activate
       conda activate hyperfree

2. Installa le librerie Earth Engine (solo per il tuo utente, non serve l'admin):
       pip install --user earthengine-api requests

3. Registrati a Earth Engine (gratis, account Google) su:
       https://earthengine.google.com/  ->  "Get Started"
   e crea/associa un progetto Google Cloud (basta il piano gratuito).

4. Autenticati una volta sul server:
       earthengine authenticate --quiet
   (segui il link, incolla il codice). Poi metti l'ID del tuo progetto nel
   parametro --project qui sotto.

------------------------------------------------------------------------------------
USO
------------------------------------------------------------------------------------
Prima un piccolo campione per validare (consigliato):

    python download_landsat_pre.py \
        --input-dir  /data/datasets/ActiveFire/Asia_masks \
        --output-dir /data/datasets/ndepalma/ActiveFire_pre/Asia \
        --project    IL-TUO-PROGETTO-GEE \
        --limit 10

Poi, quando sei soddisfatta, togli --limit e lancia su tutto (magari un
continente alla volta). Lo script salta i patch gia' scaricati, quindi puoi
interromperlo e ripartire senza rifare il lavoro.

------------------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import rasterio  # gia' presente nell'ambiente hyperfree

try:
    import ee
    import requests
except ImportError:
    sys.exit("Manca earthengine-api o requests. Installa con:\n"
             "    pip install --user earthengine-api requests")


# Bande da scaricare. Default: le 10 bande ottiche + termiche di Landsat-8
# (si salta B8 pancromatica a 15 m). Cambiale se ti servono esattamente quelle
# usate dall'Active Fire.
DEFAULT_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"]


def parse_patch_name(stem: str) -> dict | None:
    """Estrae info dal nome file Active Fire.

    Es: 'LC08_L1TP_124033_20200826_20200826_01_RT_voting_p00087'
        -> sat=LC08, pathrow=124033 (path 124, row 33), data=2020-08-26,
           patch=p00087, method=voting
    Ritorna None se il nome non e' nel formato atteso.
    """
    parts = stem.split("_")
    if len(parts) < 8 or not parts[0].startswith("LC"):
        return None
    try:
        pathrow = parts[2]              # es. '124033'
        path = int(pathrow[:3])
        row = int(pathrow[3:])
        acq = parts[3]                  # 'YYYYMMDD' data acquisizione (= evento)
        event_date = f"{acq[:4]}-{acq[4:6]}-{acq[6:8]}"
        patch = parts[-1]              # 'p00087'
        method = parts[7]             # 'voting' / 'Murphy' / ...
    except (ValueError, IndexError):
        return None
    # chiave che identifica univocamente il patch a prescindere dal metodo di maschera:
    # LC08_L1TP_124033_20200826_20200826_01_RT_p00087
    key_stem = "_".join(parts[:7] + [patch])
    return {"path": path, "row": row, "event_date": event_date,
            "patch": patch, "method": method, "key_stem": key_stem}


def read_grid(tif_path: Path) -> dict:
    """Legge dal .tif la griglia target: CRS, bounds, dimensioni."""
    with rasterio.open(tif_path) as src:
        epsg = src.crs.to_epsg()
        if epsg is None:
            raise ValueError(f"{tif_path.name}: CRS non convertibile in EPSG")
        b = src.bounds
        return {"epsg": epsg,
                "bounds": [b.left, b.bottom, b.right, b.top],
                "width": src.width, "height": src.height}


def find_pre_image(info: dict, grid: dict, lookback_days: int,
                   max_cloud: float):
    """Ritorna (ee.Image, meta_dict) della migliore scena pre-evento, o (None, reason)."""
    event = ee.Date(info["event_date"])
    start = event.advance(-lookback_days, "day")

    # Stessa path/row del patch -> stessa impronta a terra: copertura piena garantita.
    coll = (ee.ImageCollection("LANDSAT/LC08/C02/T1")
            .filter(ee.Filter.eq("WRS_PATH", info["path"]))
            .filter(ee.Filter.eq("WRS_ROW", info["row"]))
            .filterDate(start, event))  # strettamente PRIMA dell'evento

    # 1) prova: nuvolosita' sotto soglia, poi la piu' recente
    clear = coll.filter(ee.Filter.lt("CLOUD_COVER", max_cloud)) \
                .sort("system:time_start", False)
    # 2) fallback: se nessuna sotto soglia, prendi comunque la meno nuvolosa
    fallback = coll.sort("CLOUD_COVER", True)

    chosen = ee.Image(ee.Algorithms.If(clear.size().gt(0),
                                       clear.first(), fallback.first()))

    # controllo esistenza + metadati in una sola chiamata
    try:
        meta = ee.Dictionary({
            "n": coll.size(),
            "id": chosen.get("system:index"),
            "date": chosen.get("DATE_ACQUIRED"),
            "cloud": chosen.get("CLOUD_COVER"),
        }).getInfo()
    except ee.EEException as err:
        return None, f"errore EE: {err}"

    if not meta or meta.get("n", 0) == 0 or meta.get("id") is None:
        return None, "nessuna scena pre-evento trovata"
    return chosen, meta


def download_image(image, grid: dict, bands: list[str], out_path: Path,
                   retries: int = 3) -> None:
    """Riproietta sulla griglia del patch e scarica il GeoTIFF."""
    region = ee.Geometry.Rectangle(grid["bounds"],
                                   proj=f"EPSG:{grid['epsg']}",
                                   geodesic=False)
    params = {
        "bands": bands,
        "region": region,
        "dimensions": f"{grid['width']}x{grid['height']}",  # 256x256 -> pixel 30 m
        "crs": f"EPSG:{grid['epsg']}",
        "format": "GEO_TIFF",
    }
    url = image.select(bands).getDownloadURL(params)
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            out_path.write_bytes(r.content)
            return
        except Exception as err:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True,
                    help="Cartella con i patch .tif dell'Active Fire (es. Asia_masks)")
    ap.add_argument("--output-dir", required=True,
                    help="Dove salvare le immagini pre")
    ap.add_argument("--project", required=True,
                    help="ID del tuo progetto Google Earth Engine")
    ap.add_argument("--bands", nargs="+", default=DEFAULT_BANDS,
                    help=f"Bande da scaricare (default: {DEFAULT_BANDS})")
    ap.add_argument("--lookback-days", type=int, default=365,
                    help="Quanti giorni indietro cercare (default 365)")
    ap.add_argument("--max-cloud", type=float, default=20.0,
                    help="Soglia nuvolosita' scena in %% (default 20)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Elabora solo i primi N patch (per test)")
    args = ap.parse_args()

    ee.Initialize(project=args.project)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    # Deduplica: lo stesso patch compare con piu' metodi di maschera (voting,
    # Murphy, ...) ma con geometria e data identiche -> scarica una volta sola.
    tifs = sorted(in_dir.glob("*.tif"))
    seen: dict[str, Path] = {}
    for t in tifs:
        info = parse_patch_name(t.stem)
        if info and info["key_stem"] not in seen:
            seen[info["key_stem"]] = t

    items = list(seen.items())
    if args.limit:
        items = items[:args.limit]

    print(f"{len(tifs)} file, {len(seen)} patch unici, elaboro {len(items)}")
    ok = skip = fail = 0

    for i, (key_stem, tif_path) in enumerate(items, 1):
        out_path = out_dir / f"{key_stem}_PRE.tif"
        if out_path.exists() and index.get(key_stem, {}).get("status") == "ok":
            skip += 1
            continue

        info = parse_patch_name(tif_path.stem)
        try:
            grid = read_grid(tif_path)
            image, meta = find_pre_image(info, grid, args.lookback_days,
                                         args.max_cloud)
            if image is None:
                index[key_stem] = {"status": "empty", "reason": meta}
                fail += 1
                print(f"  [{i}/{len(items)}] {key_stem}: {meta}")
            else:
                download_image(image, grid, args.bands, out_path)
                index[key_stem] = {"status": "ok",
                                   "event_date": info["event_date"],
                                   "pre_date": meta.get("date"),
                                   "cloud": meta.get("cloud"),
                                   "scene": meta.get("id")}
                ok += 1
                print(f"  [{i}/{len(items)}] {key_stem}: evento {info['event_date']} "
                      f"-> pre {meta.get('date')} (nuvole {meta.get('cloud')}%)")
        except Exception as err:  # noqa: BLE001 - un patch rotto non ferma il batch
            index[key_stem] = {"status": "error", "reason": str(err)[:200]}
            fail += 1
            print(f"  [{i}/{len(items)}] {key_stem}: ERRORE {type(err).__name__}: {err}")

        # salva l'indice a ogni passo (resume-safe)
        index_path.write_text(json.dumps(index, indent=1))
        time.sleep(0.3)  # gentile con le quote EE

    print(f"\nFatto. ok={ok}  saltati={skip}  falliti/vuoti={fail}")
    print(f"Immagini pre in: {out_dir}")
    print(f"Log dettagliato: {index_path}")


if __name__ == "__main__":
    main()
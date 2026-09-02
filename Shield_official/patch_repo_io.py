"""
Patch dell'I/O del repo Shield per NON usare gdal.
Modifica SOLO le funzioni di lettura/scrittura file in utils.py (imread/imsave),
sostituendole con versioni basate su tifffile/PIL. Il METODO Shield resta intatto.

Uso (una volta sola, dentro il repo clonato):
    python patch_repo_io.py --repo /home/ndepalma/Shield_repo

Cosa fa:
  1) neutralizza 'from osgeo import gdal' (cosi' il modulo si importa senza gdal)
  2) aggiunge in fondo a utils.py nuove imread/imsave (tifffile per .tif, PIL per .png)
     che sovrascrivono quelle vecchie basate su gdal.
"""
from __future__ import annotations
import argparse
from pathlib import Path

MARKER = "# === PATCH IO TIFFFILE ==="

OVERRIDE = '''

# === PATCH IO TIFFFILE ===
# imread/imsave senza gdal: .tif via tifffile, .png via PIL. Restituisce/scrive
# array channels-first [C,H,W] (come faceva gdal.ReadAsArray), o [H,W] se 1 banda.
import numpy as _np

def imread(path):
    p = str(path)
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        from PIL import Image as _Image
        a = _np.asarray(_Image.open(p))
        if a.ndim == 3:                      # [H,W,C] -> [C,H,W]
            a = a.transpose(2, 0, 1)
        return a
    import tifffile as _tiff
    a = _np.asarray(_tiff.imread(p))
    if a.ndim == 3 and a.shape[0] > a.shape[-1] and a.shape[-1] <= 16:
        a = a.transpose(2, 0, 1)             # [H,W,C] -> [C,H,W]
    return a

def imsave(img, path, dtype="uint8", no_data=None):
    import tifffile as _tiff
    a = _np.asarray(img)
    if dtype == "uint8":
        a = a.astype("uint8")
    elif dtype == "uint16":
        a = a.astype("uint16")
    else:
        a = a.astype("float32")
    _tiff.imwrite(str(path), a)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="cartella del repo Shield clonato")
    args = ap.parse_args()

    utils = Path(args.repo) / "utils.py"
    if not utils.exists():
        raise SystemExit(f"Non trovo {utils}")

    txt = utils.read_text()

    if MARKER in txt:
        print("[INFO] utils.py risulta gia' patchato, non faccio nulla.")
        return

    # 1) neutralizza l'import di gdal
    before = txt
    txt = txt.replace(
        "from osgeo import gdal",
        "gdal = None  # PATCH: gdal disabilitato (I/O via tifffile/PIL)"
    )
    if txt == before:
        print("[WARN] non ho trovato 'from osgeo import gdal' (forse import diverso). "
              "Controlla a mano l'import di gdal in utils.py.")

    # 2) aggiungi le override in fondo
    txt = txt.rstrip() + "\n" + OVERRIDE

    # backup + scrittura
    backup = utils.with_suffix(".py.bak")
    if not backup.exists():
        backup.write_text(before)
        print(f"[INFO] backup salvato in {backup}")
    utils.write_text(txt)
    print(f"[OK] utils.py patchato: imread/imsave ora usano tifffile/PIL, niente gdal.")


if __name__ == "__main__":
    main()

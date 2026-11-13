"""
generate_activefire_rgb.py

Genera immagini RGB (.png) dai tile ActiveFire (.tif raw, multibanda) per le
immagini PRE e POST del test set (di default TUTTE, non solo POST: servono
entrambe per il pannello "PRE/POST" dell'UMAP explorer), cosi'
`patchcore_localization_figures.py --dataset activefire` e
`umap_explorer_complete.py` possono mostrarle nel pannello RGB (esattamente
come `generate_floga_rgb.py` fa per FLOGA).

Sorgente dati e convenzioni (bande, cartelle, csv) riprese identiche da
Shield_official/prepare_tiles.py (dict ACTIVEFIRE, load_tif, rgb=(3,2,1),
n_bands=8) perche' e' gia' la logica testata per leggere questi raw .tif.

Il nome del PNG di output e' <sample_name_post>.png, cioe' esattamente lo
stesso "key" (image_name senza .pt) usato nei _patches.csv di PatchCore per
ActiveFire -> patchcore_localization_figures.py lo trova da solo passando
--rgb-dir RGB_OUT_DIR.

Uso (sul server, env con tifffile/Pillow/numpy/pandas):
    python EmbeddingProjector/generate_activefire_rgb.py
"""

import os
import csv
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIG (stessi valori di Shield_official/prepare_tiles.py -> ACTIVEFIRE)
# ============================================================
ACTIVEFIRE_ROOT = "/data/datasets/ndepalma/new_split_activefire"
ACTIVEFIRE_CSV  = "/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"
N_BANDS = 8
RGB_BANDS = (3, 2, 1)   # indici 0-based dentro alle prime N_BANDS bande (r, g, b)
P_LOW, P_HIGH = 2, 98

RGB_OUT_DIR = "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire"

# Se True genera RGB SOLO per le immagini POST con label=1 (anomale/bruciate).
# Di default False: genera per tutte le POST del test set (serve anche per le
# figure con esempi "sani" nello stesso pannello).
ONLY_ANOMALIES = False

os.makedirs(RGB_OUT_DIR, exist_ok=True)


def load_tif(p, n_bands):
    import tifffile
    a = np.asarray(tifffile.imread(p)).astype(np.float32)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[0] > a.shape[-1]:
        a = np.moveaxis(a, -1, 0)
    return a[:n_bands]


def write_rgb(img_chw, path, rgb_idx, p_low=P_LOW, p_high=P_HIGH):
    """img_chw: [C,H,W] float. Stessa logica di generate_floga_rgb.py:
    stretch per-canale sui soli pixel validi (non-nodata) cosi' le scene
    parziali non escono nere."""
    r, g, b = rgb_idx
    rgb = np.stack([img_chw[r], img_chw[g], img_chw[b]], axis=-1)  # [H,W,3]

    valid_mask = (rgb.sum(axis=2) != 0)
    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        ch = rgb[:, :, c]
        valid_vals = ch[valid_mask]
        if len(valid_vals) == 0:
            continue
        lo, hi = np.percentile(valid_vals, [p_low, p_high])
        if hi <= lo:
            hi = lo + 1.0
        out[:, :, c] = np.clip((ch - lo) / (hi - lo), 0, 1)
    out[~valid_mask] = 0

    Image.fromarray((out * 255).astype(np.uint8), mode="RGB").save(path)


def load_test_split(csv_path, only_anomalies=False):
    """Legge images_test_semisupervised.csv (sample_name, folder, label).

    Default (only_anomalies=False): ritorna TUTTE le entry, pre e post.
    Se only_anomalies=True: solo i POST con label=1 + il loro PRE abbinato
    (stessa base "..._pre"/"..._post"), utile per confronti prima/dopo
    limitati alle sole anomalie."""
    rows = list(csv.DictReader(open(csv_path)))
    by_name = {r["sample_name"]: (r["folder"], str(r.get("label"))) for r in rows}
    if not only_anomalies:
        return by_name
    out = {}
    for name, (folder, label) in by_name.items():
        if name.lower().endswith("_post") and label == "1":
            out[name] = (folder, label)
            pre_name = name[:-len("_post")] + "_pre"
            if pre_name in by_name:
                out[pre_name] = by_name[pre_name]
    return out


def main():
    if not os.path.exists(ACTIVEFIRE_CSV):
        raise SystemExit(f"[ERRORE] CSV non trovato: {ACTIVEFIRE_CSV}")

    entries = load_test_split(ACTIVEFIRE_CSV, only_anomalies=ONLY_ANOMALIES)

    print(f"[INFO] Immagini da generare (pre+post): {len(entries)} "
          f"({'solo anomale POST + PRE abbinato' if ONLY_ANOMALIES else 'tutte'})")

    n_ok, n_missing, n_err = 0, 0, 0
    missing_examples = []
    for sample_name, (folder, label) in tqdm(sorted(entries.items()), desc="RGB ActiveFire"):
        out_png = os.path.join(RGB_OUT_DIR, sample_name + ".png")
        if os.path.exists(out_png):
            n_ok += 1
            continue

        tif_path = os.path.join(ACTIVEFIRE_ROOT, folder, sample_name + ".tif")
        if not os.path.exists(tif_path):
            n_missing += 1
            if len(missing_examples) < 5:
                missing_examples.append(tif_path)
            continue
        try:
            img = load_tif(tif_path, N_BANDS)
            write_rgb(img, out_png, RGB_BANDS)
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"[WARNING] {sample_name}: errore nella generazione -> {e}")

    print(f"\n[INFO] RGB pronte: {n_ok} | mancanti (.tif non trovato): {n_missing} | errori: {n_err}")
    if missing_examples:
        print("[INFO] Esempi di .tif non trovati:")
        for p in missing_examples:
            print(f"   {p}")
    print(f"[INFO] Cartella output: {RGB_OUT_DIR}")
    print("[INFO] Usa questa cartella con: "
          "python patchcore_localization_figures.py --dataset activefire --rgb-dir "
          f"{RGB_OUT_DIR} --all --out-root figs_localizzazione_activefire")


if __name__ == "__main__":
    main()

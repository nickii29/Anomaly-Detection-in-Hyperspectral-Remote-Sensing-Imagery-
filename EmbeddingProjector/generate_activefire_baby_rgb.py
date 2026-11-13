#!/usr/bin/env python3
"""
generate_activefire_baby_rgb.py
================================
Genera i compositi falso-colore (B12/B11/B8A -> R/G/B) delle immagini
POST (e, di default, anche PRE quando disponibili: has_pre=1 nel manifest)
di ActiveFire_baby, salvati come <sample_key>_post.png / <sample_key>_pre.png
in una cartella RGB_DIR -- lo stesso schema di naming che load_rgb() si
aspetta dentro patchcore_localization_figures.py / patchcore_segmentation_masks.py
(key = stem completo con suffisso "_post"/"_pre", es. "LC08_..._post.png").
Usa --post-only per il comportamento originale (solo POST).

Equivalente, per ActiveFire_baby, di EmbeddingProjector/generate_activefire_rgb.py
(che esiste solo per il vecchio ActiveFire, formato .tif diverso).

Di default genera le immagini (POST + PRE quando disponibile) del TEST
split; usa --split per cambiarlo o --all-splits per farle tutte. Lo script
salta i PNG gia' presenti (usa --overwrite per rigenerarli).

ASSUNZIONE DA VERIFICARE (stessa di visualize_segmentation.py, non ho potuto
controllare il manifest.csv reale): il path dell'immagine POST. Prova, in
ordine: (1) una colonna del manifest tra --image-path-columns (default
image_path, post_path, sample_path); (2) fallback per convenzione
<dataset_root>/<--post-dir>/<sample_key><--post-suffix> (default
ActiveFire_baby_POST/<sample_key>_post.bin). Se sbagliata, correggi questi
flag: lo script stampa un WARN col path tentato per il primo errore e si
ferma li' (fail-fast, cosi' non generi centinaia di RGB vuote/nere prima di
accorgertene).

USO tipico (genera anche le PRE mancanti, salta i PNG gia' presenti):
  python3 generate_activefire_baby_rgb.py \
    --manifest-csv /data/datasets/ActiveFire_baby/manifest.csv \
    --dataset-root /data/datasets/ActiveFire_baby \
    --out-dir /data/datasets/ndepalma/EmbeddingProjector/RGB_activefire_baby \
    --split test
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# pixel_level_metrics.py vive nella cartella radice del repo (un livello sopra
# EmbeddingProjector/), non accanto a questo script -- aggiungo entrambe le
# cartelle a sys.path cosi' l'import funziona indipendentemente da dove si
# trovi fisicamente questo file sul server.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "segmentazione"))  # pixel_level_metrics.py e' in segmentazione/
from pixel_level_metrics import load_manifest  # noqa: E402


IMAGE_PATH_COLUMNS_DEFAULT = ["image_path", "post_path", "sample_path"]


def resolve_image_path(sample_key: str, manifest_row: dict, dataset_root: Path, args) -> Path:
    for col in args.image_path_columns:
        val = manifest_row.get(col)
        if val:
            return dataset_root / val
    return dataset_root / args.post_dir / f"{sample_key}{args.post_suffix}"


def resolve_pre_image_path(sample_key: str, manifest_row: dict, dataset_root: Path, args) -> Path:
    """Stessa logica di resolve_image_path ma per la PRE: prova prima la
    colonna 'pre_image_path' del manifest (es. 'train/pre/<key>_pre.bin'),
    poi fallback per convenzione <dataset_root>/<--pre-dir>/<key><--pre-suffix>."""
    val = manifest_row.get("pre_image_path")
    if val:
        return dataset_root / val
    return dataset_root / args.pre_dir / f"{sample_key}{args.pre_suffix}"


def load_image_bands(image_path: Path, n_bands: int, img_shape=(256, 256), layout="chw") -> np.ndarray:
    """Ritorna sempre (n_bands, H, W), qualunque sia il layout su disco.
    layout="chw": file gia' band-sequential (n_bands, H, W) -- assunzione iniziale.
    layout="hwc": file band-interleaved-per-pixel (H, W, n_bands) -- alternativa
    da provare se "chw" produce un'immagine con pattern a griglia/moire (bug
    di stride, non i dati)."""
    if not image_path.exists():
        raise FileNotFoundError(str(image_path))
    arr = np.fromfile(image_path, dtype=np.float32)
    expected = n_bands * img_shape[0] * img_shape[1]
    if arr.size != expected:
        raise ValueError(
            f"{image_path}: {arr.size} float32 letti, attesi {expected} "
            f"({n_bands} bande x {img_shape[0]}x{img_shape[1]}). "
            "Controlla --n-bands/--img-h/--img-w o il formato del file."
        )
    if layout == "hwc":
        return arr.reshape(img_shape[0], img_shape[1], n_bands).transpose(2, 0, 1)
    return arr.reshape(n_bands, img_shape[0], img_shape[1])


def false_color_composite(bands: np.ndarray, order=(0, 1, 2)) -> np.ndarray:
    """bands: (n_bands, H, W) -> RGB uint8 (H, W, 3), stretch 2-98 percentile/canale."""
    rgb = np.stack([bands[i] for i in order], axis=-1).astype(np.float64)
    out = np.zeros_like(rgb)
    for c in range(3):
        chan = rgb[..., c]
        lo, hi = np.percentile(chan, [2, 98])
        if hi <= lo:
            hi = lo + 1e-6
        out[..., c] = np.clip((chan - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-csv", required=True, type=str)
    ap.add_argument("--dataset-root", required=True, type=str)
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--split", default="test", help="Split da generare (default: test). Ignorato con --all-splits.")
    ap.add_argument("--all-splits", action="store_true", help="Genera train+val+test invece del solo --split.")
    ap.add_argument("--img-h", type=int, default=256)
    ap.add_argument("--img-w", type=int, default=256)
    ap.add_argument("--n-bands", type=int, default=3)
    ap.add_argument("--band-order", type=int, nargs=3, default=[0, 1, 2],
                     help="Indici banda per R,G,B (default 0,1,2 = B12,B11,B8A -> R,G,B)")
    ap.add_argument("--image-path-columns", type=str, nargs="*", default=IMAGE_PATH_COLUMNS_DEFAULT)
    ap.add_argument("--post-dir", type=str, default="ActiveFire_baby_POST")
    ap.add_argument("--post-suffix", type=str, default="_post.bin")
    ap.add_argument("--pre-dir", type=str, default="ActiveFire_baby_PRE")
    ap.add_argument("--pre-suffix", type=str, default="_pre.bin")
    ap.add_argument("--post-only", action="store_true",
                     help="Genera SOLO le POST (comportamento originale dello script). "
                          "Default: genera anche le PRE quando disponibili (has_pre=1), "
                          "come <sample_key>_pre.png.")
    ap.add_argument("--pre-only", action="store_true",
                     help="Genera SOLO le PRE, senza toccare le POST. Utile insieme a "
                          "--overwrite --layout hwc per rigenerare le PRE con il layout "
                          "giusto senza rischiare di rovinare le POST gia' corrette.")
    ap.add_argument("--layout", choices=["chw", "hwc"], default="chw",
                     help="Layout del file .bin: chw = band-sequential (n_bands,H,W) [default, "
                          "prima ipotesi], hwc = band-interleaved (H,W,n_bands). Se le RGB generate "
                          "hanno un pattern a griglia/moire ripetuto (non un'immagine satellitare "
                          "plausibile), e' quasi certamente un bug di stride: riprova con --layout hwc.")
    ap.add_argument("--only-key", type=str, default=None,
                     help="Genera solo questo sample_key (senza suffisso _post), per iterare veloce "
                          "su --layout/--post-dir/ecc. senza aspettare tutto il batch.")
    ap.add_argument("--overwrite", action="store_true", help="Rigenera anche i PNG gia' presenti (default: salta).")
    ap.add_argument("--stop-on-first-error", action="store_true", default=True,
                     help="Default: si ferma al primo errore (fail-fast), cosi' non generi centinaia di "
                          "PNG sbagliate prima di accorgertene. Usa --no-stop-on-first-error per continuare.")
    ap.add_argument("--no-stop-on-first-error", dest="stop_on_first_error", action="store_false")
    args = ap.parse_args()

    manifest = load_manifest(Path(args.manifest_csv))
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_shape = (args.img_h, args.img_w)

    # righe raw del manifest, per leggere eventuali colonne extra (path immagine)
    manifest_rows = {}
    with Path(args.manifest_csv).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            manifest_rows[row["sample_key"]] = row

    if args.only_key:
        if args.only_key not in manifest:
            sys.exit(f"[ERRORE] --only-key {args.only_key!r} non trovato nel manifest.")
        keys = [args.only_key]
        print(f"[INFO] Solo sample_key={args.only_key!r} (modalita' test rapido, layout={args.layout}).")
    elif args.all_splits:
        keys = list(manifest.keys())
        print(f"[INFO] Tutti gli split: {len(keys)} sample nel manifest.")
    else:
        keys = [k for k, meta in manifest.items() if meta["split"] == args.split]
        print(f"[INFO] Split={args.split!r}: {len(keys)} sample.")

    def generate_one(sample_key, tag, image_path, out_path, counts):
        """tag = 'post'/'pre', solo per i messaggi di errore. Aggiorna counts
        (dict con ok/skip/err) in place e ritorna True se deve fermarsi
        (fail-fast su errore)."""
        if out_path.exists() and not args.overwrite:
            counts["skip"] += 1
            return False
        try:
            bands = load_image_bands(image_path, args.n_bands, img_shape, layout=args.layout)
            rgb = false_color_composite(bands, order=tuple(args.band_order))
        except (FileNotFoundError, ValueError) as e:
            counts["err"] += 1
            print(f"[ERRORE] {sample_key} ({tag}): {e}")
            if args.stop_on_first_error:
                print(
                    "\n[STOP] Fermato al primo errore (fail-fast) per non generare PNG sbagliate in massa.\n"
                    "Controlla --image-path-columns / --post-dir / --post-suffix / --pre-dir / "
                    "--pre-suffix / --n-bands, verifica manualmente il path con 'ls' sul server, poi "
                    "rilancia (usa --no-stop-on-first-error se preferisci saltare gli errori e continuare)."
                )
                return True
            return False

        Image.fromarray(rgb, mode="RGB").save(out_path)
        counts["ok"] += 1
        if counts["ok"] % 50 == 0:
            print(f"[INFO] {counts['ok']} PNG generate finora...")
        return False

    counts = {"ok": 0, "skip": 0, "err": 0}
    n_pre_skipped_no_pre = 0
    for sample_key in sorted(keys):
        row = manifest_rows[sample_key]

        if not args.pre_only:
            post_path = out_dir / f"{sample_key}_post.png"
            post_image_path = resolve_image_path(sample_key, row, dataset_root, args)
            if generate_one(sample_key, "post", post_image_path, post_path, counts):
                sys.exit(1)

        if not args.post_only:
            if row.get("has_pre") == "1":
                pre_path = out_dir / f"{sample_key}_pre.png"
                pre_image_path = resolve_pre_image_path(sample_key, row, dataset_root, args)
                if generate_one(sample_key, "pre", pre_image_path, pre_path, counts):
                    sys.exit(1)
            else:
                n_pre_skipped_no_pre += 1

    print(f"\n[FINE] generate={counts['ok']}  saltate(gia' presenti)={counts['skip']}  "
          f"errori={counts['err']}  senza-pre-nel-manifest={n_pre_skipped_no_pre}  -> {out_dir}")


if __name__ == "__main__":
    main()

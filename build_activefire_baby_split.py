"""
build_activefire_baby_split.py
===============================

Converte il dataset "ActiveFire_baby" (manifest.csv + .bin grezzi a 3 bande
B12,B11,B8A) nel formato "FLOGA-style" gia' usato da tutta la pipeline
(build_activefire_splits.py, dataloader.py, main.py, script di finetuning
di ogni backbone): cartelle ActiveFire_*_PRE / ActiveFire_*_POST con .tif,
piu' CSV sample_name,folder,label per split.

IMPORTANTE: la suddivisione train/val/test e gli ID NON vengono ricalcolati.
Vengono presi esattamente cosi' come sono gia' in ActiveFire_baby/manifest.csv
(colonna 'split'), gia' verificata identica al dataset wildfire originale.
Questo script si limita a "tradurre" quello che c'e' gia' nel formato che il
resto della pipeline si aspetta, cosi' dataloader/main.py/finetuning di ogni
backbone restano INVARIATI (nessun file esistente viene toccato).

OUTPUT (dentro --output-dir, di default ActiveFire_baby_split/ accanto a
ActiveFire_baby/):
    ActiveFire_baby_PRE/<sample_key>_pre.tif    (solo per gli ID con has_pre=1)
    ActiveFire_baby_POST/<sample_key>_post.tif  (per tutti gli ID)
    images_train_semisupervised.csv
    images_val_semisupervised.csv
    images_test_semisupervised.csv
        colonne: sample_name,folder,label
        (label: 0 = normale, 1 = anomalo; i PRE sono sempre label 0)
    split_summary.txt

Le immagini .bin (float32, shape (3,256,256), bande B12,B11,B8A) vengono
lette con numpy e scritte come .tif con tifffile (channel-first), lo stesso
formato che dataloader.py legge gia' per activefire_pairs.

Lo script e' RIPETIBILE: salta i .tif gia' presenti su disco.

USO:
    python build_activefire_baby_split.py

Se ActiveFire_baby non e' nella posizione di default, modifica INPUT_ROOT
qui sotto (o passa --input-root).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile

# -----------------------------------------------------------------------------
# CONFIGURAZIONE DI DEFAULT (modificabile via CLI)
# -----------------------------------------------------------------------------
DEFAULT_INPUT_ROOT = Path(r"C:\Users\nikde\Desktop\TESI MAGISTRALE\AI4SEC_crosssensor_pipeline\datasets\ActiveFire_baby")
DEFAULT_OUTPUT_ROOT = Path(r"C:\Users\nikde\Desktop\TESI MAGISTRALE\AI4SEC_crosssensor_pipeline\datasets\ActiveFire_baby_split_v2")

IMG_SHAPE = (3, 256, 256)  # bande B12, B11, B8A, in quest'ordine
N_WORKERS = 8


LAYOUT = "hwc"  # vedi --layout


def _roughness(img: np.ndarray) -> float:
    """Differenza media tra pixel adiacenti / deviazione standard: un'immagine
    letta con il layout sbagliato ha un pattern a righe e valori molto alti
    (> ~1.5); un'immagine satellitare reale sta di solito sotto ~1."""
    d = np.abs(np.diff(img, axis=2)).mean() + np.abs(np.diff(img, axis=1)).mean()
    return float(d / (img.std() + 1e-8))


def read_bin(path: Path) -> np.ndarray:
    """Ritorna sempre (3, 256, 256) channel-first.
    FIX (01/10/2026): i .bin di ActiveFire_baby sono BAND-INTERLEAVED (H, W, C):
    verificato sul server (rugosita' CHW=2.3, HWC=0.6). La versione precedente
    faceva reshape(3,256,256) direttamente -> ogni 'banda' delle .tif era in
    realta' un mix di zone dell'immagine e di canali."""
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != IMG_SHAPE[0] * IMG_SHAPE[1] * IMG_SHAPE[2]:
        raise ValueError(f"{path}: {arr.size} float32, attesi {IMG_SHAPE}")
    if LAYOUT == "hwc":
        return np.ascontiguousarray(
            arr.reshape(IMG_SHAPE[1], IMG_SHAPE[2], IMG_SHAPE[0]).transpose(2, 0, 1))
    return arr.reshape(IMG_SHAPE)


def convert_if_needed(src_bin: Path, dst_tif: Path) -> None:
    if dst_tif.exists():
        return
    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    array = read_bin(src_bin)
    tifffile.imwrite(dst_tif, array)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=str, default=str(DEFAULT_INPUT_ROOT))
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument("--layout", choices=["hwc", "chw"], default="hwc",
                    help="Layout dei .bin su disco. hwc (default, verificato) = band-interleaved.")
    args = ap.parse_args()
    global LAYOUT
    LAYOUT = args.layout

    input_root = Path(args.input_root)
    output_root = Path(args.output_dir)

    manifest_path = input_root / "manifest.csv"
    if not manifest_path.is_file():
        raise SystemExit(f"Non trovo manifest.csv in: {input_root}")

    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    pre_dir = output_root / "ActiveFire_baby_PRE"
    post_dir = output_root / "ActiveFire_baby_POST"
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)

    # csv_rows[split] = list of (sample_name, folder, label)
    csv_rows: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    convert_jobs: list[tuple[Path, Path]] = []
    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        sk = row["sample_key"]
        split = row["split"]
        label = int(row["has_burnt"])
        stats[split]["total"] += 1
        if label == 1:
            stats[split]["anomaly"] += 1
        else:
            stats[split]["normal"] += 1

        # POST: sempre presente
        post_name = f"{sk}_post"
        convert_jobs.append((input_root / row["image_path"], post_dir / f"{post_name}.tif"))
        csv_rows[split].append((post_name, "ActiveFire_baby_POST", label))

        # PRE: solo se disponibile
        if row["has_pre"] == "1":
            pre_name = f"{sk}_pre"
            convert_jobs.append((input_root / row["pre_image_path"], pre_dir / f"{pre_name}.tif"))
            csv_rows[split].append((pre_name, "ActiveFire_baby_PRE", 0))
            stats[split]["with_pre"] += 1
        else:
            stats[split]["no_pre"] += 1

    # controllo del layout su qualche immagine prima di convertire tutto
    rough = []
    for src, _ in convert_jobs[:20]:
        rough.append(_roughness(read_bin(src)))
    print(f"[CHECK] layout={LAYOUT}: rugosita' mediana su 20 immagini = {np.median(rough):.3f} "
          f"(atteso < ~1 per immagini corrette)")
    if np.median(rough) > 1.5:
        raise SystemExit("[ERRORE] le immagini lette sembrano rimescolate: controlla --layout.")

    print(f"Converto {len(convert_jobs)} file .bin -> .tif ...")
    done = 0
    errors = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(convert_if_needed, src, dst): (src, dst) for src, dst in convert_jobs}
        for fut in as_completed(futures):
            done += 1
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append((futures[fut], str(e)))
            if done % 500 == 0 or done == len(convert_jobs):
                print(f"  {done}/{len(convert_jobs)}")

    if errors:
        print(f"ATTENZIONE: {len(errors)} errori di conversione:")
        for (src, dst), err in errors[:10]:
            print(f"  {src} -> {dst}: {err}")

    for split in ["train", "val", "test"]:
        csv_path = output_root / f"images_{split}_semisupervised.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_name", "folder", "label"])
            for sample_name, folder, label in sorted(csv_rows[split]):
                writer.writerow([sample_name, folder, label])
        print(f"Scritto {csv_path} ({len(csv_rows[split])} righe)")

    summary_lines = ["ActiveFire_baby split summary", "=" * 40, ""]
    for split in ["train", "val", "test"]:
        s = stats[split]
        summary_lines.append(
            f"{split}: total={s['total']} normal={s['normal']} anomaly={s['anomaly']} "
            f"with_pre={s.get('with_pre', 0)} no_pre={s.get('no_pre', 0)}"
        )
    summary_text = "\n".join(summary_lines) + "\n"
    (output_root / "split_summary.txt").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text)
    print(f"Fatto. Output in: {output_root}")


if __name__ == "__main__":
    main()

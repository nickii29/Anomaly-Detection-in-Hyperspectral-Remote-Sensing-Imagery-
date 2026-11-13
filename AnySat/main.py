"""End-to-end script to extract AnySat features and save them as .pt files.


Output convention
-----------------
If config.extract_modes == ("patch",)            → files saved under
    config.output_dir / "patch" / <sample_stem>.pt

If config.extract_modes == ("dense",)            → files saved under
    config.output_dir / "dense" / <sample_stem>.pt

If config.extract_modes == ("patch", "dense")    → BOTH subdirs are filled in
    a single pass through the data.

Each `.pt` file contains a single torch.Tensor of shape [C, H, W] (CPU, fp32),
exactly the format expected by patchcore.utils.flatten_feature_map.
"""

from __future__ import annotations

import random
from pathlib import Path
from time import time

import numpy as np
import torch
from tqdm import tqdm

from config import DEFAULT_CONFIG, BackboneConfig, build_config, DATASET
# [MOD-GRID] patch size calcolata dalla griglia nativa richiesta (--grid)
from config import patch_size_for_grid, describe_patch_geometry
from dataloader import create_dataloader
from model import build_image_encoder


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _select_device(preferred: str) -> torch.device:
    if preferred.startswith("cuda") and not torch.cuda.is_available():
        print("[INFO] CUDA not available; falling back to CPU")
        return torch.device("cpu")
    return torch.device(preferred)


def _output_subdir(config: BackboneConfig, mode: str) -> Path:
    """Where to save features for a given extraction mode."""
    out = config.output_dir / mode
    out.mkdir(parents=True, exist_ok=True)
    return out


def _filename_for(path_str: str, config: BackboneConfig) -> str:
    """Convention for naming feature files (mirrors Copernicus-FM/main.py)."""
    source_path = Path(path_str)
    # For FLOGA we keep the stem as-is (it already encodes _pre / _post).
    return source_path.stem + ".pt"


def run(config: BackboneConfig = DEFAULT_CONFIG) -> None:
    device = _select_device(config.device)
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Extraction modes: {config.extract_modes}")
    # [MOD-L8] con native_gsd img_size e' calcolato dalla GSD
    if getattr(config, "modality", "s2") != "s2" and config.resize_policy == "native_gsd":
        print("[INFO] img_size: calcolato dalla GSD (resize_policy='native_gsd')")
    else:
        print(f"[INFO] img_size (px): {config.img_size}")
        # [MOD-GRID] geometria attesa (tile, patch, scala, griglia)
        print(f"[INFO] [MOD-GRID] {describe_patch_geometry(config)}")
    print(f"[INFO] patch_size (m): {config.patch_size_m}")
    if getattr(config, "patch_grid", None):
        print(f"[INFO] [MOD-GRID] griglia nativa richiesta: "
              f"{config.patch_grid}x{config.patch_grid} (controllata a ogni forward)")

    set_global_seed(42)

    dataloader = create_dataloader(config)
    total_batches = len(dataloader)

    model = build_image_encoder(config).to(device)
    model.eval()

    # Prepare output directories for every requested mode
    out_dirs = {mode: _output_subdir(config, mode) for mode in config.extract_modes}
    for mode, d in out_dirs.items():
        print(f"[INFO] '{mode}' features will be saved to: {d}")

    total_samples = 0
    start_time = time()
    first_logged = False

    with torch.no_grad(), tqdm(total=total_batches, desc="Extracting AnySat features", unit="batch") as pbar:
        for batch in dataloader:
            if batch is None:
                pbar.update(1)
                continue

            # Move tensors to device (skip 'path' which is a list[str])
            batch_dev = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            paths = batch_dev.pop("path")  # list[str], removed before model call

            features = model(batch_dev)  # tensor or dict[mode -> tensor]

            # Normalise to a dict for uniform downstream handling
            if isinstance(features, torch.Tensor):
                # Single-mode case
                only_mode = config.extract_modes[0]
                features = {only_mode: features}

            # Log shape once
            if not first_logged:
                print(f"[INFO] Batch composition: paths={len(paths)}")
                for mode, t in features.items():
                    print(f"[INFO]   '{mode}' feature shape: {tuple(t.shape)}")
                first_logged = True

            # Save each mode's features
            for mode, tensor in features.items():
                out_dir = out_dirs[mode]
                # tensor shape is [B, C, H, W]; iterate over batch
                for i, p in enumerate(paths):
                    feat_i = tensor[i].detach().cpu().contiguous()
                    fname = _filename_for(p, config)
                    torch.save(feat_i, out_dir / fname)
                    # Note: we only count samples once even if multi-mode
                    if mode == config.extract_modes[0]:
                        total_samples += 1

            pbar.set_postfix({
                "samples": total_samples,
                "avg_time/batch": f"{(time() - start_time) / (pbar.n + 1):.2f}s",
            })
            pbar.update(1)

    print(f"\n✅ Done. Saved {total_samples} samples across {len(config.extract_modes)} mode(s).")
    for mode, d in out_dirs.items():
        print(f"    {mode}: {d}")


def _parse_cli_overrides():
    import argparse
    ap = argparse.ArgumentParser(
        description="Override opzionali per l'estrazione feature (Opzione B: "
                     "calibrazione soglia su validation set). Se non passati, "
                     "si comporta esattamente come prima (build_config(DATASET)).")
    ap.add_argument("--dataset", default=None,
                    help="Override di DATASET, es. floga o activefire_pairs.")
    ap.add_argument("--images-csv", default=None,
                    help="Override di images_csv (es. il CSV di validation filtrato).")
    ap.add_argument("--output-dir", default=None,
                    help="Override di output_dir (cartella dove salvare le .pt).")
    ap.add_argument("--checkpoint-path", default=None,
                    help="Override del checkpoint finetuned (vuoto = frozen, comportamento invariato).")
    ap.add_argument("--img-size", type=int, default=None,
                    help="SOLO PER TEST/curiosita': override di img_size (px) rispetto "
                         "al preset. Es. 768 per la versione 'geometricamente corretta' "
                         "a 10 m/pixel reali invece dei 128 di default (vedi commento in "
                         "config.py sul mismatch di GSD). Non tocca il preset di default: "
                         "usalo solo per run esplorative, non per l'estrazione ufficiale.")
    ap.add_argument("--patch-size-m", type=int, default=None,
                    help="SOLO PER TEST/curiosita': override di patch_size_m (metri) "
                         "rispetto al preset. Utile da abbinare a --img-size per tenere "
                         "un numero di patch/tile ragionevole (AnySat consiglia <1024).")
    ap.add_argument("--band-fill-mode", default=None, choices=["duplicate", "mean"],
                    help="Override di band_fill_mode (solo activefire_baby_pairs). "
                         "Vuoto = valore di config.py ('duplicate'). Deve essere lo "
                         "STESSO usato nel fine-tuning del checkpoint che estrai.")
    # [MOD-L8] NUOVE opzioni CLI per activefire_baby_l8
    ap.add_argument("--missing-band-fill", default=None, choices=["mask", "zero"],
                    help="Solo preset a modalita' nativa (activefire_baby_l8). Deve "
                         "essere lo STESSO usato nel fine-tuning.")
    # [MOD-L8] opzioni per accelerare/riprendere l'estrazione
    ap.add_argument("--skip-existing", action="store_true",
                    help="Salta i tile la cui feature .pt esiste gia' nella cartella di "
                         "output (riprende un'estrazione interrotta; con --images-csv "
                         "diversi permette di dividere il lavoro su piu' GPU).")
    ap.add_argument("--spatial-chunk-rows", type=int, default=None,
                    help="Righe di patch per blocco nel forward a blocchi (preset l8: 1). "
                         "Valori piu' alti = meno passaggi, piu' memoria. Risultato identico.")
    ap.add_argument("--output-grid", type=int, default=None,
                    help="[MOD-L8] Media le feature 'patch' fino a una griglia GxG "
                         "(es. 4, come Copernicus-FM). Default: nessuna media.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Tile per batch in estrazione (default config: 1). Risultato identico.")
    ap.add_argument("--resize-policy", default=None, choices=["native_gsd", "fixed"],
                    help="Solo preset a modalita' nativa. 'native_gsd' (default del "
                         "preset) = GSD coerente con AnySat; 'fixed' = --img-size.")
    # [MOD-GRID] griglia NATIVA GxG ottenuta cambiando la patch size
    ap.add_argument("--grid", type=int, default=None,
                    help="[MOD-GRID] Griglia NATIVA delle feature 'patch' (es. 4 -> 4x4). "
                         "Calcola patch_size_m dalla geometria del preset: "
                         "img_size * 10 m / G (floga/activefire_pairs: 128*10/4 = 320 m; "
                         "con 160 m e' l'8x8 attuale). Nessuna media a posteriori "
                         "(a differenza di --output-grid). Alternativa a --patch-size-m. "
                         "Usare lo STESSO valore nel fine-tuning del checkpoint che estrai.")
    return ap.parse_args()


if __name__ == "__main__":
    _args = _parse_cli_overrides()
    _cfg = build_config(_args.dataset if _args.dataset else DATASET)
    # [MOD-3B] preset a 3 bande di ActiveFire grande: --output-dir e
    # --checkpoint-path obbligatori. Le feature si chiamano <stem>.pt come quelle
    # di ActiveFire a 10 bande: senza --output-dir finirebbero sopra quelle di
    # OUTPUT_DIR (config.py), e local_ckpt puo' puntare a un checkpoint
    # finetunato su un altro preset.
    # [MOD-8B] stesso obbligo per il geomatched a 8 bande (activefire_geo8b_*)
    if _cfg.dataset_type.startswith(("activefire_3b", "activefire_geo8b")) and not (
            _args.output_dir and _args.checkpoint_path):
        raise SystemExit(
            "[ERRORE] [MOD-3B] con i preset activefire_3b_* / activefire_geo8b_* passa sempre --output-dir "
            "(una cartella NUOVA) e --checkpoint-path (AnySat.pth per il frozen, il "
            "best.pt del fine-tuning a 3 bande per il finetuned).")
    if _args.images_csv:
        _cfg.images_csv = Path(_args.images_csv)
    if _args.output_dir:
        _cfg.output_dir = Path(_args.output_dir)
    if _args.checkpoint_path:
        _cfg.local_ckpt = Path(_args.checkpoint_path)
    if _args.img_size:
        _cfg.img_size = _args.img_size
    if _args.patch_size_m:
        _cfg.patch_size_m = _args.patch_size_m
    # [MOD-L8] applica le opzioni di velocita'/ripresa
    if _args.spatial_chunk_rows is not None:
        _cfg.spatial_chunk_rows = _args.spatial_chunk_rows
    if _args.batch_size is not None:
        _cfg.batch_size = _args.batch_size
    if _args.output_grid is not None:
        _cfg.output_pool_grid = _args.output_grid
    if _args.skip_existing:
        _cfg.skip_existing_dir = Path(_cfg.output_dir) / _cfg.extract_modes[0]
    if _args.band_fill_mode:
        _cfg.band_fill_mode = _args.band_fill_mode
    # [MOD-L8] applica le nuove opzioni CLI
    if _args.missing_band_fill:
        _cfg.missing_band_fill = _args.missing_band_fill
    if _args.resize_policy:
        _cfg.resize_policy = _args.resize_policy
    # [MOD-GRID] patch size dalla griglia nativa richiesta. Va calcolata qui,
    # DOPO --img-size e --resize-policy, perche' dipende dalla geometria finale.
    if _args.grid is not None:
        if _args.patch_size_m:
            raise SystemExit("[ERRORE] [MOD-GRID] usa --grid oppure --patch-size-m, "
                             "non entrambi")
        _cfg.patch_size_m = patch_size_for_grid(_cfg, _args.grid)
        _cfg.patch_grid = _args.grid
        print(f"[INFO] [MOD-GRID] --grid {_args.grid} -> patch_size_m = "
              f"{_cfg.patch_size_m} m (griglia nativa {_args.grid}x{_args.grid})")
    if _cfg.modality != "s2":
        print(f"[INFO] modality={_cfg.modality}, missing_band_fill="
              f"{_cfg.missing_band_fill}, resize_policy={_cfg.resize_policy}")
    else:
        print(f"[INFO] band_fill_mode={_cfg.band_fill_mode}, "
              f"neutral_fill_slots={_cfg.neutral_fill_slots}")
    run(_cfg)

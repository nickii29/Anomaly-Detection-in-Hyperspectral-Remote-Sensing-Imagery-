"""End-to-end script to extract UniverSat features and save them as .pt files.

Same output convention as the AnySat/HyperFree extractors:
    config.output_dir / <mode> / <sample_stem>.pt
Each file: torch.Tensor[C, H, W] (CPU, fp32) — consumed as-is by
patchcore.utils.flatten_feature_map, no changes needed downstream.
"""

from __future__ import annotations

import random
from pathlib import Path
from time import time

import numpy as np
import torch
from tqdm import tqdm

from config import DEFAULT_CONFIG, BackboneConfig, build_config, DATASET
# [MOD-GRID] patch size e output_grid coerenti (griglia nativa)
from config import apply_patch_grid, set_patch_size, describe_patch_geometry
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
    out = config.output_dir / mode
    out.mkdir(parents=True, exist_ok=True)
    return out


def _filename_for(path_str: str, config: BackboneConfig) -> str:
    return Path(path_str).stem + ".pt"


def run(config: BackboneConfig = DEFAULT_CONFIG) -> None:
    device = _select_device(config.device)
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Extraction modes: {config.extract_modes}")
    print(f"[INFO] output_grid: {config.output_grid}")
    print(f"[INFO] patch_size (m): {config.patch_size_m}")
    # [MOD-GRID] geometria: tile, patch, griglia latente e di uscita
    print(f"[INFO] [MOD-GRID] {describe_patch_geometry(config)}")

    set_global_seed(42)

    dataloader = create_dataloader(config)
    total_batches = len(dataloader)

    model = build_image_encoder(config).to(device)

    # Se e' impostato un checkpoint finetunato, caricalo (chiave backbone_state_dict).
    ckpt_path = getattr(config, "checkpoint_path", None)
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location=device)
        state = ck.get("backbone_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[INFO] Pesi FINETUNATI caricati da: {ckpt_path}")
        if missing:
            print(f"[WARN] chiavi mancanti: {len(missing)} (es. {list(missing)[:3]})")
        if unexpected:
            print(f"[WARN] chiavi extra: {len(unexpected)} (es. {list(unexpected)[:3]})")
    else:
        print("[INFO] Estrazione FROZEN (nessun checkpoint finetunato).")

    model.eval()

    out_dirs = {mode: _output_subdir(config, mode) for mode in config.extract_modes}
    for mode, d in out_dirs.items():
        print(f"[INFO] '{mode}' features will be saved to: {d}")

    total_samples = 0
    start_time = time()
    first_logged = False

    with torch.no_grad(), tqdm(total=total_batches, desc="Extracting UniverSat features", unit="batch") as pbar:
        for batch in dataloader:
            if batch is None:
                pbar.update(1)
                continue

            batch_dev = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            paths = batch_dev.pop("path")

            features = model(batch_dev)

            if isinstance(features, torch.Tensor):
                only_mode = config.extract_modes[0]
                features = {only_mode: features}

            if not first_logged:
                print(f"[INFO] Batch composition: paths={len(paths)}")
                for mode, t in features.items():
                    print(f"[INFO]   '{mode}' feature shape: {tuple(t.shape)}")
                first_logged = True

            for mode, tensor in features.items():
                out_dir = out_dirs[mode]
                for i, p in enumerate(paths):
                    feat_i = tensor[i].detach().cpu().contiguous()
                    fname = _filename_for(p, config)
                    torch.save(feat_i, out_dir / fname)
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
    # [MOD-GRID] griglia NATIVA GxG ottenuta cambiando la patch size
    ap.add_argument("--grid", type=int, default=None,
                    help="[MOD-GRID] Griglia NATIVA delle feature 'patch' (es. 4 -> 4x4): "
                         "patch_size_m = img_size * res / G e output_grid = G "
                         "(activefire: 128*60/4 = 1920 m; floga: 128*10/4 = 320 m). "
                         "Nessun ricampionamento interno ne' media a posteriori. "
                         "Usare lo STESSO valore nel fine-tuning del checkpoint che estrai.")
    ap.add_argument("--patch-size-m", type=float, default=None,
                    help="[MOD-GRID] Override di patch_size_m (metri); output_grid['patch'] "
                         "viene riallineato alla griglia latente. Alternativa a --grid.")
    return ap.parse_args()


if __name__ == "__main__":
    _args = _parse_cli_overrides()
    _cfg = build_config(_args.dataset if _args.dataset else DATASET)
    if _args.images_csv:
        _cfg.images_csv = Path(_args.images_csv)
    if _args.output_dir:
        _cfg.output_dir = Path(_args.output_dir)
    if _args.checkpoint_path:
        _cfg.checkpoint_path = Path(_args.checkpoint_path)
    # [MOD-GRID] patch size e output_grid sempre coerenti
    if _args.grid is not None and _args.patch_size_m is not None:
        raise SystemExit("[ERRORE] [MOD-GRID] usa --grid oppure --patch-size-m, non entrambi")
    if _args.grid is not None:
        apply_patch_grid(_cfg, _args.grid)
        print(f"[INFO] [MOD-GRID] --grid {_args.grid} -> patch_size_m = "
              f"{_cfg.patch_size_m} m, output_grid['patch'] = {_cfg.output_grid['patch']}")
    elif _args.patch_size_m is not None:
        set_patch_size(_cfg, _args.patch_size_m)
    run(_cfg)

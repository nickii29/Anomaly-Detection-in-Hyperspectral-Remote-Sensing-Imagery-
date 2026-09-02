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


if __name__ == "__main__":
    run(build_config(DATASET))
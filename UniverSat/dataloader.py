"""Dataset and DataLoader utilities for the UniverSat backbone.

Produces the dict structure UniverSat.encode() expects for a time-series
modality (README §2): {"s2": Tensor[T,10,H,W], "s2_dates": Tensor[T]}.
FLOGA is single-date, so T=1 with a placeholder day-of-year.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import csv

import logging
import numpy as np
import torch
import tifffile
from torch.utils.data import DataLoader, Dataset as TorchDataset

# silenzia i warning innocui di tifffile sul tag GDAL_NODATA ('0.0')
logging.getLogger("tifffile").setLevel(logging.ERROR)
from torch.utils.data.dataloader import default_collate
from torchvision.transforms.functional import InterpolationMode, resize

from config import BackboneConfig
from norm_stats import get_s2_norm_stats


class UniverSatDataset(TorchDataset):
    """Loads tiles and converts them into UniverSat-ready dictionaries."""

    def __init__(self, config: BackboneConfig) -> None:
        self.config = config
        self.dataset_type = config.dataset_type.lower()

        if self.dataset_type == "floga":
            self.image_paths: List[Path] = self._gather_floga_paths()
        elif self.dataset_type in ("activefire_pairs", "activefire_baby_pairs"):
            self.image_paths = self._gather_activefire_paths()
        elif self.dataset_type in ("flogapre", "flogapost"):
            if config.data_dir is None:
                raise ValueError(f"data_dir required for {self.dataset_type}")
            self.image_paths = sorted(Path(config.data_dir).glob("*.pt"))
        else:
            raise NotImplementedError(
                f"Dataset type '{self.dataset_type}' not yet supported by the "
                f"UniverSat backbone. Add a branch in UniverSatDataset.__init__."
            )

        if not self.image_paths:
            raise FileNotFoundError(
                f"No image files discovered for dataset '{config.dataset_type}'"
            )

        mean, std = get_s2_norm_stats(config.s2_mean, config.s2_std)
        self.s2_mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.s2_std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        if len(config.floga_to_s2_band_map) != 10:
            raise ValueError(
                f"floga_to_s2_band_map must have length 10; got "
                f"{len(config.floga_to_s2_band_map)}"
            )
        self.band_map = torch.tensor(config.floga_to_s2_band_map, dtype=torch.long)

    def _gather_floga_paths(self) -> List[Path]:
        cfg = self.config
        if cfg.data_dirs is None:
            raise ValueError("FLOGA mode requires data_dirs in config")

        base_root = Path(cfg.data_dirs[0]).parent

        if cfg.images_csv is not None:
            csv_path = Path(cfg.images_csv)
            if not csv_path.is_file():
                raise FileNotFoundError(f"FLOGA CSV not found: {csv_path}")
            print(f"[INFO] Loading FLOGA file list from CSV: {csv_path}")

            paths: List[Path] = []
            with csv_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                expected = {"sample_name", "folder", "label"}
                if not expected.issubset(reader.fieldnames or []):
                    raise ValueError(
                        f"CSV must contain columns {sorted(expected)}, "
                        f"found {reader.fieldnames}"
                    )
                for row in reader:
                    p = base_root / row["folder"] / f"{row['sample_name']}.pt"
                    if not p.is_file():
                        print(f"[WARN] Missing on disk: {p}")
                        continue
                    paths.append(p)
            return sorted(paths)

        print("[INFO] No images_csv given; scanning FLOGA_PRE + FLOGA_POST")
        all_paths: List[Path] = []
        for d in cfg.data_dirs:
            d = Path(d)
            if not d.exists():
                raise FileNotFoundError(f"FLOGA directory not found: {d}")
            all_paths.extend(sorted(d.glob("*.pt")))
        return sorted(all_paths)

    def _gather_activefire_paths(self) -> List[Path]:
        """ActiveFire .tif dal CSV FLOGA-style: data_dir/folder/<sample_name>.tif."""
        cfg = self.config
        if cfg.images_csv is None:
            raise ValueError("activefire_pairs requires config.images_csv")
        base_root = Path(cfg.data_dir)
        csv_path = Path(cfg.images_csv)
        if not csv_path.is_file():
            raise FileNotFoundError(f"ActiveFire CSV not found: {csv_path}")
        print(f"[INFO] Loading ActiveFire file list from CSV: {csv_path}")
        paths: List[Path] = []
        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            expected = {"sample_name", "folder", "label"}
            if not expected.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"CSV must contain columns {sorted(expected)}, "
                    f"found {reader.fieldnames}"
                )
            for row in reader:
                p = base_root / row["folder"] / f"{row['sample_name']}.tif"
                if not p.is_file():
                    print(f"[WARN] Missing on disk: {p}")
                    continue
                paths.append(p)
        return sorted(paths)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_raw_tile(self, path: Path) -> torch.Tensor:
        if path.suffix == ".pt":
            tensor = torch.load(path, map_location="cpu").float()
        else:
            array = tifffile.imread(path).astype(np.float32)
            if array.ndim == 2:
                array = array[..., None]
            elif array.ndim == 3 and array.shape[0] < array.shape[2]:
                array = np.moveaxis(array, 0, -1)
            tensor = torch.from_numpy(array).permute(2, 0, 1)

        if tensor.ndim != 3:
            raise ValueError(f"{path} has invalid shape {tuple(tensor.shape)}")
        return tensor

    def _permute_bands_9_to_10(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] != self.config.n_input_bands:
            raise ValueError(
                f"Expected {self.config.n_input_bands} input bands; got "
                f"{tensor.shape[0]}"
            )
        return tensor[self.band_map]

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        path = self.image_paths[index]
        try:
            tensor = self._load_raw_tile(path)
        except Exception as exc:
            print(f"[WARN] Failed reading {path}: {exc!r}")
            return None

        tensor = resize(
            tensor,
            size=[self.config.img_size, self.config.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        if self.config.use_spectral_override:
            # SNAPSHOT mode (e.g. ActiveFire): the modality key ("ms") is NOT
            # in UniverSat's registry, so we must NOT go through the fixed
            # S2 9->10 permutation/stats (those are FLOGA-only). Instead keep
            # the first n_input_bands REAL bands as-is (same selection as
            # Copernicus-FM/HyperFree: drop the trailing thermal bands) and
            # scale with config.pixel_scale, exactly like
            # extract_universat_hyperseg.py does for an unseen sensor.
            if tensor.shape[0] < self.config.n_input_bands:
                raise ValueError(
                    f"Expected at least {self.config.n_input_bands} bands; got "
                    f"{tensor.shape[0]} for {path}"
                )
            tensor = tensor[: self.config.n_input_bands]
            tensor = tensor * self.config.pixel_scale

            return {
                self.config.modality_key: tensor,   # [C, H, W] snapshot, "ms"
                "path": str(path),
            }

        # Registered "s2" modality (FLOGA): existing fixed-slot permutation.
        tensor = self._permute_bands_9_to_10(tensor)
        tensor = (tensor - self.s2_mean) / self.s2_std

        # UniverSat time-series format: [T, C, H, W] + dates [T]
        tensor = tensor.unsqueeze(0)                     # [1, 10, H, W]
        date = torch.tensor([120], dtype=torch.long)       # ~end of April placeholder

        return {
            self.config.modality_key: tensor,               # "s2"
            f"{self.config.modality_key}_dates": date,       # "s2_dates"
            "path": str(path),
        }


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    out = {}
    keys = list(batch[0].keys())
    for k in keys:
        if k == "path":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = default_collate([b[k] for b in batch])
    return out


def worker_init_fn(worker_id: int) -> None:
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def create_dataloader(config: BackboneConfig) -> DataLoader:
    dataset = UniverSatDataset(config)

    if config.dataset_type.lower() == "floga":
        source_info = f"FLOGA dirs={config.data_dirs}"
        if config.images_csv is not None:
            source_info += f", csv={config.images_csv}"
    else:
        source_info = str(config.data_dir)

    print(
        f"Preparing dataset '{config.dataset_type}' from {source_info} | "
        f"tiles: {len(dataset)}"
    )

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=collate_skip_none,
        drop_last=False,
        worker_init_fn=worker_init_fn,
    )


__all__ = ["UniverSatDataset", "create_dataloader", "collate_skip_none"]
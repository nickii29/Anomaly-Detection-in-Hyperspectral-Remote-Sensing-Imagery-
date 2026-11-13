"""Dataset and DataLoader utilities shared by ActiveFire, HyperSeg,
SpectralEarth, CopernicusPretrain, and FLOGA inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import logging
import numpy as np
import torch
import tifffile
import csv

# silenzia i warning innocui di tifffile sul tag GDAL_NODATA ('0.0')
logging.getLogger("tifffile").setLevel(logging.ERROR)
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision.transforms.functional import InterpolationMode, resize
from tqdm import tqdm

from config import BackboneConfig


class Dataset(TorchDataset):
    """Loads hyperspectral/multispectral patches with shared preprocessing.

    Supports:
        - .tif tiles (ActiveFire, HyperSeg, SpectralEarth, Copernicus)
        - .pt  tiles (FLOGA_PRE, FLOGA_POST, FLOGA)
    """

    def __init__(self, config: BackboneConfig, wavelengths: np.ndarray) -> None:
        self.dataset_type = config.dataset_type.lower()
        # optional band selection (activefire_pairs -> keep first 8, drop thermal)
        self.keep_bands = getattr(config, "keep_first_n_bands", None)

        # floga / activefire_pairs / activefire_baby do not use a root directory
        # of files to glob (activefire_baby = nuovo dataset cross-sensor
        # B12/B11/B8A, vedi build_activefire_baby_split.py; stessa logica
        # CSV+folder di activefire_pairs, vedi ramo piu' sotto)
        if self.dataset_type in ("floga", "activefire_pairs", "activefire_baby"):
            self.root_dir = None
        else:
            self.root_dir = Path(config.data_dir)
            if not self.root_dir.exists():
                raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        # ---------------------------------------------------------
        # Dataset type -> input listing
        # ---------------------------------------------------------
        if self.dataset_type in ("activefire", "hyperseg", "hyperseg8bands"):
            self.image_paths = sorted(self.root_dir.glob("*.tif"))

        elif self.dataset_type in ("spectralearth", "spectralearth7bands"):
            self.image_paths = self._gather_spectralearth_tiles()

        elif self.dataset_type == "copernicuspretrain":
            self.image_paths = self._gather_copernicus_tiles()

        elif self.dataset_type in ("flogapre", "flogapost"):
            self.image_paths = sorted(self.root_dir.glob("*.pt"))

        elif self.dataset_type == "floga":
            all_paths: List[Path] = []
            if config.data_dirs is None:
                raise ValueError("dataset_type='floga' requires config.data_dirs")
            base_root = Path(config.data_dirs[0]).parent
            print(f"[INFO] dataset_type='floga', images_csv={config.images_csv}")

            if config.images_csv is not None:
                csv_path = Path(config.images_csv)
                if not csv_path.is_file():
                    raise FileNotFoundError(f"FLOGA CSV not found: {csv_path}")
                print(f"[INFO] Loading FLOGA paths from CSV: {csv_path}")
                image_paths: List[Path] = []
                with csv_path.open("r", newline="") as f:
                    reader = csv.DictReader(f)
                    expected = {"sample_name", "folder", "label"}
                    if not expected.issubset(reader.fieldnames or []):
                        raise ValueError(
                            f"CSV {csv_path} must contain columns {sorted(expected)}, "
                            f"found {reader.fieldnames}"
                        )
                    for row in reader:
                        sample_name = row["sample_name"]
                        folder = row["folder"]
                        path = base_root / folder / f"{sample_name}.pt"
                        if not path.is_file():
                            print(f"[WARN] File listed in CSV not found on disk: {path}")
                            continue
                        image_paths.append(path)
                self.image_paths = sorted(image_paths)
                if not self.image_paths:
                    raise FileNotFoundError(
                        f"No valid .pt files found from CSV {csv_path} under base {base_root}"
                    )
            else:
                print("[INFO] No images_csv provided; using ALL .pt files in FLOGA_PRE and FLOGA_POST.")
                for d in config.data_dirs:
                    d = Path(d)
                    if not d.exists():
                        raise FileNotFoundError(f"FLOGA directory not found: {d}")
                    all_paths.extend(sorted(d.glob("*.pt")))
                self.image_paths = sorted(all_paths)

        # ---------------------------------------------------------
        # ActiveFire post/pre pairs: FLOGA-style split CSV, .tif files
        #   path = data_dir / folder / f"{sample_name}.tif"
        #   folder is ActiveFire_PRE / ActiveFire_POST
        # ---------------------------------------------------------
        elif self.dataset_type in ("activefire_pairs", "activefire_baby"):
            # activefire_baby: aggiunto per il nuovo dataset cross-sensor
            # B12/B11/B8A (vedi build_activefire_baby_split.py). Stesso identico
            # formato CSV (sample_name,folder,label) + cartelle *_PRE/*_POST di
            # activefire_pairs, quindi riusa questo stesso ramo invariato.
            if config.images_csv is None:
                raise ValueError(f"dataset_type='{self.dataset_type}' requires config.images_csv")
            base_root = Path(config.data_dir)
            csv_path = Path(config.images_csv)
            if not csv_path.is_file():
                raise FileNotFoundError(f"ActiveFire CSV not found: {csv_path}")
            print(f"[INFO] dataset_type='{self.dataset_type}', base={base_root}, csv={csv_path}")
            image_paths: List[Path] = []
            with csv_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                expected = {"sample_name", "folder", "label"}
                if not expected.issubset(reader.fieldnames or []):
                    raise ValueError(
                        f"CSV {csv_path} must contain columns {sorted(expected)}, "
                        f"found {reader.fieldnames}"
                    )
                for row in reader:
                    path = base_root / row["folder"] / f"{row['sample_name']}.tif"
                    if not path.is_file():
                        print(f"[WARN] File listed in CSV not found on disk: {path}")
                        continue
                    image_paths.append(path)
            self.image_paths = sorted(image_paths)
            if not self.image_paths:
                raise FileNotFoundError(
                    f"No valid .tif files found from CSV {csv_path} under base {base_root}"
                )

        else:
            raise ValueError(f"Unsupported dataset_type '{config.dataset_type}'.")

        if not self.image_paths:
            raise FileNotFoundError(
                f"No image files discovered for dataset '{config.dataset_type}'"
            )

        self.wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32)

    # -------------------------------------------------------------------------
    # Dataset gathering helpers
    # -------------------------------------------------------------------------
    def _gather_copernicus_tiles(self) -> List[Path]:
        tiles: List[Path] = []
        local_folders = [f for f in self.root_dir.glob("*/*") if f.is_dir()]
        for local_folder in tqdm(local_folders,
                                 desc=f"Scanning Copernicus tiles in {self.root_dir}",
                                 unit="folder"):
            tif_files = sorted(local_folder.glob("*.tif"))
            if tif_files:
                tiles.append(tif_files[0])
        return tiles

    def _gather_spectralearth_tiles(self) -> List[Path]:
        tiles: List[Path] = []
        for tif_path in tqdm(self.root_dir.rglob("*.tif"),
                             desc=f"Scanning SpectralEarth tiles in {self.root_dir}",
                             unit="file"):
            if tif_path.is_file():
                tiles.append(tif_path)
        return sorted(tiles)

    # -------------------------------------------------------------------------
    # Preprocessing shared by all inputs
    # -------------------------------------------------------------------------
    def _finalize(self, tensor: torch.Tensor, path_str: str) -> Dict[str, "torch.Tensor | str"]:
        original_shape = torch.tensor(tensor.shape[-2:], dtype=torch.int)
        tensor = resize(tensor, size=[1024, 1024], interpolation=InterpolationMode.BILINEAR)
        for c in range(tensor.shape[0]):
            band = tensor[c]
            bmin = band.min()
            bmax = band.max()
            if (bmax - bmin) > 0:
                tensor[c] = (band - bmin) / (bmax - bmin)
        return {
            "image": tensor,
            "wavelengths": self.wavelengths.clone(),
            "path": path_str,
            "original_shape": original_shape,
        }

    # -------------------------------------------------------------------------
    # Core dataset interface
    # -------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, "torch.Tensor | str"]:
        path = self.image_paths[index]

        # -----------------------------------------------------------------
        # FLOGA (.pt input)
        # -----------------------------------------------------------------
        if self.dataset_type in ("flogapre", "flogapost", "floga"):
            try:
                tensor = torch.load(path, map_location="cpu").float()
            except Exception as e:
                print(f"❌ Failed to load PT file: {path}   ↳ {e}")
                return self.__getitem__((index + 1) % len(self.image_paths))
            if tensor.ndim != 3:
                raise ValueError(f"{path} has invalid shape {tensor.shape}")
            return self._finalize(tensor, str(path))

        # -----------------------------------------------------------------
        # TIFF datasets (original behavior)
        # -----------------------------------------------------------------
        try:
            array = tifffile.imread(path).astype(np.float32)
        except Exception as e:
            print(f"❌ Skipping corrupted TIFF: {path}\n   ↳ {e}")
            return self.__getitem__((index + 1) % len(self.image_paths))

        if array.ndim == 2:
            array = array[..., None]
        elif array.ndim == 3 and array.shape[0] < array.shape[2]:
            array = np.moveaxis(array, 0, -1)

        tensor = torch.from_numpy(array).permute(2, 0, 1)
        # keep only the first N bands (activefire_pairs -> drop thermal B10/B11)
        if self.keep_bands is not None:
            tensor = tensor[: self.keep_bands]
        return self._finalize(tensor, str(path))


# -----------------------------------------------------------------------------
# Top-level factory
# -----------------------------------------------------------------------------
def create_dataloader(config: BackboneConfig) -> DataLoader:
    wavelengths = np.load(config.wavelengths_path)
    dataset = Dataset(config, wavelengths)

    if config.dataset_type.lower() == "floga":
        source_info = f"FLOGA dirs={config.data_dirs}"
        if config.images_csv is not None:
            source_info += f", csv={config.images_csv}"
    elif config.dataset_type.lower() in ("activefire_pairs", "activefire_baby"):
        source_info = f"ActiveFire base={config.data_dir}, csv={config.images_csv}"
    else:
        source_info = str(config.data_dir)

    print(
        f"Preparing dataset '{config.dataset_type}' from {source_info} | "
        f"tiles: {len(dataset)} | wavelengths shape: {wavelengths.shape}"
    )

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )


__all__ = ["Dataset", "create_dataloader"]

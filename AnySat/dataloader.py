"""Dataset and DataLoader utilities for the AnySat backbone.

The job of this module is to take FLOGA (or other) tiles on disk and turn them
into the dict structure that AnySat expects in `forward`:

    {
        "s2":        Tensor [T, 10, H, W],   # time series, 10 channels, 10m gsd
        "s2_dates":  Tensor [T],             # day of year (0..364)
    }

For FLOGA we have a single date, so T=1 and we use a placeholder DOY.
For other datasets you only need to override the band-permutation and dates.

The 4 main steps inside __getitem__ are:
    1) Load tile from .pt or .tif as a [C_in, H_in, W_in] float tensor
    2) Resize to img_size (e.g. 60 px → 600 m at 10 m/pixel)
    3) Reorder/expand bands to AnySat S2 order (9 → 10 channels)
    4) Normalise with (x - mean) / std, then add T=1 axis and a date tensor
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
# [MOD-L8] import del builder condiviso
from modality_input import builder_from_config


class AnySatDataset(TorchDataset):
    """Loads tiles and converts them into AnySat-ready dictionaries."""

    def __init__(self, config: BackboneConfig) -> None:
        self.config = config
        self.dataset_type = config.dataset_type.lower()

        # --- discover file list ---------------------------------------------
        if self.dataset_type == "floga":
            self.image_paths: List[Path] = self._gather_floga_paths()
        # [MOD-L8] aggiunti activefire_baby_l8 e activefire_l8 alla lista
        # [MOD-3B] + activefire_3b_pairs / activefire_3b_l8 (stesso formato)
        elif self.dataset_type in ("activefire_pairs", "activefire_baby_pairs",
                                   "activefire_baby_l8", "activefire_baby_l8_hwc",
                                   "activefire_l8",
                                   "activefire_3b_pairs", "activefire_3b_l8",
                                   "activefire_geo8b_l8"):  # [MOD-8B] stesso formato
            # Stesso formato di CSV/cartelle FLOGA-style per entrambi i preset
            # (activefire_pairs = 10 bande Landsat; activefire_baby_pairs = 3
            # bande SWIR2/SWIR1/NIR). Cambia solo cosa c'e' scritto in
            # config.py (n_input_bands, band_map, paths), non il gathering.
            self.image_paths = self._gather_activefire_paths()
        elif self.dataset_type in ("flogapre", "flogapost"):
            if config.data_dir is None:
                raise ValueError(f"data_dir required for {self.dataset_type}")
            self.image_paths = sorted(Path(config.data_dir).glob("*.pt"))
        else:
            raise NotImplementedError(
                f"Dataset type '{self.dataset_type}' not yet supported by the "
                f"AnySat backbone. Add a branch in AnySatDataset.__init__."
            )

        # [MOD-L8] --skip-existing di main.py: salta i tile gia' estratti
        # (riprendere un'estrazione interrotta o dividerla su piu' GPU).
        skip_dir = getattr(config, "skip_existing_dir", None)
        if skip_dir is not None:
            before = len(self.image_paths)
            self.image_paths = [p for p in self.image_paths
                                if not (Path(skip_dir) / f"{p.stem}.pt").is_file()]
            print(f"[INFO] skip-existing: {before - len(self.image_paths)} tile gia' "
                  f"estratti in {skip_dir}, ne restano {len(self.image_paths)}")
            if not self.image_paths:
                print("[INFO] Niente da fare: tutti i tile sono gia' estratti.")
                raise SystemExit(0)

        if not self.image_paths:
            raise FileNotFoundError(
                f"No image files discovered for dataset '{config.dataset_type}'"
            )

        # [MOD-L8] se modality != s2 usa il builder (e salta la parte s2)
        # --- modalita' nativa (es. 'l8'): tutto il preprocessing e' nel
        #     builder condiviso con lo script di training; il percorso s2
        #     sotto resta invariato.
        self.builder = None
        if getattr(config, "modality", "s2") != "s2":
            self.builder = builder_from_config(config)
            print(f"[INFO] Input AnySat: {self.builder.describe()}")
            return

        # --- normalisation stats (10-channel S2) ----------------------------
        mean, std = get_s2_norm_stats(config.s2_mean, config.s2_std)
        # Shapes: [10, 1, 1] so broadcasting works against [10, H, W]
        self.s2_mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.s2_std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        # --- band permutation ------------------------------------------------
        # floga_to_s2_band_map[i] tells which FLOGA channel goes into AnySat
        # S2 slot i. Length must be 10.
        if len(config.floga_to_s2_band_map) != 10:
            raise ValueError(
                f"floga_to_s2_band_map must have length 10; got "
                f"{len(config.floga_to_s2_band_map)}"
            )
        self.band_map = torch.tensor(config.floga_to_s2_band_map, dtype=torch.long)

    # ------------------------------------------------------------------------
    # File discovery
    # ------------------------------------------------------------------------
    def _gather_floga_paths(self) -> List[Path]:
        """Collect FLOGA .pt files, optionally filtered through a CSV split."""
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

        # No CSV: enumerate all .pt under both directories
        print("[INFO] No images_csv given; scanning FLOGA_PRE + FLOGA_POST")
        all_paths: List[Path] = []
        for d in cfg.data_dirs:
            d = Path(d)
            if not d.exists():
                raise FileNotFoundError(f"FLOGA directory not found: {d}")
            all_paths.extend(sorted(d.glob("*.pt")))
        return sorted(all_paths)

    def _gather_activefire_paths(self) -> List[Path]:
        """Collect ActiveFire .tif files from the FLOGA-style split CSV.

        path = data_dir / folder / f"{sample_name}.tif"
        (folder = ActiveFire_PRE / ActiveFire_POST, oppure
         ActiveFire_baby_PRE / ActiveFire_baby_POST per il preset baby)

        Usata sia da "activefire_pairs" (10 bande) sia da
        "activefire_baby_pairs" (3 bande): il CSV/i path cambiano solo
        tramite config.data_dir / config.images_csv, la logica e' identica.
        """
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

    # ------------------------------------------------------------------------
    # Core dataset interface
    # ------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_raw_tile(self, path: Path) -> torch.Tensor:
        """Load a tile as float tensor [C, H, W]."""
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
        """Reorder/duplicate real bands into AnySat's fixed 10-slot S2 layout.

        Nonostante il nome (storico, dai tempi di FLOGA 9->10), questo metodo
        e' generico: legge config.n_input_bands canali reali in ingresso e li
        rimappa nei 10 slot secondo config.floga_to_s2_band_map (band_map),
        duplicando dove serve. Usato per FLOGA (9->10), activefire_pairs
        (10->10 con red-edge duplicate) e activefire_baby_pairs (3->10, con
        8 slot su 10 duplicati dalla stessa banda NIR: vedi il commento in
        config.py su quanto questa approssimazione sia piu' grossolana in
        questo caso).

        Input  shape: [n_input_bands, H, W]
        Output shape: [10, H, W] con ordine AnySat S2
            [B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12]

        Se config.band_fill_mode == "mean" e config.neutral_fill_slots non e'
        vuoto, gli slot in quella lista vengono SOVRASCRITTI con la media di
        canale (config.s2_mean) invece di tenere la banda reale duplicata: a
        valle, dopo (x-mean)/std, diventano ~0 (riempimento "neutro") anziche'
        iniettare una correlazione artificiale forte fra piu' slot identici.
        Per i preset esistenti (floga, activefire_pairs) neutral_fill_slots e'
        None di default -> nessun cambio di comportamento.
        """
        if tensor.shape[0] != self.config.n_input_bands:
            raise ValueError(
                f"Expected {self.config.n_input_bands} input bands; got "
                f"{tensor.shape[0]} (path={tensor.shape})"
            )
        # tensor[band_map] picks rows by index, producing a [10, H, W] tensor.
        # Indicizzazione avanzata -> SEMPRE una copia nuova, mai una view sul
        # tensore originale: e' sicuro modificare "out" in-place qui sotto.
        out = tensor[self.band_map]

        if self.config.band_fill_mode == "mean" and self.config.neutral_fill_slots:
            mean_flat = self.s2_mean.view(-1)  # [10]
            for slot in self.config.neutral_fill_slots:
                out[slot] = mean_flat[slot]

        return out

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        path = self.image_paths[index]
        try:
            tensor = self._load_raw_tile(path)
        except Exception as exc:
            print(f"[WARN] Failed reading {path}: {exc!r}")
            return None  # filtered by collate_skip_none

        if self.builder is not None:
            # [MOD-L8] percorso l8: tutto il preprocessing nel builder
            sample = self.builder(tensor)
            sample["path"] = str(path)
            return sample

        # --- (1) Resize to img_size × img_size at S2-native scale -----------
        # FLOGA on disk is at floga_gsd (20 m). To present the tile at AnySat's
        # native S2 resolution of 10 m we want a pixel count that, multiplied
        # by 10 m, equals the geographic extent. If the disk tile is HxW at
        # 20 m and we resize to img_size at 10 m, we effectively up-sample by
        # 2x. For the first run we simply resize to a fixed target.
        tensor = resize(
            tensor,
            size=[self.config.img_size, self.config.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # --- (2) Reorder + pad bands to AnySat S2 layout (9 → 10) -----------
        tensor = self._permute_bands_9_to_10(tensor)

        # --- (3) Normalise with S2 mean/std (broadcasting on [10, H, W]) ---
        tensor = (tensor - self.s2_mean) / self.s2_std

        # --- (4) Add time axis (T=1) and a placeholder day-of-year ---------
        #     AnySat expects s2 as [T, 10, H, W] and s2_dates as [T].
        tensor = tensor.unsqueeze(0)        # [1, 10, H, W]
        date = torch.tensor([120], dtype=torch.long)  # ~end of April

        return {
            "s2": tensor,
            "s2_dates": date,
            "path": str(path),
        }


# -----------------------------------------------------------------------------
# Collate / DataLoader helpers
# -----------------------------------------------------------------------------
def collate_skip_none(batch):
    """Drop None entries (corrupted files) and collate the rest."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    # AnySat wants per-modality stacking, which default_collate handles for
    # tensors with identical shapes. For time series this stacks along dim 0.
    # The result is:
    #   s2:        [B, T, 10, H, W]
    #   s2_dates:  [B, T]
    #   path:      list[str]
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
    dataset = AnySatDataset(config)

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


__all__ = ["AnySatDataset", "create_dataloader", "collate_skip_none"]

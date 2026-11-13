"""Static configuration for Copernicus-FM backbone extraction (HyperFree style)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

from utils.spectral_meta import get_spectral_metadata

# Dataset selector
DATASET = "activefire_pairs"

# Default output directory (matches HyperFree style)

#OUTPUT_DIR = Path("/data/datasets/ndepalma/Copernicus-FM/baseline_repro_copernicus")
#OUTPUT_DIR = Path("/data/datasets/ndepalma/patchcore/features/floga_matteo_finetuned")

# Resolve spectral metadata once (no external files)
WAVELENGTHS, BANDWIDTHS = get_spectral_metadata(DATASET)


@dataclass
class BackboneConfig:
    dataset_type: str
    data_dir: Optional[Path] = None
    data_dirs: Optional[List[Path]] = None

    # NEW: Optional CSV listing which FLOGA samples to process (train/val/test split)
    images_csv: Optional[Path] = None

    gsd_meters: Optional[float] = None
    wavelengths_path: Optional[Path] = None
    bandwidth_path: Optional[Path] = None

    #checkpoint_path: Path = Path("ckpt/copernicus_floga_semisupervised_best_fourthrun.pt") #CopernicusFM_ViT_base_varlang_e100.pth
    #checkpoint_path: Path = Path("/data/datasets/ndepalma/ckpt_matteo_repro/copernicus_floga_semisupervised_best.pt")
    #checkpoint_path: Path = Path("/data/datasets/ndepalma/Copernicus-FM/ckpt/copernicus_floga_semisupervised_best.pt")
    #checkpoint_path: Path = Path("/data/datasets/Copernicus-FM/ckpt/copernicus_floga_semisupervised_best_fourthrun.pt")
    # --- FROZEN base Copernicus (variante frozen ActiveFire) ---
    #checkpoint_path: Path = Path("/data/datasets/Copernicus-FM/ckpt/CopernicusFM_ViT_base_varlang_e100.pth")
    # --- FINETUNED su ActiveFire (variante finetuned, ATTIVA) ---
    checkpoint_path: Path = Path("/data/datasets/ndepalma/Copernicus-FM/ckpt/copernicus_activefire_semisupervised_best.pt")
    #checkpoint_path: Path = Path("/data/datasets/ndepalma/Copernicus-FM/ckpt_matteo_margin100/copernicus_floga_semisupervised_best.pt")
    #output_dir: Path = OUTPUT_DIR
    #output_dir: Path = Path("Extracted_Features/baseline_repro_copernicus")
    #output_dir: Path = Path("/data/datasets/ndepalma/patchcore/features/baseline_copernicus_nuovi_split")
    #output_dir: Path = Path("/data/datasets/ndepalma/patchcore/features/finetuned_copernicus_margin100")
    #output_dir: Path = Path("/data/datasets/ndepalma/patchcore/features/activefire_frozen_copernicus")
    # --- FINETUNED ActiveFire (ATTIVA) ---
    output_dir: Path = Path("/data/datasets/ndepalma/patchcore/features/activefire_finetuned_copernicus")


    batch_size: int = 4
    num_workers: int = 0
    pin_memory: bool = False

    img_size: int = 224
    vit_patch_size: int = 16
    device: str = "cuda:0"

    input_mode: str = "spectral"
    kernel_size: int = 16
    feature_block_index: int = 11
    output_grid_size: str = "4x4"  # "native" or "4x4"


# Dataset presets (paths and metadata)
_DATASET_DEFAULTS = {
    "activefire": {
        "data_dir": Path("../ActiveFire/Asia_NoThermal"),
        "gsd_meters": 30.0,
    },
    # ActiveFire post/pre pairs, FLOGA-style split (make_split.py).
    #   data_dir   = split root containing ActiveFire_PRE/ and ActiveFire_POST/
    #   images_csv = one of images_{train,val,test}_semisupervised.csv
    #   the dataloader keeps the first 8 bands (drops thermal B10/B11).
    "activefire_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire"),
        "gsd_meters": 30.0,
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"),
    },
    # NUOVO: ActiveFire_baby, stesso dataset "FLOGA-style" gia' usato dal
    # backbone HyperFree in questa sessione (build_activefire_baby_split.py
    # traduce ActiveFire_baby/manifest.csv nella stessa struttura
    # ActiveFire_baby_PRE/ + ActiveFire_baby_POST/ + CSV di split, condivisa
    # da "tutta la pipeline" per costruzione, quindi va bene riusare lo stesso
    # data_dir gia' verificato per HyperFree). gsd_meters=30.0 gia' verificato
    # (manifest.csv -> tutti sample LC08_* = Landsat-8, risoluzione nativa 30m
    # su tutte e 3 le bande B12/B11/B8A). Solo 3 bande (non 8 come
    # activefire_pairs): i wavelengths corrispondenti sono in
    # utils/spectral_meta.py sotto "activefire_baby".
    "activefire_baby": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
        "gsd_meters": 30.0,
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
    },
    # [MOD-8B] ActiveFire geomatched a 8 bande (build_activefire_geomatched_8bands.py):
    # stessi sample, split, etichette e PRE di activefire_baby, ma con le 8 bande
    # Landsat-8 non termiche [B1, B2, B3, B4, B5, B6, B7, B9] (wavelengths in
    # utils/spectral_meta.py, stessi valori di activefire_pairs). Nessun taglio di
    # bande: sono gia' 8 su disco. Stessa normalizzazione (min-max per banda).
    "activefire_geo8b": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_geomatched_8b"),
        "gsd_meters": 30.0,
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_geomatched_8b/images_test_semisupervised.csv"),
    },
    "hyperseg": {
        "data_dir": Path("../HyperSeg/HyperSeg_Full"),
        "gsd_meters": 3.3,
    },
    "hyperseg8bands": {
        "data_dir": Path("../HyperSeg/HyperSeg_8bands"),
        "gsd_meters": 3.3,
    },
    "spectralearth": {
        "data_dir": Path("../spectralearth/enmap_subset"),
        "gsd_meters": 30.0,
    },
    "spectralearth7bands": {
        "data_dir": Path("../SpectralEarth/enmap_subset_7bands"),
        "gsd_meters": 30.0,
    },
    "copernicuspretrain": {
        "data_dir": Path("../CopernicusPretrain/raw_geotiffs_220k_aligned/s2_toa_mix/images"),
        "gsd_meters": 10.0,
    },
    "flogapre": {
        "data_dir": Path("../FLOGA/FLOGA_PRE"),
        "gsd_meters": 20.0,
    },
    "flogapost": {
        "data_dir": Path("../FLOGA/FLOGA_POST"),
        "gsd_meters": 20.0,
    },
    "floga": {
        "data_dirs": [
            Path("/data/datasets/FLOGA/FLOGA_PRE"),
            Path("/data/datasets/FLOGA/FLOGA_POST"),
    ],
        "gsd_meters": 20.0,

        # NEW: default CSV (change to train/val/test as needed)
        #"images_csv": Path("/data/datasets/FLOGA/finetuning data/floga_splits/images_test_semisupervised.csv"),
        "images_csv": Path("/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"),
    },
}


def build_config(dataset: str = DATASET) -> BackboneConfig:
    key = dataset.lower()
    if key not in _DATASET_DEFAULTS:
        raise ValueError(f"Unsupported dataset '{dataset}'")
    defaults = _DATASET_DEFAULTS[key]

    if key == "floga":
        return BackboneConfig(
            dataset_type=key,
            data_dir=None,
            data_dirs=defaults["data_dirs"],
            images_csv=defaults.get("images_csv", None),
            gsd_meters=defaults["gsd_meters"],
            wavelengths_path=None,
            bandwidth_path=None,
        )

    return BackboneConfig(
        dataset_type=key,
        data_dir=defaults["data_dir"],
        data_dirs=None,
        images_csv=defaults.get("images_csv", None),
        gsd_meters=defaults["gsd_meters"],
        wavelengths_path=None,
        bandwidth_path=None,
    )


DEFAULT_CONFIG = build_config()
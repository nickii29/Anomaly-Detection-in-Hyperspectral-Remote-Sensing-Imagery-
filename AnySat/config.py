"""Static configuration for AnySat backbone extraction (HyperFree style)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple


# -----------------------------------------------------------------------------
# Dataset selector (which preset to use by default)
# -----------------------------------------------------------------------------
DATASET = "activefire_pairs"

#OUTPUT_DIR = Path("/home/ndepalma/anysat_features")
#OUTPUT_DIR = Path("/home/ndepalma/anysat_features_frozen")
#OUTPUT_DIR = Path("/home/ndepalma/anysat_features_finetuned_subspacead")
#OUTPUT_DIR = Path("/data/datasets/ndepalma/patchcore/features/activefire_frozen_anysat")
# --- ActiveFire finetuned (ATTIVA) ---
OUTPUT_DIR = Path("/data/datasets/ndepalma/patchcore/features/activefire_finetuned_anysat")
@dataclass
class BackboneConfig:
    """Configuration for the AnySat feature-extraction backbone."""

    # -------- Dataset / paths --------
    dataset_type: str = "floga"
    data_dir: Optional[Path] = None
    data_dirs: Optional[List[Path]] = None
    images_csv: Optional[Path] = None

    # Output directory (per-mode subfolders are created automatically)
    output_dir: Path = OUTPUT_DIR

    # -------- Model / checkpoint --------
    # AnySat is loaded via torch.hub by default. Setting a local_ckpt path lets
    # you point to a checkpoint downloaded manually (skips network access).
    model_size: str = "base"          # 'base', 'small', 'tiny' (only 'base' has public weights)
    flash_attn: bool = False           # set True only if flash-attn is installed
    # --- FROZEN base AnySat ---
    #local_ckpt: Optional[Path] = Path("/data/datasets/ndepalma/AnySat/ckpt/AnySat.pth")
    # --- FINETUNED su ActiveFire (variante finetuned, ATTIVA) ---
    local_ckpt: Optional[Path] = Path("/data/datasets/ndepalma/AnySat/ckpt/anysat_activefire_semisupervised_best.pt")
    #local_ckpt: Optional[Path] = Path("/home/ndepalma/anysat_ckpt/anysat_floga_semisupervised_best.pt")
      # -------- Input characteristics --------
    # For FLOGA: 9 S2-like bands. We pad to 10 to match AnySat's S2 projector.
    n_input_bands: int = 9             # bands in the .pt files on disk
    # Order of FLOGA bands by central wavelength (nm):
    #   [490, 560, 665, 705, 740, 783, 1610, 2190, 865]
    #   i.e.  [B2,  B3,  B4,  B5,  B6,  B7,  B11,  B12,  B8a]
    # Target AnySat S2 ordering (10 channels):
    #   [B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12]  → indices 0..9
    # We map FLOGA indices to AnySat S2 slots; for missing B8 we duplicate B8a.
    floga_to_s2_band_map: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 8, 6, 7)
    # ^ Position i in this tuple = which FLOGA channel goes into AnySat S2 slot i.
    #   Slot 6 (B8, 842nm) is filled by duplicating FLOGA's B8a (index 8).

    # Native S2 resolution in metres/pixel
    s2_native_gsd: float = 10.0
    # FLOGA tiles' GSD in metres/pixel BEFORE any resize (i.e. on disk)
    floga_gsd: float = 20.0
    # Target spatial size to which we resample tiles before AnySat
    img_size: int = 128                 # in pixels (at S2 native 10m → 600m tile)

    # -------- AnySat forward parameters --------
    # Patch size in METRES (must be multiple of 10). AnySat's docs suggest
    # keeping the number of patches per tile under ~1024.
    patch_size_m: int = 160
    # Which outputs to extract. The script supports doing both in one pass.
    extract_modes: Tuple[str, ...] = ("patch",)
    # For 'dense' output, which modality drives the sub-patch grid
    output_modality: str = "s2"

    # -------- DataLoader --------
    batch_size: int = 1
    num_workers: int = 8
    pin_memory: bool = False

    # -------- Device --------
    device: str = "cuda:0"

    # -------- Normalisation --------
    # If a (mean, std) pair is provided, it is used; otherwise we fall back to
    # the DOFA Sentinel-2 statistics (good first approximation for L2A SR×10000).
    # Both vectors must be length 10 (AnySat S2 expects 10 channels).
    s2_mean: Optional[List[float]] = (398.5874, 457.2167, 450.8702, 647.9211, 1052.6575, 1196.9635, 1298.8552, 1298.8552, 1073.1852, 719.1086)
    s2_std:  Optional[List[float]] = (297.7572, 390.4381, 482.2267, 630.9541, 1091.5735, 1274.4237, 1394.2453, 1394.2453, 1166.8299, 799.2681)


# -----------------------------------------------------------------------------
# Per-dataset defaults
# -----------------------------------------------------------------------------
_DATASET_DEFAULTS = {
    "floga": {
        "data_dirs": [
            Path("/data/datasets/FLOGA/FLOGA_PRE"),
            Path("/data/datasets/FLOGA/FLOGA_POST"),
        ],
        "images_csv": Path("/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"),
        "n_input_bands": 9,
        "floga_gsd": 20.0,
    },
    # ActiveFire post/pre pairs, FLOGA-style split (make_split.py).
    # I .tif hanno 10 bande Landsat: [B1,B2,B3,B4,B5,B6,B7,B9,B10,B11] (idx 0..9).
    # Mappo per vicinanza di lunghezza d'onda nei 10 slot S2 di AnySat
    # [B2,B3,B4,B5,B6,B7,B8,B8a,B11,B12]. Landsat non ha le red-edge (S2 B5/B6/B7):
    # le riempio con la banda piu' vicina (rosso idx3 / NIR idx4). Le termiche
    # (idx 8,9) non vengono usate.
    "activefire_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"),
        "n_input_bands": 10,
        "floga_gsd": 30.0,
        "band_map": (1, 2, 3, 3, 3, 4, 4, 4, 5, 6),
        # NOTE: AnySat's "s2" modality has no per-call resolution override, so
        # resizing to img_size=128 (class default, same as FLOGA) makes this
        # tile's effective GSD ~60 m/pixel instead of the assumed 10 m/pixel
        # (6x mismatch). A geometrically-correct fix exists (resize to 768px
        # so 10 m/pixel is actually true) but was intentionally NOT applied:
        # it multiplies compute/VRAM for the patch embedding and this server
        # could not run it. Left as a known, documented limitation.
    },
}


def build_config(dataset: str = DATASET) -> BackboneConfig:
    """Build a BackboneConfig from a per-dataset preset name."""
    key = dataset.lower()
    if key not in _DATASET_DEFAULTS:
        raise ValueError(f"Unsupported dataset '{dataset}' for AnySat backbone")

    defaults = _DATASET_DEFAULTS[key]

    if key == "floga":
        return BackboneConfig(
            dataset_type=key,
            data_dir=None,
            data_dirs=defaults["data_dirs"],
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],
            floga_gsd=defaults["floga_gsd"],
        )

    if key == "activefire_pairs":
        return BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],
            floga_gsd=defaults["floga_gsd"],
            floga_to_s2_band_map=defaults["band_map"],
            # normalizzazione calcolata su ActiveFire train con
            # compute_activefire_s2_stats.py (scala DN Landsat).
            s2_mean=[10252.8167, 9809.5920, 9584.8068, 9584.8068, 9584.8068,
                     16065.9448, 16065.9448, 16065.9448, 13223.7437, 10230.2016],
            s2_std=[4108.1304, 4129.4925, 4548.3382, 4548.3382, 4548.3382,
                    6015.0243, 6015.0243, 6015.0243, 4990.0337, 4244.5556],
        )

    raise NotImplementedError(f"No build branch for dataset '{key}'")


DEFAULT_CONFIG = build_config()

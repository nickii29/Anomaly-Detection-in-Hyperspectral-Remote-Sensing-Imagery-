"""Static configuration for UniverSat backbone extraction (AnySat/HyperFree style).

IMPORTANTE — differenza concettuale vs AnySat
---------------------------------------------
UniverSat NON e' un modello a proiettore fisso come AnySat: e' "spectral-agnostic"
(wavelength-conditioning reale, come HyperFree/Copernicus-FM). Gli si passano le
lunghezze d'onda come override e lui gestisce qualunque numero di bande, senza
padding ne' duplicazione di red-edge.

Percio' per ActiveFire (Landsat, 8 bande no-thermal) NON usiamo piu' la modalita'
"s2" a 10 slot con red-edge inventate. Usiamo la modalita' SNAPSHOT con override
spettrale, esattamente come in extract_universat_hyperseg.py:

    data = {key: [B, C, H, W]}                      # niente dimensione temporale
    feats, _ = model.encode(
        data, patch_size=..., output_grid=G,
        wavelengths={key: wl_um},                   # centri banda reali (micrometri)
        input_res={key: gsd_m},                     # risoluzione reale (m/pixel)
        subpatches={key: 1},
    )

Il ramo FLOGA (Sentinel-2, modalita' "s2" con date) resta invariato.
"""

from __future__ import annotations

import os

# Cache di HuggingFace (pesi di UniverSat) su /data invece che in
# ~/.cache/huggingface: /home e' una partizione condivisa che si riempie
# (errore "No space left on device"). Va impostata qui, prima che qualunque
# modulo importi huggingface_hub: config.py e' il primo import sia di main.py
# sia dello script di fine-tuning. setdefault -> se HF_HOME e' gia' impostata
# da riga di comando, vince quella.
os.environ.setdefault("HF_HOME", "/data/datasets/ndepalma/hf_home")

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple, Dict


DATASET = "activefire_pairs"

# --- FROZEN ActiveFire (ATTIVA) ---
OUTPUT_DIR = Path("/data/datasets/ndepalma/patchcore/features/activefire_frozen_universat")
# --- FINETUNED ActiveFire (attiva quando estrai le feature finetunate) ---
#OUTPUT_DIR = Path("/data/datasets/ndepalma/patchcore/features/activefire_finetuned_universat")


# Lunghezze d'onda (nm) delle 8 bande Landsat-8 NO-THERMAL, nell'ordine con cui
# stanno sul .tif (prime 8 bande): [B1,B2,B3,B4,B5,B6,B7,B9(cirrus)].
# Stessi valori usati da HyperFree (wavelengths_landsat8_no_thermal.npy).
_LANDSAT8_NO_THERMAL_NM: Tuple[float, ...] = (443.0, 482.5, 562.5, 655.0,
                                              865.0, 1610.0, 2200.0, 1375.0)

# ActiveFire_baby: 3 bande reali su disco, nell'ordine [B12, B11, B8A].
# Sono le bande Landsat-8 B7 (SWIR2), B6 (SWIR1), B5 (NIR) -- nota AI4SEC:
# "centro di banda allineato a quello di B12/B11/B8A di Sentinel-2 entro 10 nm".
# Stessi valori (nm) delle corrispondenti bande in _LANDSAT8_NO_THERMAL_NM.
_ACTIVEFIRE_BABY_NM: Tuple[float, ...] = (2200.0, 1610.0, 865.0)


@dataclass
class BackboneConfig:
    """Configuration for the UniverSat feature-extraction backbone."""

    # -------- Dataset / paths --------
    dataset_type: str = "floga"
    data_dir: Optional[Path] = None
    data_dirs: Optional[List[Path]] = None
    images_csv: Optional[Path] = None

    output_dir: Path = OUTPUT_DIR

    # -------- Model / checkpoint --------
    hf_repo_id: str = "g-astruc/UniverSat"
    universat_repo_path: Optional[Path] = Path("/home/ndepalma/UniverSat")

    # Checkpoint FINETUNATO: se None -> estrazione FROZEN (from_pretrained).
    checkpoint_path: Optional[Path] = None

    # -------- Modality registry key --------
    # Per FLOGA/Sentinel-2 usiamo "s2" (10 canali canonici, con date).
    # Per ActiveFire usiamo una chiave GENERICA ("ms") + override spettrale:
    # UniverSat la tratta come un "sensore mai visto" e si condiziona sulle
    # wavelengths reali passate a encode(). NIENTE mappa a 10 slot S2.
    modality_key: str = "s2"

    # -------- Spectral override (UniverSat spectral-agnostic mode) --------
    # Quando True, il forward usa la modalita' SNAPSHOT con wavelengths/input_res/
    # subpatches (nessuna dimensione temporale, nessuna banda "s2" fissa).
    use_spectral_override: bool = False
    # Centri banda in MICROMETRI, uno per canale di input (ordine sul disco).
    wavelengths_um: Optional[Tuple[float, ...]] = None
    # Risoluzione EFFETTIVA in metri/pixel dopo il resize a img_size.
    input_res_m: Optional[float] = None
    # Fattore di scala sui pixel (DN -> ~riflettanza), come extract_universat_hyperseg.
    pixel_scale: float = 1.0

    # -------- Input characteristics (FLOGA on disk: 9 bands) --------
    n_input_bands: int = 9
    # Mappa FLOGA(9) -> "s2"(10). Usata SOLO nel ramo FLOGA.
    floga_to_s2_band_map: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 8, 6, 7)

    s2_native_gsd: float = 10.0
    floga_gsd: float = 20.0
    img_size: int = 128  # pixels

    # -------- UniverSat forward parameters --------
    # patch_size in METRI. Con img_size=128 @ input_res_m=60 -> tile 7680 m;
    # patch_size_m=960 -> 8 patch/lato = output_grid 8 (una token per patch).
    patch_size_m: int = 160
    extract_modes: Tuple[str, ...] = ("patch",)
    output_grid: Dict[str, int] = None  # riempito in __post_init__ o build_config

    def __post_init__(self):
        if self.output_grid is None:
            n_patches_side = max(
                1, self.img_size // (self.patch_size_m // int(self.s2_native_gsd))
            )
            self.output_grid = {
                "patch": n_patches_side,
                "dense": self.img_size,
            }

    # -------- DataLoader --------
    batch_size: int = 1
    num_workers: int = 8
    pin_memory: bool = False

    # -------- Device --------
    device: str = "cuda:0"

    # -------- Normalisation (SOLO ramo FLOGA / modalita' "s2") --------
    s2_mean: Optional[List[float]] = (398.5874, 457.2167, 450.8702, 647.9211, 1052.6575, 1196.9635, 1298.8552, 1298.8552, 1073.1852, 719.1086)
    s2_std:  Optional[List[float]] = (297.7572, 390.4381, 482.2267, 630.9541, 1091.5735, 1274.4237, 1394.2453, 1394.2453, 1166.8299, 799.2681)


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
    # ActiveFire post/pre pairs: 8 bande Landsat REALI (no-thermal) con override
    # spettrale. NIENTE mappa a 10 slot S2, NIENTE red-edge inventate.
    "activefire_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"),
        "n_input_bands": 8,
        "floga_gsd": 30.0,   # risoluzione nativa Landsat
    },
    # ActiveFire_baby: 3 bande reali [B12, B11, B8A] in RIFLETTANZA (~0-1,
    # verificato sui dati: min 0.08, max 0.99), NON in DN come activefire_pairs.
    "activefire_baby_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
        "n_input_bands": 3,
        "floga_gsd": 30.0,   # Landsat-8, tile nativi 256 px
    },
}


def build_config(dataset: str = DATASET) -> BackboneConfig:
    key = dataset.lower()
    if key not in _DATASET_DEFAULTS:
        raise ValueError(f"Unsupported dataset '{dataset}' for UniverSat backbone")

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
        # img_size=128 su tile Landsat nativi 256px @30m -> risoluzione effettiva
        # 30 * 256/128 = 60 m/pixel. patch_size_m=960 -> tile 7680m / 960 = 8
        # patch per lato = output_grid 8 (coerente con gli altri backbone).
        img_size = 128
        native_gsd = defaults["floga_gsd"]      # 30 m
        native_size = 256                        # tile ActiveFire nativi
        input_res_m = native_gsd * native_size / img_size   # 60 m effettivi
        cfg = BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],   # 8
            floga_gsd=native_gsd,
            img_size=img_size,
            modality_key="ms",                          # sensore generico
            use_spectral_override=True,
            wavelengths_um=tuple(w / 1000.0 for w in _LANDSAT8_NO_THERMAL_NM),
            input_res_m=input_res_m,
            pixel_scale=1e-4,                           # DN -> ~riflettanza
            patch_size_m=960,
        )
        # output_grid esplicito (indipendente da s2_native_gsd, qui non si usa "s2")
        cfg.output_grid = {"patch": 8, "dense": img_size}
        return cfg

    if key == "activefire_baby_pairs":
        # Stessa geometria di activefire_pairs (tile 256 px @30 m -> resize 128 px
        # -> 60 m/pixel effettivi; patch 960 m -> griglia 8x8). Cambiano solo:
        #   - 3 bande reali con le loro lunghezze d'onda (niente duplicazioni:
        #     UniverSat e' spectral-agnostic, a differenza di AnySat);
        #   - pixel_scale = 1.0, perche' i dati sono gia' in riflettanza.
        img_size = 128
        native_gsd = defaults["floga_gsd"]      # 30 m
        native_size = 256
        input_res_m = native_gsd * native_size / img_size   # 60 m effettivi
        cfg = BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],   # 3
            floga_gsd=native_gsd,
            img_size=img_size,
            modality_key="ms",
            use_spectral_override=True,
            wavelengths_um=tuple(w / 1000.0 for w in _ACTIVEFIRE_BABY_NM),
            input_res_m=input_res_m,
            pixel_scale=1.0,                            # gia' riflettanza
            patch_size_m=960,
        )
        cfg.output_grid = {"patch": 8, "dense": img_size}
        return cfg

    raise NotImplementedError(f"No build branch for dataset '{key}'")


DEFAULT_CONFIG = build_config()

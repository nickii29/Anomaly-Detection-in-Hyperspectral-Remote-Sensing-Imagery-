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
    # [MOD-GRID] griglia NATIVA richiesta per le feature 'patch' (es. 4 -> 4x4).
    # Non va scritta a mano: la imposta apply_patch_grid() (main.py / training
    # con --grid G), che sceglie patch_size_m in modo che la griglia LATENTE di
    # UniverSat sia GxG e mette output_grid['patch'] = G (nessun ricampionamento
    # interno). model.py controlla a ogni forward che sia davvero cosi'.
    # None = nessun controllo (comportamento di prima).
    patch_grid: Optional[int] = None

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


# -----------------------------------------------------------------------------
# [MOD-GRID] patch size e griglia di UniverSat sempre coerenti
# -----------------------------------------------------------------------------
# In UniverSat ci sono DUE griglie:
#   - latente: quella su cui lavora il transformer, decisa dalla patch size
#     (lato = img_size // (patch_size_m / res) pixel per patch);
#   - di uscita: output_grid, scelta liberamente; se e' diversa dalla latente
#     il modello ricampiona (Bilinear_out + cross-attention sui sub-patch).
# Per avere una griglia NATIVA GxG bisogna cambiare la patch size e mettere
# output_grid = G. Prima output_grid era scritto a mano (8) nei preset
# ActiveFire: cambiando solo patch_size_m UniverSat avrebbe ricampionato da 4x4
# a 8x8 senza dare errori. Le funzioni sotto evitano questo caso.

# Scala massima (patch_size_m / 10) e sub-patch per patch visti in pre-training
# (configs/dataset/GeoPlexv2.yaml: input_scales max 16 = 160 m, cioe' 16x16
# pixel S2 a 10 m). Oltre si estrapola: si puo' fare, va dichiarato in tesi.
UNIVERSAT_MAX_PRETRAIN_SCALE = 16
UNIVERSAT_MAX_PRETRAIN_PATCH_PX = 16


def input_res_m_of(config: BackboneConfig) -> float:
    """Risoluzione (m/pixel) con cui UniverSat legge il tile.

    Override spettrale (ActiveFire): config.input_res_m (60 m dopo il resize).
    Modalita' registrata 's2' (FLOGA): 10 m (modality_registry.INPUT_RES['s2']).
    """
    if config.use_spectral_override:
        return float(config.input_res_m)
    return float(config.s2_native_gsd)


def native_patch_grid(config: BackboneConfig) -> int:
    """Lato della griglia LATENTE, calcolato come hubconf.encode()/to_scale()."""
    res = input_res_m_of(config)
    patch_px = max(int((config.patch_size_m / 10) * 10 / res), 1)
    return max(int(config.img_size) // patch_px, 1)


def set_patch_size(config: BackboneConfig, patch_size_m) -> None:
    """Imposta patch_size_m e riallinea output_grid['patch'] alla griglia latente."""
    res = input_res_m_of(config)
    patch_px = patch_size_m / res
    if patch_px != int(patch_px) or int(patch_px) < 1:
        raise ValueError(f"[MOD-GRID] patch_size_m={patch_size_m} m non e' un numero "
                         f"intero di pixel a {res:g} m/pixel")
    if int(config.img_size) % int(patch_px) != 0:
        raise ValueError(f"[MOD-GRID] img_size={config.img_size} px non divisibile per "
                         f"{int(patch_px)} px di patch: la griglia non sarebbe esatta")
    config.patch_size_m = int(patch_size_m) if patch_size_m == int(patch_size_m) else patch_size_m
    grid = dict(config.output_grid or {})
    grid["patch"] = native_patch_grid(config)
    grid.setdefault("dense", int(config.img_size))
    config.output_grid = grid


def patch_size_for_grid(config: BackboneConfig, grid: int) -> int:
    """Patch size (metri) che da' una griglia latente grid x grid.

        patch_size_m = img_size * res / grid
        activefire_pairs / activefire_baby_pairs: 128 * 60 / 4 = 1920 m (ora 960 -> 8x8)
        floga:                                    128 * 10 / 4 =  320 m (ora 160 -> 8x8)
    """
    grid = int(grid)
    if grid < 1:
        raise ValueError(f"grid deve essere >= 1, ricevuto {grid}")
    side = int(config.img_size)
    if side % grid != 0:
        raise ValueError(f"[MOD-GRID] img_size={side} px non divisibile per grid={grid}")
    patch_m = (side // grid) * input_res_m_of(config)
    if patch_m != int(patch_m):
        raise ValueError(f"[MOD-GRID] patch_size_m={patch_m} m non intero")
    return int(patch_m)


def apply_patch_grid(config: BackboneConfig, grid: int) -> None:
    """Griglia NATIVA grid x grid: patch_size_m + output_grid['patch'] coerenti."""
    set_patch_size(config, patch_size_for_grid(config, grid))
    if config.output_grid["patch"] != int(grid):
        raise RuntimeError(f"[MOD-GRID] griglia latente {config.output_grid['patch']} "
                           f"!= {grid} (controlla img_size/input_res_m)")
    config.patch_grid = int(grid)


def describe_patch_geometry(config: BackboneConfig) -> str:
    """Riga di log: tile, patch, griglia latente/uscita (+ nota sul pre-training)."""
    res = input_res_m_of(config)
    patch_px = max(int((config.patch_size_m / 10) * 10 / res), 1)
    latent = native_patch_grid(config)
    out = (config.output_grid or {}).get("patch")
    scale = config.patch_size_m / 10
    msg = (f"tile {config.img_size} px x {res:g} m = {config.img_size * res:g} m | "
           f"patch {config.patch_size_m} m = {patch_px}x{patch_px} px (scala {scale:g}) | "
           f"griglia latente {latent}x{latent}, output_grid {out}x{out}")
    if out != latent:
        msg += " | ATTENZIONE: output_grid != latente -> UniverSat ricampiona"
    notes = []
    if scale > UNIVERSAT_MAX_PRETRAIN_SCALE:
        notes.append(f"scala {scale:g} > {UNIVERSAT_MAX_PRETRAIN_SCALE} (160 m)")
    if patch_px > UNIVERSAT_MAX_PRETRAIN_PATCH_PX:
        # con subpatches=1 (come qui) ogni pixel e' un sub-patch
        notes.append(f"{patch_px}x{patch_px} sub-patch per patch > "
                     f"{UNIVERSAT_MAX_PRETRAIN_PATCH_PX}x{UNIVERSAT_MAX_PRETRAIN_PATCH_PX}")
    if notes:
        msg += (" | NB: oltre il pre-training (" + ", ".join(notes)
                + "): estrapolazione, da dichiarare in tesi")
    return msg


DEFAULT_CONFIG = build_config()

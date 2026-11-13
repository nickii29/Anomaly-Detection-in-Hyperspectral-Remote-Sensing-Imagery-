"""Configuration values for the standalone HyperFree backbone extractor."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BackboneConfig:

    # Which dataset flow to use ("floga", "activefire_pairs", "activefire_baby",
    # "activefire", "hyperseg", "spectralearth", "copernicuspretrain", ...).
    #   "activefire_pairs" = ActiveFire post/pre pairs read from a FLOGA-style
    #   split CSV (sample_name, folder, label); keeps the first 8 Landsat bands
    #   (drops the thermal B10/B11) to match wavelengths_landsat8_no_thermal.
    #   "activefire_baby" = NUOVO dataset cross-sensor harmonizzato, 3 bande
    #   B12/B11/B8A, stesso schema CSV di activefire_pairs (vedi sotto).
    dataset_type: str = "activefire_pairs"

    # Single-folder mode (all single-source datasets).
    data_dir: Path | None = None

    # Multi-folder mode (only for floga)
    data_dirs: list[Path] | None = None

    # Optional: CSV listing which samples to process (FLOGA)
    images_csv: Path | None = None

    wavelengths_path: Path | None = None
    gsd_meters: float | None = None

    # Optional: keep only the first N bands of each tile (used by
    # 'activefire_pairs' to drop the 2 thermal bands -> 8 no-thermal bands).
    keep_first_n_bands: int | None = None

    checkpoint_path: Path = field(
        default_factory=lambda: Path(
            # --- FROZEN HyperFree (no finetuning) -> use the base checkpoint ---
            #os.getenv("HYPERFREE_BACKBONE_CKPT", "ckpt/HyperFree-b.pth")
            # --- FINETUNED on ActiveFire (variante finetuned, ATTIVA) ---
            os.getenv("HYPERFREE_BACKBONE_CKPT", "/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/HyperFreeBackbone/ckpt/hyperfree_activefire_semisupervised_best.pt")
        )
    )

    # Output (change per experiment)
    #output_dir: Path = Path("/data/datasets/ndepalma/hyperfree/Extracted_Features/activefire_frozen")
    output_dir: Path = Path("/data/datasets/ndepalma/hyperfree/Extracted_Features/activefire_finetuned")
    batch_size: int = 2
    num_workers: int = 0
    pin_memory: bool = False

    img_size: int = 1024
    vit_patch_size: int = 16
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        dataset_defaults = {
            "activefire": {
                "data_dir": Path("/data/datasets/ActiveFire/Asia_NoThermal"),
                "wavelengths": Path("/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/wavelengths_landsat8_no_thermal.npy"),
                "gsd_meters": 30.0,
            },
            # ---------------------------------------------------------------
            # ActiveFire post/pre pairs, FLOGA-style split (make_split.py).
            #   data_dir   = the split root that contains ActiveFire_PRE/ and
            #                ActiveFire_POST/ (folders of .tif, one per sample)
            #   images_csv = one of images_{train,val,test}_semisupervised.csv
            #   keep_first_n_bands = 8 -> drop thermal B10/B11, keep B1-B7,B9
            #   gsd 30 m (Landsat-8)
            # ---------------------------------------------------------------
            "activefire_pairs": {
                "data_dir": Path("/data/datasets/ndepalma/new_split_activefire"),
                "wavelengths": Path("/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/wavelengths_landsat8_no_thermal.npy"),
                "gsd_meters": 30.0,
                "keep_first_n_bands": 8,
                "images_csv": Path("/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"),
            },
            # ---------------------------------------------------------------
            # NUOVO: ActiveFire_baby, dataset cross-sensor armonizzato
            # (AI4SEC_crosssensor_pipeline), 3 bande B12,B11,B8A gia' nell'
            # ordine del file .bin/.tif (vedi build_activefire_baby_split.py).
            #   data_dir   = new_split_activefire_baby (stesso schema CSV +
            #                ActiveFire_baby_PRE/POST di activefire_pairs)
            #   images_csv = test split di default (memory bank dai PRE del
            #                test set, come richiesto)
            #   keep_first_n_bands = None -> gia' solo 3 bande, nessun taglio
            #   wavelengths = 865/1610/2190 nm (B8A/B11/B12), stessi valori
            #   S2 nominali gia' usati in wavelengths_floga.npy (NON i valori
            #   Landsat nativi di wavelengths_landsat8_no_thermal.npy), perche'
            #   la pipeline di cross-sensor harmonization armonizza le bande
            #   Landsat per "leggersi" come Sentinel-2 su questi 3 canali.
            #   ASSUNZIONE DA VERIFICARE: gsd_meters=30.0 (come activefire_pairs,
            #   stessa dimensione patch 256x256) -- la harmonization pipeline
            #   sembra fare solo matching spettrale, non resampling spaziale,
            #   ma non ho potuto controllare il codice della pipeline stessa.
            # ---------------------------------------------------------------
            # ---------------------------------------------------------------
            # AGGIORNAMENTO POST-VERIFICA (23/09/2026): le due assunzioni
            # sopra sono state controllate sui dati reali (non potevo leggere
            # il codice della pipeline AI4SEC, ma il manifest.csv di
            # ActiveFire_baby si autodocumenta a sufficienza):
            #   1) scene_key/sample_key di TUTTE le 3157 righe di manifest.csv
            #      iniziano con "LC08_" (Landsat-8 Collection 1/2, product ID
            #      standard USGS) -> il dataset e' 100% Landsat-8, NESSUNA
            #      scena Sentinel-2. Quindi l'assunzione "wavelengths S2
            #      nominali perche' la harmonization fa leggere le bande
            #      Landsat come Sentinel-2" era una supposizione non
            #      verificata; i valori corretti sono quelli NATIVI di
            #      Landsat-8 OLI (stessi di wavelengths_landsat8_no_thermal.npy),
            #      non i nominali S2. Bande OLI (fonte USGS,
            #      https://www.usgs.gov/landsat-missions/landsat-8):
            #        Band 7 (SWIR2, ~ "B12"): 2.11-2.29 um -> centro 2200 nm
            #        Band 6 (SWIR1, ~ "B11"): 1.57-1.65 um -> centro 1610 nm
            #        Band 5 (NIR,   ~ "B8A"): 0.85-0.88 um -> centro  865 nm
            #      -> wavelengths_activefire_baby.npy AGGIORNATO da
            #         [2190, 1610, 865] a [2200, 1610, 865] (unico valore
            #         cambiato: canale 0, B12-like, 2190->2200 nm).
            #   2) gsd_meters=30.0: CONFERMATO. Le bande OLI 5/6/7 sono TUTTE
            #      a risoluzione nativa 30 m (fonte USGS sopra), e il dataset
            #      non fa alcun resampling spaziale (patch 256x256 sia in
            #      activefire_pairs sia in activefire_baby). Nessuna modifica
            #      necessaria a gsd_meters.
            # ---------------------------------------------------------------
            "activefire_baby": {
                "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
                "wavelengths": Path("/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/wavelengths_activefire_baby.npy"),
                "gsd_meters": 30.0,
                "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
            },
            "hyperseg": {
                "data_dir": Path("/data/datasets/HyperSeg/HyperSeg_Full"),
                "wavelengths": Path("/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/HyperFreeBackbone/wavelengths_hyperseg.npy"),
                "gsd_meters": 3.3,
            },
            "floga": {
                "data_dirs": [
                    Path("/data/datasets/FLOGA/FLOGA_PRE"),
                    Path("/data/datasets/FLOGA/FLOGA_POST"),
                ],
                "wavelengths": Path("/data/datasets/ndepalma/HyperfreeBackbone-ActiveFireNoThermal/wavelengths_floga.npy"),
                "gsd_meters": 20.0,
                "images_csv": Path("/data/datasets/ndepalma/new_split/images_test_semisupervised.csv"),
            },
        }

        key = self.dataset_type.lower()
        if key not in dataset_defaults:
            raise ValueError(f"Unsupported dataset_type '{self.dataset_type}'")

        defaults = dataset_defaults[key]

        if key == "floga":
            if self.data_dirs is not None:
                self.data_dirs = [Path(p) for p in self.data_dirs]
            else:
                self.data_dirs = defaults["data_dirs"]
            self.data_dir = None
        else:
            # single-source datasets
            if self.data_dir is None:
                self.data_dir = defaults["data_dir"]
            else:
                self.data_dir = Path(self.data_dir)
            self.data_dirs = None

        if self.wavelengths_path is None:
            self.wavelengths_path = defaults["wavelengths"]
        else:
            self.wavelengths_path = Path(self.wavelengths_path)

        if self.gsd_meters is None:
            self.gsd_meters = defaults["gsd_meters"]
        else:
            self.gsd_meters = float(self.gsd_meters)

        if self.keep_first_n_bands is None:
            self.keep_first_n_bands = defaults.get("keep_first_n_bands", None)
        else:
            self.keep_first_n_bands = int(self.keep_first_n_bands)

        if self.images_csv is None:
            self.images_csv = defaults["images_csv"] if "images_csv" in defaults else None
        elif self.images_csv is not None:
            self.images_csv = Path(self.images_csv)


DEFAULT_CONFIG = BackboneConfig()

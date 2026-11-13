"""Static configuration for AnySat backbone extraction (HyperFree style)."""

from __future__ import annotations

import json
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
    # --- FROZEN base AnySat (ATTIVA, per il training di activefire_baby_pairs) ---
    local_ckpt: Optional[Path] = Path("/data/datasets/ndepalma/AnySat/ckpt/AnySat.pth")
    # --- FINETUNED su ActiveFire (usala per l'ESTRAZIONE della variante finetuned, non per il training) ---
    #local_ckpt: Optional[Path] = Path("/data/datasets/ndepalma/AnySat/ckpt/anysat_activefire_semisupervised_best.pt")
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

    # -------- Band-fill mode (SOLO per preset con pochi canali reali, es.
    # activefire_baby_pairs) --------
    # "duplicate" (default, INVARIATO per floga/activefire_pairs): gli slot
    #   mancanti prendono la banda reale piu' vicina via floga_to_s2_band_map,
    #   come sempre fatto finora.
    # "mean": gli slot elencati in neutral_fill_slots vengono sovrascritti con
    #   la media di canale (config.s2_mean), quindi dopo la normalizzazione
    #   (x-mean)/std diventano ~0 invece di duplicare una banda reale.
    # Attivo SOLO se neutral_fill_slots non e' vuoto: per i preset esistenti
    # (floga, activefire_pairs) resta None -> nessun cambio di comportamento.
    band_fill_mode: str = "duplicate"          # "duplicate" | "mean"
    neutral_fill_slots: Optional[Tuple[int, ...]] = None

    # [MOD-L8] NUOVI campi per la modalita' nativa l8 (default = s2, preset vecchi invariati)
    # -------- Modalita' AnySat NATIVA (preset *_l8) --------
    # modality="s2" (default) = vecchio percorso, INVARIATO (band_map, s2_mean
    # ...). Per modality="l8" l'input viene costruito da
    # modality_input.ModalityInputBuilder: bande nel loro slot ufficiale,
    # slot mancanti gestiti da missing_band_fill, resize coerente con la GSD.
    modality: str = "s2"
    # nomi delle bande SU DISCO, nell'ordine dei canali del file,
    # con la nomenclatura del sensore della modalita' (es. Landsat "B5")
    input_bands: Optional[Tuple[str, ...]] = None
    # mean/std per banda SU DISCO (stesso ordine di input_bands)
    band_mean: Optional[List[float]] = None
    band_std: Optional[List[float]] = None
    missing_band_fill: str = "mask"            # "mask" (ufficiale AnySat) | "zero"
    resize_policy: str = "fixed"               # "fixed" (img_size) | "native_gsd"
    # [MOD-L8] righe di patch per blocco nel forward a blocchi (0 = forward
    # originale di AnySat). Serve a GSD nativa: stesso risultato, meno memoria.
    spatial_chunk_rows: int = 0
    # [MOD-L8] griglia di USCITA per le feature 'patch': se impostata, la mappa
    # di patch di AnySat viene mediata (AdaptiveAvgPool) fino a GxG, come fa
    # Copernicus-FM per arrivare a 4x4. None = nessuna media (come prima).
    output_pool_grid: Optional[int] = None
    # [MOD-GRID] griglia NATIVA richiesta per le feature 'patch' (es. 4 -> 4x4).
    # Non va scritta a mano: la impostano main.py / gli script di training con
    # --grid G, che calcolano patch_size_m con patch_size_for_grid() (patch piu'
    # grande = meno patch per lato, nessuna media a posteriori come invece fa
    # output_pool_grid). Serve anche da controllo: se la mappa che esce da
    # AnySat non e' GxG, model.py si ferma con un errore.
    # None = nessun controllo (comportamento di prima).
    patch_grid: Optional[int] = None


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
    # ActiveFire_baby: SOLO 3 bande reali su disco, nell'ordine [B12, B11, B8A]
    # = [2190nm (SWIR2), 1610nm (SWIR1), 865nm (NIR stretto)] -> indici 0,1,2.
    #
    # AnySat non e' signal-agnostic (a differenza di HyperFire/Copernicus-FM/
    # UniverSat): il proiettore "s2" e' fisso a 10 canali. Qui riusiamo lo
    # STESSO meccanismo di approssimazione gia' impiegato sopra per
    # "activefire_pairs" (band_map: duplica la banda reale piu' vicina in
    # lunghezza d'onda in ogni slot mancante), NON un padding a zero/media.
    #
    # Per ciascuno dei 10 slot AnySat S2 [B2 490, B3 560, B4 665, B5 705,
    # B6 740, B7 783, B8 842, B8a 865, B11 1610, B12 2190 nm] la banda reale
    # piu' vicina tra {B12=idx0, B11=idx1, B8A=idx2} e':
    #   slot 0..7 (490..865 nm) -> B8A (idx 2), sempre la piu' vicina perche'
    #       non abbiamo NESSUNA banda nel visibile/red-edge;
    #   slot 8 (B11, 1610nm)    -> B11 (idx 1), match esatto;
    #   slot 9 (B12, 2190nm)    -> B12 (idx 0), match esatto.
    #
    # ATTENZIONE (da segnalare in tesi): qui l'approssimazione e' MOLTO piu'
    # grossolana che per "activefire_pairs" sopra (che aveva bande reali
    # sparse su quasi tutto lo spettro). Con solo 3 bande SWIR/NIR, 8 slot su
    # 10 finiscono con lo STESSO valore (B8A duplicato 8 volte): l'input che
    # AnySat vede e' molto piu' ridondante/degenere di un vero tile S2.
    "activefire_baby_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
        "n_input_bands": 3,
        # NOTE: assunto = stessa fonte/scala DN di "activefire_pairs" (Landsat-8
        # L1T, 30 m nativi). Da CONFERMARE che i .bin di ActiveFire_baby siano
        # davvero un sottoinsieme di bande delle stesse immagini Landsat-8, e
        # non provenienti dal ramo Sentinel-2/SegTHRawS (che avrebbe invece
        # 20 m nativi e una scala DN diversa).
        "floga_gsd": 30.0,
        "band_map": (2, 2, 2, 2, 2, 2, 2, 2, 1, 0),
        # Slot "riempitivi" (duplicati da B8A idx2): usati SOLO se
        # band_fill_mode="mean". Gli slot 7/8/9 (B8a/B11/B12) NON sono in
        # questa lista: sono i match REALI (B8A->B8a, B11->B11, B12->B12) e
        # vanno sempre tenuti come banda reale, mai svuotati.
        # FIX: prima c'era anche lo slot 7 -> in modalita' "mean" si sarebbe
        # buttata via la B8A vera (NIR). Ora solo i 7 slot finti B2..B8.
        "neutral_fill_slots": (0, 1, 2, 3, 4, 5, 6),
    },
    # [MOD-L8] NUOVO preset activefire_baby_l8
    # ActiveFire_baby con la modalita' NATIVA Landsat-8 di AnySat ("l8").
    # PROVENIENZA VERIFICATA (29/09/2026): manifest.csv di ActiveFire_baby ->
    # tutti i 3157 sample_key (e i 2925 pre_acq_id) sono scene 'LC08_L1TP_...'
    # = Landsat-8 OLI. I nomi B12/B11/B8A sono la convenzione cross-sensor
    # (nomi degli equivalenti S2) della pipeline AI4SEC; baby deriva dalla
    # versione NON armonizzata (build_prepost_dataset_local.py -> WF).
    # Stessi file di "activefire_baby_pairs" (3 bande su disco, ordine
    # [SWIR2, SWIR1, NIR]), ma nella nomenclatura Landsat-8 OLI:
    #   idx0 = B7 (SWIR2, 2201 nm)  [era chiamata "B12" in stile S2]
    #   idx1 = B6 (SWIR1, 1609 nm)  [era "B11"]
    #   idx2 = B5 (NIR,    865 nm)  [era "B8A"]
    # Layout l8 AnySat: [B8, B1, B2, B3, B4, B5, B6, B7, B9, B10, B11]
    #   -> B5/B6/B7 negli slot 5/6/7, gli altri 8 slot vuoti (mask).
    # Risoluzione: AnySat tratta l8 a 10 m/px (hubconf.res['l8']=10), quindi
    # con resize_policy="native_gsd" il tile 30 m viene sovracampionato x3
    # (come fanno gli autori in S2Naip.py). Costo: 9x pixel rispetto al tile.
    "activefire_baby_l8": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
        "modality": "l8",
        "input_bands": ("B7", "B6", "B5"),
        "floga_gsd": 30.0,
        # stats reali di ActiveFire_baby train (compute_activefire_baby_s2_stats.py),
        # riordinate per banda su disco: [SWIR2, SWIR1, NIR]
        "band_mean": [0.1966, 0.1977, 0.1967],
        "band_std":  [0.0811, 0.0798, 0.0809],
        # 768 px (se tile 256 px) / 24 = 32x32 = 1024 patch/tile
        "patch_size_m": 240,
    },
    # [MOD-L8] NUOVO preset activefire_l8: ActiveFire "normale" (10 bande) con
    # la modalita' NATIVA Landsat-8 di AnySat ("l8").
    # Stessi file di "activefire_pairs". Ordine su disco (10 bande Landsat-8,
    # manca solo la pancromatica B8):
    #   [B1, B2, B3, B4, B5, B6, B7, B9, B10, B11]   (idx 0..9)
    # Layout l8 AnySat: [B8, B1, B2, B3, B4, B5, B6, B7, B9, B10, B11]
    #   -> 10 slot su 11 con la banda REALE (termiche B10/B11 comprese, che
    #      prima con la mappa s2 venivano scartate), solo B8 vuoto (mask).
    # Scala: DN (migliaia), quindi mean/std vanno calcolate su ActiveFire train
    # per TUTTE le 10 bande: compute_activefire_l8_stats.py salva il JSON
    # sotto, letto qui. Senza JSON il preset si ferma con un errore chiaro
    # (non si usano statistiche inventate).
    # Geometria identica al baby: tile 256 px @ 30 m.
    # [MOD-L8] NUOVO preset activefire_baby_l8_hwc: come activefire_baby_l8 ma
    # con le statistiche di normalizzazione ricalcolate sui dati CORRETTI
    # (fix layout .bin HWC del 01/10/2026). Le stats di activefire_baby_l8
    # (0.1966/0.1977/0.1967, quasi identiche) vengono dai tile rimescolati.
    # Il vecchio preset resta invariato per riprodurre i run precedenti.
    "activefire_baby_l8_hwc": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_baby"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_baby/images_test_semisupervised.csv"),
        "modality": "l8",
        "input_bands": ("B7", "B6", "B5"),
        "floga_gsd": 30.0,
        "stats_json": Path("/data/datasets/ndepalma/AnySat/stats/activefire_baby_l8_hwc_stats.json"),
        # 160 m = scala 16, la massima vista da AnySat in pre-training per l8
        # (configs/dataset/GeoPlex.yaml, s2naip: scales 4/8/16)
        "patch_size_m": 160,
    },
    "activefire_l8": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv"),
        "modality": "l8",
        "input_bands": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"),
        "floga_gsd": 30.0,
        "stats_json": Path("/data/datasets/ndepalma/AnySat/stats/activefire_l8_stats.json"),
        "patch_size_m": 240,
    },
    # [MOD-3B] ActiveFire GRANDE ridotto a 3 bande (build_activefire_3bands.py):
    # stessi tile, stesso split e stessi CSV di "activefire_pairs", ma i .tif
    # hanno solo [B7, B6, B5] Landsat-8 = [SWIR2, SWIR1, NIR], cioe' le 3 bande
    # di ActiveFire_baby ("geomatched") nello STESSO ordine su disco
    # ([B12, B11, B8A] in nomi S2). Valori in DN (uint16) come activefire_pairs,
    # non in riflettanza come baby: la normalizzazione e' per banda con le stats
    # di questo dataset, quindi la scala non conta.
    # Due preset, uno per ogni confronto "pulito" (cambia una cosa sola):
    #   activefire_3b_pairs -> stessa configurazione di activefire_pairs (s2,
    #       128 px, patch 160 m, stesse stats): confronto con ActiveFire grande a
    #       10 bande (activefire_frozen/finetuned_anysat). Cambiano SOLO le bande.
    #   activefire_3b_l8    -> stessa configurazione di activefire_baby_l8_hwc
    #       (l8, B7/B6/B5 nei loro slot + mask): confronto con geomatched. Stesse
    #       bande e stesso input AnySat, cambia SOLO il dataset. Come per baby,
    #       passare --resize-policy fixed --img-size 256 --patch-size-m 320.
    "activefire_3b_pairs": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_3b"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_3b/images_test_semisupervised.csv"),
        "n_input_bands": 3,
        "floga_gsd": 30.0,
        # stessa mappa di activefire_baby_pairs: B5 (idx2) negli slot 0..7,
        # B6 (idx1) nello slot B11, B7 (idx0) nello slot B12
        "band_map": (2, 2, 2, 2, 2, 2, 2, 2, 1, 0),
        "neutral_fill_slots": (0, 1, 2, 3, 4, 5, 6),
    },
    "activefire_3b_l8": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_3b"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_3b/images_test_semisupervised.csv"),
        "modality": "l8",
        "input_bands": ("B7", "B6", "B5"),
        "floga_gsd": 30.0,
        # mean/std del train per banda su disco [B7, B6, B5]: sono le stats di
        # activefire_pairs per le stesse bande (stessi tile di train, stessi DN),
        # quindi i due preset 3b normalizzano in modo identico. Per ricontrollarle:
        # compute_activefire_l8_stats.py --input-bands B7 B6 B5 sul train a 3 bande.
        "band_mean": [10230.2016, 13223.7437, 16065.9448],
        "band_std":  [4244.5556, 4990.0337, 6015.0243],
        "patch_size_m": 160,
    },
    # [MOD-8B] ActiveFire geomatched a 8 bande (build_activefire_geomatched_8bands.py):
    # STESSI sample, split, etichette e acquisizioni PRE di activefire_baby_l8_hwc,
    # ma i .tif hanno le 8 bande Landsat-8 non termiche, ordine su disco
    # [B1, B2, B3, B4, B5, B6, B7, B9] (B7/B6/B5 identiche bit a bit a quelle del
    # geomatched a 3 bande), stessa scala DN/65535 del geomatched.
    # Stessa configurazione di activefire_baby_l8_hwc (modalita' l8, bande nei
    # loro slot + mask): cambiano SOLO le bande, 8 slot reali su 11 invece di 3.
    # Come per baby, passare --resize-policy fixed --img-size 256 --patch-size-m 320.
    # Stats: compute_activefire_l8_stats.py --input-bands B1 B2 B3 B4 B5 B6 B7 B9
    # sul train a 8 bande (lo fa run_activefire_geo8b.sh).
    "activefire_geo8b_l8": {
        "data_dir": Path("/data/datasets/ndepalma/new_split_activefire_geomatched_8b"),
        "images_csv": Path("/data/datasets/ndepalma/new_split_activefire_geomatched_8b/images_test_semisupervised.csv"),
        "modality": "l8",
        "input_bands": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9"),
        "floga_gsd": 30.0,
        "stats_json": Path("/data/datasets/ndepalma/AnySat/stats/activefire_geo8b_l8_stats.json"),
        "patch_size_m": 160,
    },
}


def _load_band_stats(defaults: dict):
    """[MOD-L8] mean/std per banda: dal preset o dal JSON di compute_activefire_l8_stats.py."""
    if "band_mean" in defaults:
        return list(defaults["band_mean"]), list(defaults["band_std"])
    path = Path(defaults["stats_json"])
    if not path.is_file():
        raise FileNotFoundError(
            f"Statistiche di normalizzazione non trovate: {path}\n"
            f"Calcolale prima con compute_activefire_l8_stats.py (vedi docstring).")
    with path.open() as f:
        st = json.load(f)
    if tuple(st["input_bands"]) != tuple(defaults["input_bands"]):
        raise ValueError(f"Ordine bande nel JSON {st['input_bands']} diverso dal "
                         f"preset {defaults['input_bands']}")
    return list(st["band_mean"]), list(st["band_std"])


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

    if key == "activefire_baby_pairs":
        return BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],   # 3
            floga_gsd=defaults["floga_gsd"],
            floga_to_s2_band_map=defaults["band_map"],
            # Per confrontare empiricamente le due strategie di riempimento
            # (vedi discussione): cambia SOLO questa riga in "mean" per usare
            # il riempimento neutro invece della duplicazione di B8A.
            band_fill_mode="duplicate",                 # "duplicate" | "mean"
            neutral_fill_slots=defaults["neutral_fill_slots"],
            # Normalizzazione REALE calcolata su ActiveFire_baby train (3651
            # tile) con compute_activefire_baby_s2_stats.py — scala
            # reflectance (~0-1), NON DN-migliaia come activefire_pairs.
            # Valori gia' verificati e in uso sul preset attivo su urania.
            s2_mean=[0.1967, 0.1967, 0.1967, 0.1967, 0.1967,
                     0.1967, 0.1967, 0.1967, 0.1977, 0.1966],
            s2_std=[0.0809, 0.0809, 0.0809, 0.0809, 0.0809,
                    0.0809, 0.0809, 0.0809, 0.0798, 0.0811],
        )

    # [MOD-3B] ActiveFire grande a 3 bande, percorso s2 come activefire_pairs
    if key == "activefire_3b_pairs":
        return BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=defaults["n_input_bands"],   # 3
            floga_gsd=defaults["floga_gsd"],
            floga_to_s2_band_map=defaults["band_map"],
            band_fill_mode="duplicate",                 # come activefire_baby_pairs
            neutral_fill_slots=defaults["neutral_fill_slots"],
            # Le STESSE stats di activefire_pairs per le stesse bande (stessi
            # tile di train, stessi DN): B5 = slot 5..7 di activefire_pairs,
            # B6 = slot 8, B7 = slot 9. Rispetto ad activefire_pairs cambia solo
            # il contenuto degli slot 0..4 (B5 duplicata al posto di B2/B3/B4).
            s2_mean=[16065.9448] * 8 + [13223.7437, 10230.2016],
            s2_std=[6015.0243] * 8 + [4990.0337, 4244.5556],
        )

    # [MOD-L8] NUOVO ramo di build_config per activefire_baby_l8 / activefire_l8
    # [MOD-3B] + activefire_3b_l8
    if key in ("activefire_baby_l8", "activefire_baby_l8_hwc", "activefire_l8",
               "activefire_3b_l8", "activefire_geo8b_l8"):  # [MOD-8B]
        band_mean, band_std = _load_band_stats(defaults)
        return BackboneConfig(
            dataset_type=key,
            data_dir=defaults["data_dir"],
            data_dirs=None,
            images_csv=defaults["images_csv"],
            n_input_bands=len(defaults["input_bands"]),
            floga_gsd=defaults["floga_gsd"],
            modality=defaults["modality"],
            output_modality=defaults["modality"],
            input_bands=defaults["input_bands"],
            band_mean=band_mean,
            band_std=band_std,
            missing_band_fill="mask",          # "mask" | "zero"
            resize_policy="native_gsd",        # "native_gsd" | "fixed"
            patch_size_m=defaults["patch_size_m"],
            spatial_chunk_rows=1,              # [MOD-L8] forward a blocchi (0 = originale)
        )

    raise NotImplementedError(f"No build branch for dataset '{key}'")


# -----------------------------------------------------------------------------
# [MOD-GRID] patch size che da' una griglia NATIVA GxG
# -----------------------------------------------------------------------------
# Risoluzione (m/pixel) che AnySat ASSUME per ogni modalita' (hubconf.AnySat.res).
# E' questa che decide la griglia: AnySat taglia il tile in patch da
# patch_size_m / res pixel per lato, qualunque sia la GSD reale del dato.
_ANYSAT_RES = {"s2": 10.0, "l8": 10.0}

# Scala massima (patch_size_m / 10) vista da AnySat in pre-training
# (configs/dataset/GeoPlex.yaml: pastishd e s2naip 4/8/16, tsaits 1/2,
# flair 1/2, planted 3) -> patch al massimo di 160 m = 16x16 pixel s2.
# Oltre si estrapola: il modello lo permette (embedding posizionali calcolati
# al volo), ma va dichiarato in tesi.
ANYSAT_MAX_PRETRAIN_SCALE = 16


def patch_size_for_grid(config: BackboneConfig, grid: int) -> int:
    """Patch size (metri) con cui AnySat restituisce una griglia grid x grid.

    AnySat divide il tile in patch da (patch_size_m / res) pixel per lato,
    con res = risoluzione che il modello assume per la modalita' (10 m per
    s2 e l8). Quindi:

        griglia = lato_px * res / patch_size_m
        patch_size_m = lato_px * res / grid

    Esempio (floga, activefire_pairs, activefire_baby_pairs: 128 px):
        128 * 10 / 8 = 160 m -> 8x8 (configurazione attuale)
        128 * 10 / 4 = 320 m -> 4x4
    """
    grid = int(grid)
    if grid < 1:
        raise ValueError(f"grid deve essere >= 1, ricevuto {grid}")
    modality = getattr(config, "modality", "s2")
    if modality not in _ANYSAT_RES:
        raise ValueError(f"patch_size_for_grid: modalita' '{modality}' non gestita")
    if modality != "s2" and config.resize_policy == "native_gsd":
        raise ValueError(
            "--grid non e' supportato con resize_policy='native_gsd' (preset l8): "
            "il lato in pixel dipende dal tile (256 px @ 30 m -> 768 px) e per una "
            "griglia 4x4 servirebbero patch da 1920 m (192x192 pixel per patch), "
            "fuori dalla portata di AnySat. Usa --resize-policy fixed --img-size N "
            "oppure un --patch-size-m esplicito.")
    res = _ANYSAT_RES[modality]
    side_px = int(config.img_size)
    if side_px % grid != 0:
        raise ValueError(f"img_size={side_px} px non divisibile per grid={grid}: "
                         f"la griglia {grid}x{grid} non sarebbe esatta")
    patch_m = (side_px // grid) * res
    if patch_m != int(patch_m) or int(patch_m) % 10 != 0:
        raise ValueError(f"patch_size_m={patch_m} non e' un multiplo di 10 m "
                         f"(richiesto da AnySat)")
    return int(patch_m)


def describe_patch_geometry(config: BackboneConfig, side_px: Optional[int] = None) -> str:
    """Riga di log: tile, patch, scala e griglia attese (+ nota sul pre-training)."""
    modality = getattr(config, "modality", "s2")
    res = _ANYSAT_RES.get(modality, 10.0)
    side = int(side_px if side_px is not None else config.img_size)
    scale = config.patch_size_m // 10
    patch_px = int(config.patch_size_m / res)
    n = side // max(patch_px, 1)
    msg = (f"tile {side} px x {res:g} m (assunti da AnySat) = {side * res:g} m | "
           f"patch {config.patch_size_m} m = {patch_px}x{patch_px} px (scala {scale}) | "
           f"griglia {n}x{n}")
    if scale > ANYSAT_MAX_PRETRAIN_SCALE:
        msg += (f" | NB: scala {scale} > {ANYSAT_MAX_PRETRAIN_SCALE}, la massima vista "
                f"in pre-training (160 m): estrapolazione, da dichiarare in tesi")
    return msg


DEFAULT_CONFIG = build_config()

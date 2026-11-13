# [MOD-L8] NUOVO FILE: preprocessing condiviso per la modalita' nativa l8
# (usato da dataloader.py e dallo script di fine-tuning).
"""Preparazione dell'input AnySat per una modalita' NATIVA (per ora 'l8').

Usato da dataloader.py (estrazione) e da train_finetune_anysat_activefire_
semisupervised.py (fine-tuning), cosi' entrambi vedono ESATTAMENTE lo stesso
input. Il vecchio percorso 's2' (band_map + duplicazione) NON passa di qui e
resta invariato.

Cosa garantisce questo modulo, per essere coerenti con AnySat:

1) SENSORE: il tensore va sotto la chiave della modalita' vera ('l8', ...),
   quindi AnySat usa il proiettore addestrato su quel sensore
   (projector_l8), non quello di Sentinel-2.

2) BANDE: ogni banda reale finisce nello slot con la STESSA banda del
   layout ufficiale AnySat (README / hubconf):
       l8: [B8, B1, B2, B3, B4, B5, B6, B7, B9, B10, B11]   (11 canali)
   Gli slot senza banda reale NON vengono riempiti duplicando altre bande.

3) BANDE MANCANTI (missing_band_fill):
     "mask" -> slot vuoti a 0 + tensore '<mod>_mask' (1 = banda reale,
               0 = mancante). E' il meccanismo UFFICIALE di AnySat: nel
               proiettore (PatchLTAEMulti.forward) i canali con mask=0 vengono
               sostituiti dal parametro 'pad_parameter'. Gli autori lo usano
               per Landsat-8 su Sickle (src/data/Sickle.py), dove B8/B9/B11
               mancano.
     "zero" -> slot vuoti a 0 DOPO la normalizzazione (= valore medio,
               "nessuna informazione"), senza mask.

4) RISOLUZIONE (resize_policy):
     "native_gsd" -> il tile viene ricampionato in modo che 1 pixel = GSD di
                     riferimento della modalita' in AnySat (hubconf.res:
                     l8 = 10 m). Estensione geografica preservata:
                     size_out = size_in * native_gsd / modality_gsd.
                     Es. Landsat 30 m, 256 px -> l8: 768 px (x3).
     "fixed"      -> resize a img_size (vecchio comportamento). In questo caso
                     AnySat assume comunque modality_gsd m/pixel: la GSD
                     "vista" dal modello e' sbagliata. Viene stampato un WARN.

5) TEMPO: T=1 con data placeholder (day-of-year), come prima.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torchvision.transforms.functional import InterpolationMode, resize


# -----------------------------------------------------------------------------
# Specifiche ufficiali delle modalita' AnySat (da README.md e hubconf.py)
# -----------------------------------------------------------------------------
MODALITY_SPECS: Dict[str, Dict] = {
    "l8": {
        "bands": ("B8", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"),
        "gsd": 10.0,   # hubconf.AnySat.res['l8']
    },
}


def modality_slots(modality: str) -> Tuple[str, ...]:
    if modality not in MODALITY_SPECS:
        raise ValueError(f"Modalita' '{modality}' non supportata qui "
                         f"(disponibili: {list(MODALITY_SPECS)})")
    return MODALITY_SPECS[modality]["bands"]


def build_slot_map(modality: str, input_bands: Sequence[str]) -> Tuple[int, ...]:
    """Per ogni slot della modalita', indice della banda su disco (-1 = mancante)."""
    slots = modality_slots(modality)
    unknown = [b for b in input_bands if b not in slots]
    if unknown:
        raise ValueError(f"Bande {unknown} non esistono nel layout '{modality}' {slots}")
    return tuple(input_bands.index(s) if s in input_bands else -1 for s in slots)


class ModalityInputBuilder:
    """Trasforma un tile [C_in, H, W] (valori grezzi) nel dict AnySat."""

    def __init__(
        self,
        modality: str,
        input_bands: Sequence[str],
        band_mean: Sequence[float],
        band_std: Sequence[float],
        native_gsd: float,
        resize_policy: str = "native_gsd",
        img_size: Optional[int] = None,
        missing_band_fill: str = "mask",
        patch_size_m: Optional[int] = None,
        placeholder_doy: int = 120,
    ) -> None:
        self.modality = modality
        self.slots = modality_slots(modality)
        self.modality_gsd = float(MODALITY_SPECS[modality]["gsd"])
        self.input_bands = tuple(input_bands)
        self.n_input_bands = len(self.input_bands)
        self.slot_map = build_slot_map(modality, self.input_bands)
        self.real_slots = [i for i, s in enumerate(self.slot_map) if s >= 0]
        self.src_idx = [self.slot_map[i] for i in self.real_slots]

        if len(band_mean) != self.n_input_bands or len(band_std) != self.n_input_bands:
            raise ValueError("band_mean/band_std devono avere una voce per banda su disco "
                             f"({self.n_input_bands}), nell'ordine di input_bands")
        # stats nell'ordine delle bande SU DISCO
        self.mean = torch.tensor(band_mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(band_std, dtype=torch.float32).view(-1, 1, 1)

        if resize_policy not in ("native_gsd", "fixed"):
            raise ValueError(f"resize_policy sconosciuta: {resize_policy}")
        if resize_policy == "fixed" and not img_size:
            raise ValueError("resize_policy='fixed' richiede img_size")
        if missing_band_fill not in ("mask", "zero"):
            raise ValueError(f"missing_band_fill sconosciuto: {missing_band_fill}")
        self.resize_policy = resize_policy
        self.img_size = img_size
        self.native_gsd = float(native_gsd)
        self.missing_band_fill = missing_band_fill
        self.patch_size_m = patch_size_m
        self.placeholder_doy = placeholder_doy
        self._warned = False

        # mask per-canale [T=1, n_slots, 1, 1]: broadcast su [B, T, C, H, W]
        # dentro PatchLTAEMulti (masked_fill).
        m = torch.zeros(len(self.slots), dtype=torch.float32)
        m[self.real_slots] = 1.0
        self.mask = m.view(1, -1, 1, 1)

    # ------------------------------------------------------------------
    def describe(self) -> str:
        rows = []
        for i, s in enumerate(self.slots):
            src = self.slot_map[i]
            rows.append(f"{s}<-{self.input_bands[src]}" if src >= 0 else f"{s}<-(vuoto)")
        return (f"modality='{self.modality}' ({len(self.slots)} slot, rif. "
                f"{self.modality_gsd:g} m/px) | " + ", ".join(rows) +
                f" | fill={self.missing_band_fill} | resize={self.resize_policy}")

    def target_size(self, h_in: int) -> int:
        if self.resize_policy == "native_gsd":
            return int(round(h_in * self.native_gsd / self.modality_gsd))
        return int(self.img_size)

    def _check_geometry(self, h_in: int, size: int) -> None:
        if self._warned:
            return
        self._warned = True
        eff_gsd = h_in * self.native_gsd / size
        extent = h_in * self.native_gsd
        print(f"[INFO] [{self.modality}] tile {h_in}px @ {self.native_gsd:g} m "
              f"({extent:g} m) -> {size}px; GSD effettiva {eff_gsd:g} m/px, "
              f"AnySat assume {self.modality_gsd:g} m/px.")
        if abs(eff_gsd - self.modality_gsd) > 1e-6:
            print(f"[WARN] [{self.modality}] GSD NON coerente (fattore "
                  f"{eff_gsd / self.modality_gsd:.2f}x): usa resize_policy="
                  f"'native_gsd' per la versione geometricamente corretta.")
        if self.patch_size_m:
            if self.patch_size_m % 10 != 0:
                raise ValueError("patch_size_m deve essere multiplo di 10")
            px = self.patch_size_m / self.modality_gsd
            if px != int(px):
                raise ValueError(f"patch_size_m={self.patch_size_m} non e' multiplo "
                                 f"della GSD {self.modality_gsd:g} m di '{self.modality}'")
            # NB: AnySat usa scale = patch_size_m // 10 sub-patch per lato
            scale = self.patch_size_m // 10
            n = size // scale
            print(f"[INFO] [{self.modality}] patch {self.patch_size_m} m -> "
                  f"{n}x{n} = {n * n} patch/tile")
            if size % scale != 0:
                print(f"[WARN] {size}px non divisibile per {scale}: AnySat "
                      f"scarta gli ultimi {size % scale} px sul bordo.")
            if n * n > 1024:
                print("[WARN] >1024 patch/tile (AnySat consiglia <=1024): "
                      "aumenta patch_size_m.")

    # ------------------------------------------------------------------
    def __call__(self, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        if tensor.ndim != 3 or tensor.shape[0] != self.n_input_bands:
            raise ValueError(f"Atteso [{self.n_input_bands}, H, W], "
                             f"ricevuto {tuple(tensor.shape)}")
        h_in, w_in = tensor.shape[-2:]
        if h_in != w_in:
            raise ValueError(f"AnySat richiede tile quadrati, ricevuto {h_in}x{w_in}")

        size = self.target_size(h_in)
        self._check_geometry(h_in, size)
        if size != h_in:
            tensor = resize(tensor, size=[size, size],
                            interpolation=InterpolationMode.BILINEAR, antialias=True)

        # normalizza SOLO le bande reali (stats per banda su disco)
        tensor = (tensor.float() - self.mean) / self.std

        # layout ufficiale della modalita'; slot mancanti = 0 (post-norm)
        out = torch.zeros(len(self.slots), size, size, dtype=torch.float32)
        out[self.real_slots] = tensor[self.src_idx]

        sample = {
            self.modality: out.unsqueeze(0),                                   # [1, C, H, W]
            f"{self.modality}_dates": torch.tensor([self.placeholder_doy], dtype=torch.long),
        }
        if self.missing_band_fill == "mask" and len(self.real_slots) < len(self.slots):
            sample[f"{self.modality}_mask"] = self.mask.clone()                # [1, C, 1, 1]
        return sample


def builder_from_config(config) -> ModalityInputBuilder:
    """Costruisce il builder dai campi di BackboneConfig (preset non-s2)."""
    return ModalityInputBuilder(
        modality=config.modality,
        input_bands=config.input_bands,
        band_mean=config.band_mean,
        band_std=config.band_std,
        native_gsd=config.floga_gsd,
        resize_policy=config.resize_policy,
        img_size=config.img_size,
        missing_band_fill=config.missing_band_fill,
        patch_size_m=config.patch_size_m,
    )


__all__ = ["MODALITY_SPECS", "ModalityInputBuilder", "build_slot_map",
           "builder_from_config", "modality_slots"]

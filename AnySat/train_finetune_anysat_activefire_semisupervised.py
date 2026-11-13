#!/usr/bin/env python3
"""Semi-supervised fine-tuning of AnySat on ActiveFire with
center + distillation + anomaly margin losses, and PatchCore-based
validation evaluation.

This is the AnySat counterpart of
`Copernicus-FM/train_finetune_copernicus_floga_semisupervised.py`.
The scientific method is IDENTICAL — same three losses, same _pre/_post
split logic, same PatchCore validation. Only the backbone "plumbing" changes:

    Copernicus call:  encoder(images, meta_info, wavelengths, bandwidth) -> [B,C,H,W]
    AnySat call:      encoder(batch_dict) with output='patch'|'dense'|'tile'

Mapping of changes vs the Copernicus file (see the 5 modification points):
    (1) Dataset: produces {'s2':[1,10,H,W], 's2_dates':[1]} instead of
        {'image', 'wavelengths', 'bandwidth', 'meta_info'}.
    (2) get_embedding / get_feature_map: call AnySat with the right output mode
        and convert channel-last -> channel-first.
    (3) Model construction: torch.hub instead of loading a .pth checkpoint.
    (4) freeze_backbone: unfreeze AnySat's last block (the CrossBlockMulti
        combiner) + norm_pre + cls_token.
    (5) All forward calls adapted to AnySat's dict signature.

Key points (unchanged from Copernicus):
    - Uses semi-supervised splits (train includes a subset of anomalies).
    - Teacher AnySat backbone is frozen and used for:
        * distillation (student stays close to teacher on all samples),
        * defining a normal center from NORMAL training samples only.
    - Student AnySat backbone is fine-tuned:
        * normals: pulled toward the center (center loss) + distillation.
        * anomalies: pushed away from the center via a margin loss + distillation.
    - PatchCore config (fixed for eval):
        * sampling_ratio = 0.1
        * coreset_method = "random"
        * _pre tiles -> memory bank; _post tiles -> test (normal/anomalous).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import logging
import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode, resize
from tqdm import tqdm

# silenzia i warning innocui di tifffile sul tag GDAL_NODATA ('0.0')
logging.getLogger("tifffile").setLevel(logging.ERROR)

# Local modules (reuse the Phase-1 backbone wrapper and config/norm helpers)
from config import build_config
# [MOD-GRID] patch size calcolata dalla griglia nativa richiesta (--grid)
from config import patch_size_for_grid
from model import build_image_encoder, _to_channel_first
from norm_stats import get_s2_norm_stats
# [MOD-L8] import del builder condiviso
from modality_input import builder_from_config

# ============================
#  IMPORT PATCHCORE MODULES
#  (robust search, avoid utils conflicts) — UNCHANGED from Copernicus
# ============================
'''from importlib.machinery import SourceFileLoader
import sys


def _find_patchcore_dir() -> Path:
    start = Path(__file__).resolve().parent
    for parent in [start] + list(start.parents):
        candidate = parent / "../../home/mbonsignore/patchcore"
        if (candidate / "utils.py").is_file() and (candidate / "memory_bank.py").is_file():
            return candidate
    fallback = (Path(__file__).resolve().parent / "../patchcore").resolve()
    if (fallback / "utils.py").is_file() and (fallback / "memory_bank.py").is_file():
        return fallback
    fallback2 = (Path(__file__).resolve().parent / "../../patchcore").resolve()
    if (fallback2 / "utils.py").is_file() and (fallback2 / "memory_bank.py").is_file():
        return fallback2
    raise FileNotFoundError(
        "PatchCore directory not found (expected patchcore/utils.py and memory_bank.py)"
    )


PATCHCORE_DIR = _find_patchcore_dir()

pc_utils = SourceFileLoader(
    "patchcore_utils", str(PATCHCORE_DIR / "utils.py")
).load_module()

_original_utils = sys.modules.get("utils")
sys.modules["patchcore_utils"] = pc_utils
sys.modules["utils"] = pc_utils

pc_memory_bank = SourceFileLoader(
    "patchcore_memory_bank", str(PATCHCORE_DIR / "memory_bank.py")
).load_module()

if _original_utils is not None:
    sys.modules["utils"] = _original_utils
else:
    sys.modules.pop("utils", None)


# Fixed PatchCore config (UNCHANGED)
PATCHCORE_SAMPLING_RATIO = 0.1
PATCHCORE_CORESET_METHOD = "random"

'''
# =============================================================================
#  (1) DATASET — CHANGED: produces AnySat dict instead of Copernicus dict
# =============================================================================
class ActiveFireAnySatDataset(Dataset):
    """Load FLOGA .pt tensors listed in a CSV with labels, formatted for AnySat.

    Output dict per sample:
        {
            "s2":        [1, 10, H, W]  (T=1, 10 S2 channels, normalised)
            "s2_dates":  [1]            (placeholder day-of-year)
            "label":     scalar long
            "path":      str
        }
    """

    # Landsat (10ch: B1,B2,B3,B4,B5,B6,B7,B9,B10,B11) -> AnySat S2 10 slot
    # [B2,B3,B4,B5,B6,B7,B8,B8a,B11,B12] per vicinanza di lunghezza d'onda.
    # Landsat non ha le red-edge (S2 B5/B6/B7): riempite con rosso(idx3)/NIR(idx4).
    FLOGA_TO_S2_BAND_MAP = (1, 2, 3, 3, 3, 4, 4, 4, 5, 6)

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        img_size: int,
        s2_mean: List[float],
        s2_std: List[float],
        placeholder_doy: int = 120,
        only_label: int | None = None,
        band_map: Tuple[int, ...] = FLOGA_TO_S2_BAND_MAP,
        n_input_bands: int = 10,
        neutral_fill_slots: Tuple[int, ...] | None = None,
        # [MOD-L8] NUOVO parametro builder (None = percorso s2 di prima)
        builder=None,
    ) -> None:
        """
        band_map / n_input_bands: default = ActiveFire originale (10 bande
        Landsat, mappa FLOGA_TO_S2_BAND_MAP) per NON cambiare il comportamento
        esistente. Per ActiveFire_baby (3 bande reali) passare esplicitamente
        band_map=(2,2,2,2,2,2,2,2,1,0), n_input_bands=3 (stessi valori del
        preset 'activefire_baby_pairs' in config.py).
        """
        self.data_root = data_root
        self.img_size = img_size
        self.placeholder_doy = placeholder_doy
        self.samples: List[Tuple[str, str, int]] = []
        self.n_input_bands = n_input_bands

        # Normalisation buffers, shaped [10,1,1] for broadcasting on [10,H,W]
        self.s2_mean = torch.tensor(s2_mean, dtype=torch.float32).view(-1, 1, 1)
        self.s2_std = torch.tensor(s2_std, dtype=torch.float32).view(-1, 1, 1)
        self.band_map = torch.tensor(band_map, dtype=torch.long)
        # band_fill_mode="mean": slot finti riempiti con la media di canale
        # (-> ~0 dopo la normalizzazione), IDENTICO a dataloader.py
        # (_permute_bands_9_to_10). None = "duplicate" = comportamento di prima.
        self.neutral_fill_slots = tuple(neutral_fill_slots) if neutral_fill_slots else ()
        # [MOD-L8] salva il builder
        # Modalita' nativa (es. 'l8'): preprocessing delegato al builder
        # condiviso con dataloader.py (modality_input.py). None = percorso s2.
        self.builder = builder

        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            expected = {"sample_name", "folder", "label"}
            if not expected.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"CSV {csv_path} must include columns {sorted(expected)}; "
                    f"found {reader.fieldnames}"
                )
            for row in reader:
                label = int(row["label"])
                if only_label is not None and label != only_label:
                    continue
                self.samples.append((row["sample_name"], row["folder"], label))

        if not self.samples:
            raise ValueError(f"No samples found in {csv_path} after filtering.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample_name, folder, label = self.samples[index]
        path = self.data_root / folder / f"{sample_name}.tif"

        try:
            array = tifffile.imread(path).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            return self.__getitem__((index + 1) % len(self.samples))

        if array.ndim == 3 and array.shape[0] < array.shape[2]:
            array = np.moveaxis(array, 0, -1)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float()  # [C, H, W]

        if tensor.ndim != 3 or tensor.shape[0] != self.n_input_bands:
            print(f"[WARN] Invalid shape for {path}: {tuple(tensor.shape)} "
                  f"(expected {self.n_input_bands} bands)")
            return self.__getitem__((index + 1) % len(self.samples))

        if self.builder is not None:
            # [MOD-L8] percorso l8: preprocessing nel builder
            sample = self.builder(tensor)
            sample["label"] = torch.tensor(label, dtype=torch.long)
            sample["path"] = str(path)
            return sample

        # Resize to img_size (bilinear), same as Copernicus
        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # (1a) Reorder + pad 9 → 10 bands to AnySat S2 layout
        tensor = tensor[self.band_map]  # [10, H, W]
        # (1a-bis) band_fill_mode="mean": sovrascrive gli slot finti con la
        # media di canale PRIMA della normalizzazione (stesso ordine di
        # dataloader.py), cosi' training ed estrazione vedono lo stesso input.
        for slot in self.neutral_fill_slots:
            tensor[slot] = self.s2_mean.view(-1)[slot]

        # (1b) Normalise with S2 mean/std (NOT min-max — AnySat was pretrained
        #      on (x - mean) / std normalised Sentinel-2)
        tensor = (tensor - self.s2_mean) / self.s2_std

        # (1c) Add time dimension T=1 and placeholder day-of-year
        s2 = tensor.unsqueeze(0)  # [1, 10, H, W]
        s2_dates = torch.tensor([self.placeholder_doy], dtype=torch.long)  # [1]

        return {
            "s2": s2,
            "s2_dates": s2_dates,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }


# =============================================================================
#  ARGS — CHANGED slightly: no teacher-ckpt path, add AnySat-specific knobs
# =============================================================================
def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    default_data_root = Path("/data/datasets/ndepalma/new_split_activefire")
    default_splits_root = Path("/data/datasets/ndepalma/new_split_activefire")

    parser = argparse.ArgumentParser(
        description=(
            "Semi-supervised fine-tuning of AnySat backbone on ActiveFire "
            "with center + distillation + anomaly margin losses (PatchCore eval)."
        )
    )
    parser.add_argument("--data-root", type=str, default=str(default_data_root))
    parser.add_argument("--splits-root", type=str, default=str(default_splits_root))
    parser.add_argument("--dataset-preset", type=str, default="activefire_pairs",
                        choices=["activefire_pairs", "activefire_baby_pairs",
                                 # [MOD-L8] aggiunti i preset activefire_baby_l8 / activefire_l8
                                 "activefire_baby_l8", "activefire_baby_l8_hwc",
                                 "activefire_l8",
                                 # [MOD-3B] ActiveFire grande a 3 bande (B7, B6, B5)
                                 "activefire_3b_pairs", "activefire_3b_l8",
                                 # [MOD-8B] ActiveFire geomatched a 8 bande
                                 "activefire_geo8b_l8"],
                        help="Preset da config.py: sceglie n_input_bands, "
                             "band_map e s2_mean/s2_std. Default = comportamento "
                             "originale (ActiveFire 10-bande Landsat). Per "
                             "ActiveFire_baby (3 bande reali) usare "
                             "'activefire_baby_pairs' e ricordarsi di passare "
                             "anche --data-root/--splits-root coerenti "
                             "(new_split_activefire_baby).")

    parser.add_argument("--band-fill-mode", type=str, default=None,
                        choices=["duplicate", "mean"],
                        help="Come riempire gli slot S2 senza banda reale "
                             "(solo activefire_baby_pairs). Default: il valore "
                             "in config.py ('duplicate' = comportamento di prima). "
                             "'mean' = slot finti a ~0 dopo la normalizzazione. "
                             "Usare lo STESSO valore anche in main.py.")

    # [MOD-L8] NUOVE opzioni CLI --missing-band-fill / --resize-policy
    parser.add_argument("--missing-band-fill", type=str, default=None,
                        choices=["mask", "zero"],
                        help="Solo preset a modalita' nativa (activefire_baby_l8): "
                             "come trattare gli slot senza banda reale. Default: "
                             "config.py ('mask' = meccanismo ufficiale AnySat). "
                             "Usare lo STESSO valore anche in main.py.")
    # [MOD-L8] griglia di uscita delle feature patch (es. 4 come Copernicus-FM);
    # usata anche dalla validazione SubspaceAD durante il training.
    parser.add_argument("--output-grid", type=int, default=None,
                        help="Media le feature patch fino a GxG. Default: nessuna media.")
    parser.add_argument("--resize-policy", type=str, default=None,
                        choices=["native_gsd", "fixed"],
                        help="Solo preset a modalita' nativa: 'native_gsd' "
                             "(default del preset) ricampiona alla GSD che AnySat "
                             "assume per la modalita' (l8: 10 m/px); 'fixed' usa "
                             "--img-size (GSD non coerente, solo per test/memoria).")

    parser.add_argument("--train-csv", type=str, default="images_train_semisupervised.csv")
    parser.add_argument("--val-csv", type=str, default="images_val_semisupervised.csv")

    parser.add_argument("--out-ckpt-dir", type=str, default=str(base_dir / "ckpt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--num-workers", type=int, default=max(2, (os.cpu_count() or 4) // 2)
    )

    # ---- AnySat-specific knobs ----
    # [MOD-L8] default None: preso dal preset (l8: 240) o 160 come prima
    parser.add_argument("--patch-size-m", type=int, default=None,
                        help="AnySat patch size in METRES (multiple of 10). "
                             "Default: 160, oppure il valore del preset se a "
                             "modalita' nativa (activefire_baby_l8: 240).")
    # [MOD-GRID] default None: 512 come prima, ma con --grid si usa l'img_size
    # del preset (128), lo stesso di main.py.
    parser.add_argument("--img-size", type=int, default=None,
                        help="Spatial size (px) tiles are resized to. Default: 512 "
                             "(come prima); con --grid l'img_size del preset (128).")
    # [MOD-GRID] griglia NATIVA GxG ottenuta cambiando la patch size
    parser.add_argument("--grid", type=int, default=None,
                        help="[MOD-GRID] Griglia NATIVA delle feature patch (es. 4 -> 4x4): "
                             "patch_size_m = img_size * 10 m / G (128 px -> 320 m). "
                             "Usare lo STESSO --grid in main.py per estrarre con il "
                             "checkpoint. Default: nessuno (patch come prima).")
    # [MOD-L8] default None: modalita' del preset
    parser.add_argument("--output-modality", type=str, default=None,
                        help="Modality driving the dense sub-patch grid. "
                             "Default: la modalita' del preset (s2 / l8).")
    parser.add_argument("--unfreeze", type=str, default="proportional",
                        choices=["proportional", "last_block", "last_n",
                                 "projector", "full", "frozen"],
                        help="Which AnySat parameters to fine-tune. "
                             "'proportional' (default) mirrors the "
                             "Copernicus/HyperFree rule ceil(num_blocks/4), "
                             "giving a fair comparison across backbones.")
    parser.add_argument("--unfreeze-n", type=int, default=2,
                        help="Number of trailing blocks to unfreeze when "
                             "--unfreeze=last_n (counts from the end, the very "
                             "last being the CrossBlockMulti combiner).")

    # Loss weights (UNCHANGED)
    parser.add_argument("--lambda-center", type=float, default=1.0)
    parser.add_argument("--lambda-distill", type=float, default=1.0)
    parser.add_argument("--lambda-anom", type=float, default=1.0,
                        help="Weight for anomaly margin loss.")
    parser.add_argument("--anom-margin", type=float, default=1.0,
                        help="Margin for anomaly distance to center: d_anom >= margin.")
    parser.add_argument("--tau", type=float, default=0.99, help="PCA explained variance")
    parser.add_argument("--rho", type=float, default=0.05, help="TVaR percentage")



    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--auto-batch", action="store_true", default=True)
    parser.add_argument("--no-auto-batch", dest="auto_batch", action="store_false")
    parser.add_argument("--min-batch-size", type=int, default=2)

    # Custom S2 normalisation stats (optional). If omitted, DOFA fallback used.
    parser.add_argument("--s2-mean", type=float, nargs=10, default=None,
                        help="10 S2 channel means (AnySat order).")
    parser.add_argument("--s2-std", type=float, nargs=10, default=None,
                        help="10 S2 channel stds (AnySat order).")

    parser.add_argument("--no-teacher-baseline", action="store_true",
                        help="Skip the frozen-teacher PatchCore baseline "
                             "computed once before training.")

    # ===== CACHE OPTIONS =====
    # default=None: se non passato esplicitamente, run_training() lo deriva
    # dal --dataset-preset (es. ".../ckpt/activefire_baby_pairs_teacher_cache_anysat.pt")
    # cosi' una cache calcolata per ActiveFire 10-bande non viene MAI
    # accidentalmente riusata (con --load-teacher-cache) per ActiveFire_baby
    # (3 bande, mappa diversa) o viceversa: sarebbero feature incoerenti sotto
    # lo stesso nome file.
    parser.add_argument("--teacher-cache-path", type=str, default=None,
                        help="Path to save/load teacher embeddings + center. "
                             "Default: derivato da --dataset-preset (vedi sopra).")
    parser.add_argument("--load-teacher-cache", action="store_true")
    parser.add_argument("--save-teacher-cache", action="store_true")

    return parser.parse_args()


# =============================================================================
#  UTILITIES — UNCHANGED from Copernicus
# =============================================================================
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def select_device(preferred: str) -> torch.device:
    if preferred.startswith("cuda") and not torch.cuda.is_available():
        print("[INFO] CUDA not available, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(preferred)


def resolve_csv_path(csv_name: str, splits_root: Path) -> Path:
    csv_path = Path(csv_name)
    if csv_path.is_file():
        return csv_path
    return splits_root / csv_name


# =============================================================================
#  (2) FEATURE / EMBEDDING EXTRACTION — CHANGED for AnySat
# =============================================================================
def anysat_forward_patch(
    encoder: torch.nn.Module,
    batch_dev: Dict[str, torch.Tensor],
    patch_size_m: int,
) -> torch.Tensor:
    """Run AnySat in 'patch' mode and return a channel-FIRST map [B, C, H, W]."""
    # [MOD-L8] usa forward_anysat (supporta l8_mask)
    raw = encoder.forward_anysat(batch_dev, "patch", patch_size_m)
    return _to_channel_first(raw)  # [B, C, H, W]


def anysat_forward_dense(
    encoder: torch.nn.Module,
    batch_dev: Dict[str, torch.Tensor],
    patch_size_m: int,
    output_modality: str,
) -> torch.Tensor:
    """Run AnySat in 'dense' mode and return a channel-FIRST map [B, 2C, H, W]."""
    raw = encoder.forward_anysat(
        # [MOD-L8] usa forward_anysat
        batch_dev, "dense", patch_size_m, output_modality=output_modality,
    )
    return _to_channel_first(raw)  # [B, 2C, H, W]


def get_feature_map(features: torch.Tensor) -> torch.Tensor:
    """Validate a 4D feature map [B,C,H,W]. (Kept for API parity.)"""
    if features.dim() != 4:
        raise ValueError(f"Expected 4D feature map [B,C,H,W], got {features.shape}")
    return features


def embedding_from_patch_map(fmap: torch.Tensor) -> torch.Tensor:
    """Average over spatial tokens of the patch map [B,C,H,W] -> [B,D].

    This mirrors Copernicus' get_embedding (mean-pooling), keeping the loss
    space aligned with what PatchCore observes (the patch tokens).
    """
    fmap = get_feature_map(fmap)
    return fmap.flatten(2).mean(dim=2)


def _build_batch_dev(batch: dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """Move the AnySat input tensors to device, dropping non-tensor keys."""
    # [MOD-L8] batch generico: s2 oppure l8 + l8_dates + l8_mask
    # Tutti i tensori di input AnySat ('<mod>', '<mod>_dates', '<mod>_mask'),
    # qualunque sia la modalita'; 'label' e 'path' esclusi.
    return {
        k: v.to(device, non_blocking=True)
        for k, v in batch.items()
        if torch.is_tensor(v) and k != "label"
    }


# =============================================================================
#  (3) TEACHER CACHE + CENTER — forward call CHANGED, logic UNCHANGED
# =============================================================================
@torch.no_grad()
def precompute_teacher_cache(
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    patch_size_m: int,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Run teacher once on the whole TRAIN loader and cache embeddings by path.
    Center is computed ONLY over NORMAL training samples (label=0)."""
    teacher.eval()
    cache: Dict[str, torch.Tensor] = {}
    sum_embed = None
    total_normals = 0

    with tqdm(loader, desc="Precomputing teacher embeddings (train)", unit="batch") as pbar:
        for batch in pbar:
            batch_dev = _build_batch_dev(batch, device)
            labels = batch["label"].cpu().numpy()
            paths = batch["path"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                fmap = anysat_forward_patch(teacher, batch_dev, patch_size_m)
                z = embedding_from_patch_map(fmap).float().cpu()  # [B,D]

            for p, emb in zip(paths, z):
                cache[p] = emb.clone()

            labels_arr = np.asarray(labels, dtype=np.int64)
            normal_mask = labels_arr == 0
            if normal_mask.any():
                z_norm = z[normal_mask]
                batch_sum = z_norm.sum(dim=0)
                sum_embed = batch_sum if sum_embed is None else sum_embed + batch_sum
                total_normals += z_norm.shape[0]

    if total_normals == 0:
        raise RuntimeError("Cannot initialize center: no NORMAL samples in training loader.")

    center = sum_embed / float(total_normals)
    return cache, center


# =============================================================================
#  (4) FREEZE / UNFREEZE — CHANGED for AnySat's nested block structure
# =============================================================================
def freeze_backbone(
    encoder: torch.nn.Module, mode: str = "last_block", n: int = 2
) -> None:
    """Freeze the AnySat backbone and selectively unfreeze parts.

    AnySat structure (via torch.hub):
        encoder.anysat.model               -> AnyModule
        encoder.anysat.model.blocks        -> ModuleList[Block x depth, CrossBlockMulti]
        encoder.anysat.model.blocks[-1]    -> the cross-attention combiner
        encoder.anysat.model.norm_pre      -> pre-norm LayerNorm
        encoder.anysat.model.cls_token     -> CLS token parameter
        encoder.anysat.model.projector_s2  -> S2 modality projector
        encoder.anysat.spatial_encoder     -> shared sub-patch transformer

    Modes:
        'frozen'       -> nothing trainable (linear-probing-style)
        'proportional' -> unfreeze ceil(num_blocks/4) trailing blocks, the SAME
                          rule used by the Copernicus & HyperFree fine-tuning
                          scripts. For AnySat (7 blocks) this is 2 blocks,
                          matching the 1/3-of-network adaptation those backbones
                          get (4/12). Use this for a fair cross-backbone comparison.
        'last_block'   -> unfreeze blocks[-1] (combiner) + norm_pre + cls_token
        'last_n'       -> unfreeze the last `n` blocks (manual) + norm_pre + cls_token
        'projector'    -> unfreeze projector_s2 only (adapt spectral mapping)
        'full'         -> unfreeze everything
    """
    # Freeze everything first
    for p in encoder.parameters():
        p.requires_grad = False

    if mode == "frozen":
        print("[INFO] Backbone fully frozen (linear-probing style).")
        return

    if mode == "full":
        for p in encoder.parameters():
            p.requires_grad = True
        print("[INFO] Full fine-tune: all AnySat parameters trainable.")
        return

    model = encoder.anysat.model  # AnyModule

    def _unfreeze_norm_and_cls() -> None:
        """Unfreeze pre-norm and cls token (cheap, helps adaptation)."""
        if hasattr(model, "norm_pre") and isinstance(model.norm_pre, torch.nn.Module):
            for p in model.norm_pre.parameters():
                p.requires_grad = True
        if getattr(model, "cls_token", None) is not None:
            model.cls_token.requires_grad = True

    def _unfreeze_last_k(k: int, tag: str) -> None:
        num_blocks = len(model.blocks)
        k_eff = max(1, min(k, num_blocks))
        unfrozen = 0
        for blk in model.blocks[-k_eff:]:
            for p in blk.parameters():
                p.requires_grad = True
                unfrozen += p.numel()
        _unfreeze_norm_and_cls()
        print(f"[INFO] [{tag}] Unfroze last {k_eff}/{num_blocks} blocks "
              f"(last one is the CrossBlockMulti combiner): "
              f"{unfrozen} params + norm_pre + cls_token.")

    if mode == "proportional":
        # SAME formula as Copernicus/HyperFree: ceil(num_blocks / 4),
        # capped at 4 like their `if num_blocks >= 12: 4` branch.
        num_blocks = len(model.blocks)
        k = 4 if num_blocks >= 12 else math.ceil(num_blocks / 4)
        _unfreeze_last_k(k, "proportional")
        return

    if mode == "last_block":
        _unfreeze_last_k(1, "last_block")
        return

    if mode == "last_n":
        _unfreeze_last_k(n, "last_n")
        return

    if mode == "projector":
        # [MOD-L8] --unfreeze projector: proiettore della modalita' giusta
        modality = getattr(encoder.config, "modality", "s2")
        proj = getattr(model, f"projector_{modality}", None)
        if proj is None:
            raise AttributeError(
                f"projector_{modality} not found on AnyModule; check modality name."
            )
        for p in proj.parameters():
            p.requires_grad = True
        # pad_parameter resta fisso (e' il valore "banda mancante" del pretraining)
        if hasattr(proj, "pad_parameter"):
            proj.pad_parameter.requires_grad = False
        n_proj = sum(p.numel() for p in proj.parameters() if p.requires_grad)
        print(f"[INFO] Unfroze {modality} projector only: {n_proj} params.")
        return

    raise ValueError(f"Unknown unfreeze mode: '{mode}'")


# =============================================================================
#  DEBUG HELPERS — forward calls CHANGED, logic UNCHANGED
# =============================================================================
@torch.no_grad()
def log_first_batch_shapes(
    loader: DataLoader, encoder: torch.nn.Module,
    device: torch.device, use_amp: bool, patch_size_m: int,
) -> None:
    encoder.eval()
    for batch in loader:
        batch_dev = _build_batch_dev(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            fmap = anysat_forward_patch(encoder, batch_dev, patch_size_m)
        for k, v in batch.items():
            if torch.is_tensor(v) and k != "label":
                # [MOD-L8] stampa tutte le chiavi di input
                print(f"[INFO] First batch '{k}' shape: {tuple(v.shape)}")
        print(f"[INFO] First batch patch feature map shape: {tuple(fmap.shape)}")
        break


def gradient_sanity_check(
    student: torch.nn.Module, loader: DataLoader, device: torch.device,
    center: torch.Tensor, teacher_cache: Dict[str, torch.Tensor], use_amp: bool,
    lambda_center: float, lambda_distill: float, lambda_anom: float,
    anom_margin: float, patch_size_m: int,
) -> None:
    print("[INFO] Running gradient sanity check (single batch, full-loss formula).")
    student.train()

    batch = None
    for batch in loader:
        if batch is not None:
            break
    if batch is None:
        raise RuntimeError("Gradient sanity check failed: empty training loader.")

    batch_dev = _build_batch_dev(batch, device)
    labels = batch["label"].to(device)
    paths = batch["path"]

    lambda_center_eff = lambda_center
    lambda_distill_eff = lambda_distill
    if lambda_center_eff == 0.0 and lambda_distill_eff == 0.0:
        lambda_distill_eff = 1.0
        print("[WARN] lambda_center and lambda_distill are 0; "
              "using lambda_distill=1.0 for gradient sanity check.")

    student.zero_grad(set_to_none=True)
    center_device = center.to(device)

    with torch.set_grad_enabled(True):
        with torch.cuda.amp.autocast(enabled=use_amp):
            z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)

            fmap = anysat_forward_patch(student, batch_dev, patch_size_m)
            z_student = embedding_from_patch_map(fmap)

            normal_mask = (labels == 0)
            anom_mask = (labels == 1)

            center_losses = []
            if normal_mask.any():
                z_norm = z_student[normal_mask]
                diff = z_norm - center_device.to(z_norm.dtype)
                center_losses.append(diff.pow(2).sum(dim=1).mean())
            if anom_mask.any():
                z_anom = z_student[anom_mask]
                d_anom = torch.norm(z_anom - center_device.to(z_anom.dtype), dim=1)
                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                center_losses.append(lambda_anom * (margin_term ** 2).mean())

            loss_center_total = sum(center_losses) if center_losses else \
                torch.tensor(0.0, device=device, dtype=z_student.dtype)

            diff_distill = z_student - z_teacher.to(z_student.dtype)
            loss_distill = diff_distill.pow(2).sum(dim=1).mean()
            loss = lambda_center_eff * loss_center_total + lambda_distill_eff * loss_distill

        loss.backward()

    trainable = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    params_with_grad = [(n, p) for n, p in trainable if p.grad is not None]
    params_with_nonzero = [
        (n, p) for n, p in params_with_grad if p.grad.detach().abs().sum().item() > 0.0
    ]
    print(f"[INFO] Trainable params: {len(trainable)}")
    print(f"[INFO] Params with grad: {len(params_with_grad)}")
    for n, p in params_with_grad[:3]:
        print(f"[INFO] Grad norm sample: {n} -> {float(p.grad.detach().norm().item()):.6e}")

    if len(params_with_nonzero) == 0:
        raise RuntimeError(
            "Gradient sanity check failed: no non-zero gradients on trainable parameters."
        )
    student.zero_grad(set_to_none=True)


# =============================================================================
#  TRAIN ONE EPOCH — forward calls CHANGED, all loss logic UNCHANGED
#  (including the _pre/_post handling you added)
# =============================================================================
def train_one_epoch(
    teacher: torch.nn.Module,  # unused; kept for signature parity
    student: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    center: torch.Tensor,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler,
    lambda_center: float,
    lambda_distill: float,
    lambda_anom: float,
    anom_margin: float,
    teacher_cache: Dict[str, torch.Tensor],
    patch_size_m: int,
    margin_only: bool = False,
) -> float:
    student.train()
    running_loss = 0.0
    num_batches = 0
    center_device = center.to(device)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch", leave=False,
    ):
        labels_cpu = batch["label"]
        paths = batch["path"]
        optimizer.zero_grad(set_to_none=True)

        # _post mask: only _post tiles take part in center/margin losses.
        # _pre tiles contribute only to distillation (keeps them close to the
        # teacher, since PatchCore uses _pre as the memory bank).
        is_post_cpu = torch.tensor(
            ["_post" in Path(p).name for p in paths], dtype=torch.bool
        )

        if margin_only:
            # ======== MARGIN-ONLY MODE ========
            anom_post_mask_cpu = (labels_cpu == 1) & is_post_cpu
            if not anom_post_mask_cpu.any():
                continue

            # Subset the AnySat dict tensors along the batch dim
            # [MOD-L8] subset generico su tutte le chiavi di input
            sub = {
                k: v[anom_post_mask_cpu].to(device, non_blocking=True)
                for k, v in batch.items()
                if torch.is_tensor(v) and k != "label"
            }
            with torch.cuda.amp.autocast(enabled=use_amp):
                fmap = anysat_forward_patch(student, sub, patch_size_m)
                z_anom = embedding_from_patch_map(fmap)
                d_anom = torch.norm(z_anom - center_device.to(z_anom.dtype), dim=1)
                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                loss = lambda_anom * (margin_term ** 2).mean()

        else:
            # ======== FULL LOSS MODE ========
            labels = labels_cpu.to(device)
            is_post = is_post_cpu.to(device)
            batch_dev = _build_batch_dev(batch, device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)

                fmap = anysat_forward_patch(student, batch_dev, patch_size_m)
                z_student = embedding_from_patch_map(fmap)

                # center loss only on _post normals; margin only on _post anomalies
                normal_mask = (labels == 0) & is_post
                anom_mask = (labels == 1) & is_post

                center_losses = []
                if normal_mask.any():
                    z_norm = z_student[normal_mask]
                    diff = z_norm - center_device.to(z_norm.dtype)
                    center_losses.append(diff.pow(2).sum(dim=1).mean())
                if anom_mask.any():
                    z_anom = z_student[anom_mask]
                    d_anom = torch.norm(z_anom - center_device.to(z_anom.dtype), dim=1)
                    margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                    center_losses.append(lambda_anom * (margin_term ** 2).mean())

                loss_center_total = sum(center_losses) if center_losses else \
                    torch.tensor(0.0, device=device, dtype=z_student.dtype)

                # distillation on ALL samples (_pre and _post)
                diff_distill = z_student - z_teacher.to(z_student.dtype)
                loss_distill = diff_distill.pow(2).sum(dim=1).mean()

                loss = lambda_center * loss_center_total + lambda_distill * loss_distill

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)


# =============================================================================
#  METRICS — UNCHANGED from Copernicus
# =============================================================================
def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos_mask = labels == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores)
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    ranks = np.empty_like(scores_sorted, dtype=float)
    i = 0
    rank = 1
    while i < len(scores_sorted):
        j = i
        while j < len(scores_sorted) and scores_sorted[j] == scores_sorted[i]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        ranks[i:j] = avg_rank
        rank += (j - i)
        i = j

    sum_pos = ranks[labels_sorted == 1].sum()
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    order = np.argsort(-scores)
    scores_sorted = scores[order]
    labels_sorted = labels[order].astype(np.int64)

    tp = 0
    fp = 0
    fn = int(labels_sorted.sum())
    best_f1 = -1.0
    best_thresh = float("inf")

    i = 0
    while i < len(scores_sorted):
        score = scores_sorted[i]
        j = i
        while j < len(scores_sorted) and scores_sorted[j] == score:
            j += 1
        while i < j:
            if labels_sorted[i] == 1:
                tp += 1
                fn -= 1
            else:
                fp += 1
            i += 1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = score

    return best_thresh, best_f1


# =============================================================================
#  PATCHCORE EVALUATION — forward call CHANGED (uses 'dense'), logic UNCHANGED
# =============================================================================
'''
@torch.no_grad()
def evaluate_patchcore(
    encoder: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    patch_size_m: int,
    output_modality: str,
) -> Dict[str, float | List[List[int]]]:
    encoder.eval()
    memory_sets: List[pc_utils.FeatureSet] = []
    normal_test_sets: List[pc_utils.FeatureSet] = []
    anomalous_sets: List[pc_utils.FeatureSet] = []
    label_map: Dict[str, int] = {}

    with tqdm(loader, desc="PatchCore: extracting features (val)", unit="batch", leave=False) as pbar:
        for batch in pbar:
            batch_dev = _build_batch_dev(batch, device)
            labels = batch["label"].cpu().numpy()
            paths = batch["path"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                # Use the DENSE map for PatchCore (richer sub-patch resolution)
                feats = anysat_forward_patch(
                    encoder, batch_dev, patch_size_m
                )

            feats = feats.detach().cpu()  # [B, C, H, W]
            B, C, H, W = feats.shape

            for i in range(B):
                img_name = Path(paths[i]).name
                lbl = int(labels[i])
                fmap = feats[i]

                patches = pc_utils.flatten_feature_map(fmap)
                fs = pc_utils.FeatureSet(
                    image_name=img_name,
                    patches=patches,
                    spatial_size=(H, W),
                )
                label_map[img_name] = lbl

                # _pre -> memory bank ; _post -> test (normal/anomalous)
                if "_pre" in img_name:
                    memory_sets.append(fs)
                elif "_post" in img_name:
                    if lbl == 0:
                        normal_test_sets.append(fs)
                    else:
                        anomalous_sets.append(fs)

    print(f"[PatchCore] Memory Bank (PRE): {len(memory_sets)}")
    print(f"[PatchCore] Normal Test (POST-NN): {len(normal_test_sets)}")
    print(f"[PatchCore] Anomaly Test (POST-NA): {len(anomalous_sets)}")

    bank = pc_memory_bank.MemoryBank(
        sampling_ratio=PATCHCORE_SAMPLING_RATIO,
        coreset_method=PATCHCORE_CORESET_METHOD,
        device=device,
    )
    bank.build(memory_sets)

    full_test_set = normal_test_sets + anomalous_sets
    image_scores, _ = bank.compute_anomaly_scores(full_test_set, reduction="mean")

    scores_list: List[float] = []
    labels_list: List[int] = []
    for name, score in image_scores:
        lbl = label_map[Path(name).name]
        scores_list.append(score)
        labels_list.append(lbl)

    scores_np = np.asarray(scores_list, dtype=np.float32)
    labels_np = np.asarray(labels_list, dtype=np.int64)

    auroc = compute_auroc(scores_np, labels_np)
    best_thresh, best_f1 = best_f1_threshold(scores_np, labels_np)

    preds = scores_np >= best_thresh
    tp = int(((preds == 1) & (labels_np == 1)).sum())
    tn = int(((preds == 0) & (labels_np == 0)).sum())
    fp = int(((preds == 1) & (labels_np == 0)).sum())
    fn = int(((preds == 0) & (labels_np == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / max(len(labels_np), 1)

    return {
        "auroc": auroc,
        "best_f1": best_f1,
        "best_thresh": float(best_thresh),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
'''
# =============================================================================
#  SUBSPACE AD EVALUATION (Replaces PatchCore)
# =============================================================================
@torch.no_grad()
def evaluate_subspacead(
    encoder: torch.nn.Module, loader: DataLoader, device: torch.device,
    use_amp: bool, patch_size_m: int, tau: float = 0.99, rho: float = 0.05,
) -> Dict[str, float | List[List[int]]]:
    encoder.eval()
    pre_tensors, post_tensors, post_labels = [], [], []
    sum_x, n_patches, C_dim = None, 0, None

    with tqdm(loader, desc="SubspaceAD (Val)", unit="batch", leave=False) as pbar:
        for batch in pbar:
            batch_dev = _build_batch_dev(batch, device)
            labels = batch["label"].cpu().numpy()
            paths = batch["path"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                feats = anysat_forward_patch(encoder, batch_dev, patch_size_m)
            
            feats = feats.detach().cpu()
            B, C, H, W = feats.shape
            if C_dim is None: C_dim = C

            for i in range(B):
                img_name = Path(paths[i]).name
                lbl = int(labels[i])
                t_flat = feats[i].view(C, -1).T
                
                if "_pre" in img_name:
                    pre_tensors.append(t_flat)
                    if sum_x is None: sum_x = torch.zeros(C, dtype=torch.float64)
                    sum_x += t_flat.sum(dim=0).double()
                    n_patches += t_flat.shape[0]
                elif "_post" in img_name:
                    post_tensors.append(t_flat)
                    post_labels.append(lbl)

    if n_patches == 0: return {"auroc": float("nan"), "best_f1": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "confusion_matrix": [[0,0],[0,0]]}

    mu = (sum_x / n_patches).float().to(device)
    cov = torch.zeros((C_dim, C_dim), device=device, dtype=torch.float64)
    for t_flat in pre_tensors:
        x_centered = t_flat.to(device) - mu
        cov += (x_centered.T.double() @ x_centered.double())
    cov = (cov / (n_patches - 1)).float()

    # eigh calcolato su CPU (non su GPU/cusolver): su urania (driver 470 /
    # CUDA 11.4) cusolverDnCreate falliva con CUSOLVER_STATUS_INTERNAL_ERROR.
    # cov e' solo C_dim x C_dim (768x768): su CPU costa millisecondi, stesso
    # dtype float32 di prima -> risultato equivalente. Poi si torna su device.
    L, V = torch.linalg.eigh(cov.cpu())
    L, V = L.to(device), V.to(device)
    L, idx = torch.sort(L, descending=True)
    V = V[:, idx]
    explained_variance = torch.cumsum(L, dim=0) / torch.sum(L)
    r = torch.searchsorted(explained_variance, tau).item() + 1
    C_pca = V[:, :r]
    print(f"[SubspaceAD] PCA Val: Trattenute {r}/{C_dim} componenti.")

    image_scores = []
    for t_flat in post_tensors:
        x_centered = t_flat.to(device) - mu
        x_proj = x_centered @ C_pca @ C_pca.T
        res = torch.norm(x_centered - x_proj, p=2, dim=1) ** 2
        res_sorted, _ = torch.sort(res, descending=True)
        img_score = res_sorted[:max(1, int(len(res_sorted) * rho))].mean().item()
        image_scores.append(img_score)

    scores_np = np.asarray(image_scores, dtype=np.float32)
    labels_np = np.asarray(post_labels, dtype=np.int64)
    auroc = compute_auroc(scores_np, labels_np)
    best_thresh, best_f1 = best_f1_threshold(scores_np, labels_np)

    preds = scores_np >= best_thresh
    tp = int(((preds == 1) & (labels_np == 1)).sum())
    tn = int(((preds == 0) & (labels_np == 0)).sum())
    fp = int(((preds == 1) & (labels_np == 0)).sum())
    fn = int(((preds == 0) & (labels_np == 1)).sum())

    return {
        "auroc": auroc, "best_f1": best_f1, "best_thresh": float(best_thresh),
        "accuracy": (tp + tn) / max(len(labels_np), 1),
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }

# =============================================================================
#  ORCHESTRATION — model construction CHANGED (torch.hub), flow UNCHANGED
# =============================================================================
def _check_teacher_cache_patch(data, cache_path, patch_size_m, legacy_patch_size_m=None):
    """[MOD-GRID] Non riusare una teacher cache calcolata con un'altra patch size.

    Le embedding del teacher (media dei token di patch) dipendono dalla patch:
    ricaricare quella della griglia 8x8 in un run 4x4 non darebbe errori ma
    falserebbe in silenzio center e distillation. Le cache salvate prima di
    questa modifica non hanno 'patch_size_m': si assume legacy_patch_size_m
    (None = non controllabile, nessun blocco).
    """
    cached = data.get("patch_size_m", legacy_patch_size_m) if isinstance(data, dict) else None
    if cached is not None and int(cached) != int(patch_size_m):
        raise SystemExit(
            f"[ERRORE] [MOD-GRID] la teacher cache {cache_path} e' stata calcolata con "
            f"patch_size_m={cached} m, ma questo run usa patch_size_m={patch_size_m} m. "
            f"Togli --load-teacher-cache (viene ricalcolata) oppure passa un altro "
            f"--teacher-cache-path.")


def run_training(args: argparse.Namespace, batch_size: int) -> None:
    device = select_device(args.device)
    set_global_seed(args.seed)

    data_root = Path(args.data_root)
    splits_root = Path(args.splits_root)
    train_csv = resolve_csv_path(args.train_csv, splits_root)
    val_csv = resolve_csv_path(args.val_csv, splits_root)

    # S2 normalisation stats + band_map/n_input_bands: dal preset scelto via
    # --dataset-preset (default 'activefire_pairs' = comportamento originale,
    # 10 bande Landsat). Per ActiveFire_baby passare
    # --dataset-preset activefire_baby_pairs (3 bande reali, mappa dedicata).
    # Stats sovrascrivibili con --s2-mean/--s2-std.
    _af_cfg = build_config(args.dataset_preset)
    # [MOD-L8] gestione preset nativo (patch size, output modality, fill, resize)
    modality = _af_cfg.modality
    native = modality != "s2"
    # [MOD-GRID] --img-size non passato: 512 come prima; con --grid si usa
    # l'img_size del preset (128, lo stesso di main.py), cosi' training ed
    # estrazione hanno la stessa geometria e la stessa patch.
    if args.img_size is None:
        args.img_size = _af_cfg.img_size if args.grid is not None else 512
    # [MOD-GRID] patch size dalla griglia nativa richiesta. Idempotente: in
    # caso di OOM main() richiama run_training con gli stessi args.
    if args.grid is not None:
        if native and args.resize_policy:
            _af_cfg.resize_policy = args.resize_policy
        _af_cfg.img_size = args.img_size
        ps_grid = patch_size_for_grid(_af_cfg, args.grid)
        if args.patch_size_m is not None and int(args.patch_size_m) != ps_grid:
            raise SystemExit(
                f"[ERRORE] [MOD-GRID] --grid {args.grid} richiede patch_size_m={ps_grid} m "
                f"ma e' stato passato --patch-size-m {args.patch_size_m}: usane uno solo.")
        args.patch_size_m = ps_grid
        print(f"[INFO] [MOD-GRID] --grid {args.grid} -> patch_size_m = {ps_grid} m "
              f"(img_size {args.img_size} px)")
    # patch size / output modality: CLI > preset nativo > vecchio default
    if args.patch_size_m is None:
        args.patch_size_m = _af_cfg.patch_size_m if native else 160
    if args.output_modality is None:
        args.output_modality = modality
    if native:
        if args.missing_band_fill:
            _af_cfg.missing_band_fill = args.missing_band_fill
        if args.resize_policy:
            _af_cfg.resize_policy = args.resize_policy
        _af_cfg.img_size = args.img_size
        _af_cfg.patch_size_m = args.patch_size_m
        if args.output_grid:
            _af_cfg.output_pool_grid = args.output_grid
    s2_mean, s2_std = get_s2_norm_stats(
        args.s2_mean or _af_cfg.s2_mean, args.s2_std or _af_cfg.s2_std)
    band_map = _af_cfg.floga_to_s2_band_map
    n_input_bands = _af_cfg.n_input_bands
    band_fill_mode = args.band_fill_mode or _af_cfg.band_fill_mode
    fill_slots = (tuple(_af_cfg.neutral_fill_slots)
                  if band_fill_mode == "mean" and _af_cfg.neutral_fill_slots
                  else None)
    if band_fill_mode == "mean" and not fill_slots:
        raise ValueError(f"band_fill_mode='mean' ma il preset "
                         f"'{args.dataset_preset}' non ha neutral_fill_slots.")
    # [MOD-L8] costruzione del builder per l8
    builder = None
    if native:
        builder = builder_from_config(_af_cfg)
        print(f"[INFO] dataset_preset='{args.dataset_preset}' -> {builder.describe()}")
        if _af_cfg.resize_policy == "native_gsd":
            print("[INFO] resize_policy='native_gsd': --img-size ignorato.")
    else:
        print(f"[INFO] dataset_preset='{args.dataset_preset}' -> "
              f"n_input_bands={n_input_bands}, band_map={band_map}, "
              f"band_fill_mode={band_fill_mode}, neutral_fill_slots={fill_slots}")

    img_size = args.img_size
    patch_size_m = args.patch_size_m

    # ---- Datasets ----
    full_train_dataset = ActiveFireAnySatDataset(
        csv_path=train_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
        band_map=band_map, n_input_bands=n_input_bands,
        # [MOD-L8] passa il builder ai dataset
        neutral_fill_slots=fill_slots, builder=builder,
    )
    val_dataset = ActiveFireAnySatDataset(
        csv_path=val_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
        band_map=band_map, n_input_bands=n_input_bands,
        neutral_fill_slots=fill_slots, builder=builder,
    )

    pin_memory = device.type == "cuda"
    full_train_loader = DataLoader(
        full_train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=False,
    )

    # ---- (3) Teacher & student via torch.hub (NO .pth checkpoint) ----
    # build_image_encoder loads AnySat pretrained weights from torch.hub.
    # [MOD-L8] per l8 il modello usa lo stesso config del builder
    config = _af_cfg if native else build_config(args.dataset_preset)
    config.patch_size_m = patch_size_m
    config.img_size = img_size
    config.output_modality = args.output_modality
    # [MOD-GRID] con --grid model.py controlla a ogni forward che la griglia
    # sia davvero GxG (None = nessun controllo, come prima)
    config.patch_grid = args.grid
    # We do per-mode forwards manually here, so the wrapper's extract_modes
    # is irrelevant during fine-tuning.

    # SAFETY CHECK (coerenza): sia teacher che student vengono costruiti da
    # QUESTO stesso config, quindi condividono config.local_ckpt. Il teacher
    # deve essere l'AnySat PRETRAINED "pulito" (non un checkpoint gia'
    # finetunato), altrimenti si finetuna sopra un fine-tuning precedente e
    # il 'teacher' non e' piu' un baseline frozen valido. Se local_ckpt e'
    # valorizzato in config.py, viene stampato qui esplicitamente: controlla
    # che sia None (o il checkpoint AnySat.pth pretrained) prima di lanciare.
    if config.local_ckpt is not None:
        print(f"[WARN] config.local_ckpt = {config.local_ckpt!r} — sia teacher "
              f"che student partiranno da QUESTO checkpoint, non dal pretrained "
              f"AnySat via torch.hub. Se non e' voluto (es. e' rimasto puntato "
              f"a un checkpoint gia' finetunato), imposta local_ckpt=None in "
              f"config.py prima di rilanciare.")
    else:
        print("[INFO] config.local_ckpt = None -> teacher e student caricano "
              "i pesi pretrained AnySat via torch.hub (comportamento atteso).")

    teacher = build_image_encoder(config)
    teacher.to(device)
    teacher.eval()
    teacher.requires_grad_(False)

    student = build_image_encoder(config)
    student.to(device)
    freeze_backbone(student, mode=args.unfreeze, n=args.unfreeze_n)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay,
    )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- Stats ----
    full_labels = [lbl for _, _, lbl in full_train_dataset.samples]
    n_full_norm = sum(1 for l in full_labels if l == 0)
    n_full_anom = sum(1 for l in full_labels if l == 1)
    val_labels = [lbl for _, _, lbl in val_dataset.samples]
    n_val_norm = sum(1 for l in val_labels if l == 0)
    n_val_anom = sum(1 for l in val_labels if l == 1)

    print(f"[INFO] Full train: {len(full_train_dataset)} "
          f"(normals={n_full_norm}, anomalies={n_full_anom})")
    print(f"[INFO] Val: {len(val_dataset)} "
          f"(normals={n_val_norm}, anomalies={n_val_anom})")
    print(f"[INFO] Trainable params: {sum(p.numel() for p in trainable_params)}")
    print(f"[INFO] Device: {device} | patch_size_m={patch_size_m} | img_size={img_size}")
    print(f"[INFO] Unfreeze mode: {args.unfreeze}")
    '''print(f"[INFO] PatchCore: sampling_ratio={PATCHCORE_SAMPLING_RATIO}, "
          f"coreset='{PATCHCORE_CORESET_METHOD}'")'''
    print(f"[INFO] SubspaceAD Val: tau={args.tau}, rho={args.rho}")

    log_first_batch_shapes(full_train_loader, student, device, use_amp, patch_size_m)

    # ---- Teacher cache + center ----
    if args.teacher_cache_path is not None:
        cache_path = Path(args.teacher_cache_path)
    else:
        base_dir = Path(__file__).resolve().parent
        # Nome dipendente anche dal band_fill_mode: una cache "duplicate" non
        # deve MAI essere riusata per "mean" (input diverso -> teacher diverso).
        if native:
            # [MOD-L8] nome cache teacher distinto per l8
            fill_tag = (f"_{_af_cfg.missing_band_fill}_{_af_cfg.resize_policy}"
                        + (f"{img_size}" if _af_cfg.resize_policy == "fixed" else "")
                        + f"_p{patch_size_m}")
        else:
            fill_tag = "" if band_fill_mode == "duplicate" else f"_fill{band_fill_mode}"
            # [MOD-GRID] patch diversa dai 160 m storici -> nome diverso, cosi'
            # la cache della griglia 8x8 non viene ricaricata per sbaglio.
            # Con 160 m il nome resta quello di prima (cache gia' salvate valide).
            if int(patch_size_m) != 160:
                fill_tag += f"_p{patch_size_m}"
        cache_path = base_dir / f"ckpt/{args.dataset_preset}{fill_tag}_teacher_cache_anysat.pt"
    print(f"[INFO] teacher_cache_path = {cache_path}")
    if args.load_teacher_cache and cache_path.exists():
        print(f"[INFO] Loading teacher cache from {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        # [MOD-GRID] le cache vecchie non hanno 'patch_size_m': per s2 erano
        # tutte a 160 m; per l8 la patch e' gia' nel nome del file.
        _check_teacher_cache_patch(data, cache_path, patch_size_m,
                                   legacy_patch_size_m=None if native else 160)
        teacher_cache = data["cache"]
        center_cpu = data["center"]
    else:
        print("[INFO] Computing teacher cache on FULL train set...")
        teacher_cache, center_cpu = precompute_teacher_cache(
            teacher=teacher, loader=full_train_loader,
            device=device, use_amp=use_amp, patch_size_m=patch_size_m,
        )
        if args.save_teacher_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Saving teacher cache to {cache_path}")
            # [MOD-GRID] salvo anche la patch size, per il controllo al reload
            torch.save({"cache": teacher_cache, "center": center_cpu,
                        "patch_size_m": patch_size_m, "img_size": img_size}, cache_path)

    center = center_cpu.to(device)

    # ---- Build the actual train loader for this run ----
    margin_only = (args.lambda_center == 0.0 and args.lambda_distill == 0.0)
    if margin_only:
        print("[INFO] Margin-only mode: training on anomalous samples only.")
        train_dataset = ActiveFireAnySatDataset(
            csv_path=train_csv, data_root=data_root, img_size=img_size,
            s2_mean=s2_mean, s2_std=s2_std, only_label=1,
            band_map=band_map, n_input_bands=n_input_bands,
            neutral_fill_slots=fill_slots, builder=builder,
        )
    else:
        print("[INFO] Full loss mode: normals + anomalies.")
        train_dataset = full_train_dataset

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=False,
    )

    train_labels = [lbl for _, _, lbl in train_dataset.samples]
    print(f"[INFO] Effective train: {len(train_dataset)} "
          f"(normals={sum(1 for l in train_labels if l == 0)}, "
          f"anomalies={sum(1 for l in train_labels if l == 1)})")

    # ---- TEACHER BASELINE (PatchCore on VAL, frozen backbone) ----
    # Gives the frozen-vs-finetuned reference point in the same run.
    # Skip with --no-teacher-baseline if you only care about the student.
    '''if not args.no_teacher_baseline:
        teacher_metrics = evaluate_patchcore(
            encoder=teacher, loader=val_loader, device=device,
            use_amp=use_amp, patch_size_m=patch_size_m,
            output_modality=args.output_modality,
        )
        print(
            "[TEACHER BASELINE - PatchCore] "
            f"auroc={teacher_metrics['auroc']:.4f} "
            f"best_f1={teacher_metrics['best_f1']:.4f} "
            f"acc={teacher_metrics['accuracy']:.4f} "
            f"prec={teacher_metrics['precision']:.4f} "
            f"recall={teacher_metrics['recall']:.4f}"
        )
        print(f"[TEACHER BASELINE - PatchCore] Confusion matrix: "
              f"{teacher_metrics['confusion_matrix']}")

    # Free teacher GPU memory (cache already computed)
    teacher.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()'''
    # ---- TEACHER BASELINE (SubspaceAD on VAL, frozen backbone) ----
    # Gives the frozen-vs-finetuned reference point in the same run.
    # Skip with --no-teacher-baseline if you only care about the student.
    if not args.no_teacher_baseline:
        teacher_metrics = evaluate_subspacead(
            encoder=teacher, loader=val_loader, device=device,
            use_amp=use_amp, patch_size_m=patch_size_m,
            tau=args.tau, rho=args.rho,
        )
        print(
            "[TEACHER BASELINE - SubspaceAD] "
            f"auroc={teacher_metrics['auroc']:.4f} "
            f"best_f1={teacher_metrics['best_f1']:.4f} "
            f"acc={teacher_metrics['accuracy']:.4f}"
        )

    # Free teacher GPU memory (cache already computed)
    teacher.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gradient_sanity_check(
        student=student, loader=train_loader, device=device, center=center,
        teacher_cache=teacher_cache, use_amp=use_amp,
        lambda_center=args.lambda_center, lambda_distill=args.lambda_distill,
        lambda_anom=args.lambda_anom, anom_margin=args.anom_margin,
        patch_size_m=patch_size_m,
    )

    best_auroc = -float("inf")
    out_dir = Path(args.out_ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "anysat_activefire_semisupervised_best.pt"

    for epoch in tqdm(range(args.epochs), desc="Epochs"):
        loss = train_one_epoch(
            teacher=teacher, student=student, loader=train_loader,
            optimizer=optimizer, device=device, center=center,
            use_amp=use_amp, scaler=scaler,
            lambda_center=args.lambda_center, lambda_distill=args.lambda_distill,
            lambda_anom=args.lambda_anom, anom_margin=args.anom_margin,
            teacher_cache=teacher_cache, patch_size_m=patch_size_m,
            margin_only=margin_only,
        )

        '''metrics = evaluate_patchcore(
            encoder=student, loader=val_loader, device=device,
            use_amp=use_amp, patch_size_m=patch_size_m,
            output_modality=args.output_modality,
        )'''
        metrics = evaluate_subspacead(
            encoder=student, loader=val_loader, device=device,
            use_amp=use_amp, patch_size_m=patch_size_m,
            tau=args.tau, rho=args.rho,
        )

        auroc = metrics["auroc"]
        if not math.isnan(auroc) and auroc > best_auroc:
            best_auroc = auroc
            torch.save(
                {
                    "backbone_state_dict": student.state_dict(),
                    "center": center.detach().cpu(),
                    "args": vars(args),
                },
                best_path,
            )

        print(
            f"[Epoch {epoch + 1}/{args.epochs}] loss={loss:.6f} "
            f"SubspaceAD_auroc={metrics['auroc']:.4f} best_f1={metrics['best_f1']:.4f} "
            f"acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f}"
        )
        print(f"[Epoch {epoch + 1}] Confusion matrix: {metrics['confusion_matrix']}")

    print(f"[INFO] Best checkpoint saved to {best_path} (SubspaceAD val AUROC = {best_auroc:.4f})")


def _check_3b_args(args: argparse.Namespace) -> None:
    """[MOD-3B] Preset a 3 bande di ActiveFire grande: niente default pericolosi.

    - --out-ckpt-dir deve essere una cartella NUOVA: il best.pt si chiama sempre
      anysat_activefire_semisupervised_best.pt e nella cartella di default
      (AnySat/ckpt) c'e' quello di ActiveFire a 10 bande.
    - --data-root / --splits-root devono essere la cartella del preset
      (new_split_activefire_3b): con i default (10 bande) ogni tile verrebbe
      scartato per numero di bande sbagliato.
    """
    # [MOD-8B] stessi controlli per il geomatched a 8 bande
    if not args.dataset_preset.startswith(("activefire_3b", "activefire_geo8b")):
        return
    data_dir = Path(build_config(args.dataset_preset).data_dir).resolve()
    errors = []
    default_ckpt = (Path(__file__).resolve().parent / "ckpt").resolve()
    if Path(args.out_ckpt_dir).resolve() == default_ckpt:
        errors.append(f"--out-ckpt-dir e' la cartella di default ({default_ckpt}), dove "
                      f"c'e' il best.pt di ActiveFire a 10 bande: passane una nuova")
    for flag in ("data_root", "splits_root"):
        if Path(getattr(args, flag)).resolve() != data_dir:
            errors.append(f"--{flag.replace('_', '-')} {getattr(args, flag)}: il preset "
                          f"'{args.dataset_preset}' legge {data_dir}")
    if errors:
        raise SystemExit("[ERRORE] [MOD-3B]\n  - " + "\n  - ".join(errors))


def main() -> None:
    args = parse_args()
    _check_3b_args(args)  # [MOD-3B]
    batch_size = args.batch_size
    while True:
        try:
            run_training(args, batch_size=batch_size)
            break
        except RuntimeError as exc:
            message = str(exc).lower()
            if (
                args.auto_batch and "out of memory" in message
                and torch.cuda.is_available() and batch_size > args.min_batch_size
            ):
                new_batch = max(args.min_batch_size, batch_size // 2)
                print(f"[WARN] CUDA OOM at batch size {batch_size}. "
                      f"Retrying with batch size {new_batch}.")
                batch_size = new_batch
                torch.cuda.empty_cache()
                continue
            raise


if __name__ == "__main__":
    main()


"""
EXAMPLE RUNS
------------
python3 train_finetune_anysat_floga_semisupervised.py
--data-root /data/datasets/FLOGA
--splits-root /data/datasets/ndepalma/new_split
--out-ckpt-dir /home/ndepalma/anysat_ckpt
--teacher-cache-path /home/ndepalma/anysat_ckpt/teacher_cache.pt
--img-size 128 --patch-size-m 160
--batch-size 16 --min-batch-size 4
--num-workers 8
--lr 1e-4 --weight-decay 1e-4
--epochs 10
--lambda-center 1.0 --lambda-distill 0.1
--lambda-anom 2.0 --anom-margin 4.0
--unfreeze proportional
--load-teacher-cache
--no-teacher-baseline

python3 train_finetune_anysat_activefire_semisupervised.py \
--dataset-preset activefire_baby_pairs \
--data-root /data/datasets/ndepalma/new_split_activefire_baby \
--splits-root /data/datasets/ndepalma/new_split_activefire_baby \
--out-ckpt-dir /home/ndepalma/anysat_ckpt_baby \
--img-size 128 --patch-size-m 160 \
--batch-size 16 --min-batch-size 4 \
--num-workers 8 \
--lr 1e-4 --weight-decay 1e-4 \
--epochs 10 \
--lambda-center 1.0 --lambda-distill 0.1 \
--lambda-anom 2.0 --anom-margin 4.0 \
--unfreeze proportional
# NOTA: niente --load-teacher-cache qui alla prima run (la cache non esiste
# ancora per questo preset); --teacher-cache-path non passato -> derivato
# automaticamente come .../ckpt/activefire_baby_pairs_teacher_cache_anysat.pt,
# quindi non collide MAI con quella (diversa) calcolata per activefire_pairs.
# Verificare PRIMA di lanciare che config.py abbia local_ckpt=None (vedi
# [WARN]/[INFO] stampato a inizio run_training): teacher e student devono
# partire dall'AnySat pretrained pulito, non da un checkpoint gia' finetunato
# su un altro preset.

# [MOD-L8] NUOVO esempio di lancio
# --- ActiveFire_baby con la modalita' NATIVA Landsat-8 ('l8') ---
python3 train_finetune_anysat_activefire_semisupervised.py \
--dataset-preset activefire_baby_l8 \
--data-root /data/datasets/ndepalma/new_split_activefire_baby \
--splits-root /data/datasets/ndepalma/new_split_activefire_baby \
--out-ckpt-dir /home/ndepalma/anysat_ckpt_baby_l8 \
--batch-size 4 --min-batch-size 1 \
--num-workers 8 \
--lr 1e-4 --weight-decay 1e-4 \
--epochs 10 \
--lambda-center 1.0 --lambda-distill 0.1 \
--lambda-anom 2.0 --anom-margin 4.0 \
--unfreeze proportional
# Default del preset: missing_band_fill=mask, resize_policy=native_gsd
# (tile 30 m -> 10 m/px, es. 256 -> 768 px), patch_size_m=240 (32x32 patch).
# --img-size e' ignorato con native_gsd. Se la VRAM non basta:
#   --resize-policy fixed --img-size 384   (GSD NON coerente, viene stampato un WARN)
# Estrazione feature con lo stesso input:
#   python3 main.py --dataset activefire_baby_l8 --checkpoint-path <best.pt> --output-dir <dir>
"""

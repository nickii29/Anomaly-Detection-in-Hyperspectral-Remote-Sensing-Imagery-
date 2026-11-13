#!/usr/bin/env python3
"""Semi-supervised fine-tuning of Copernicus-FM on ActiveFire with
center + distillation + anomaly margin losses, and PatchCore-based
validation evaluation.

Key points:
    - Uses semi-supervised splits (train includes a subset of anomalies).
    - Teacher Copernicus-FM backbone is frozen and used for:
        * distillation (student stays close to teacher on all samples),
        * defining a normal center from NORMAL training samples only.
    - Student Copernicus-FM backbone is fine-tuned:
        * normals: pulled toward the center (center loss) + distillation.
        * anomalies: pushed away from the center via a margin loss + distillation.
    - PatchCore config (fixed for eval):
        * sampling_ratio = 0.1
        * coreset_method = "random"
        * alternating split on NORMAL val samples: half for memory bank,
          half for normal test, anomalies always in test.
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

# silenzia i warning innocui di tifffile sul tag GDAL_NODATA ('0.0')
logging.getLogger("tifffile").setLevel(logging.ERROR)
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode, resize
from tqdm import tqdm

from config import BackboneConfig, build_config
from model import build_image_encoder
from utils.spectral_meta import resolve_wave_bandwidth

# ============================
#  IMPORT PATCHCORE MODULES
#  (robust search, avoid utils conflicts)
# ============================
from importlib.machinery import SourceFileLoader
import sys


def _find_patchcore_dir() -> Path:
    start = Path(__file__).resolve().parent
    for parent in [start] + list(start.parents):
        candidate = parent / "../../home/mbonsignore/patchcore"
        if (candidate / "utils.py").is_file() and (candidate / "memory_bank.py").is_file():
            return candidate
    fallback = (Path(__file__).resolve().parent / "../../patchcore").resolve()
    if (fallback / "utils.py").is_file() and (fallback / "memory_bank.py").is_file():
        return fallback
    raise FileNotFoundError("PatchCore directory not found (expected patchcore/utils.py and memory_bank.py)")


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

# Restore local utils module if it existed
if _original_utils is not None:
    sys.modules["utils"] = _original_utils
else:
    sys.modules.pop("utils", None)


# Fixed PatchCore config
PATCHCORE_SAMPLING_RATIO = 0.1
PATCHCORE_CORESET_METHOD = "random"


class ActiveFireCsvDataset(Dataset):
    """Load ActiveFire .tif tiles listed in a FLOGA-style CSV with labels.

    Reads <data_root>/<folder>/<sample_name>.tif and keeps the first 8 Landsat
    bands (drops thermal B10/B11) to match the 8 no-thermal bands.

    NUOVO: parametrizzato per dataset diversi da activefire_pairs (es.
    activefire_baby, che ha gia' solo 3 bande native B12/B11/B8A, nessun
    taglio da fare) tramite dataset_type + keep_first_n_bands.
    """

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        img_size: int,
        only_label: int | None = None,
        # NUOVO: quale entry di SPECTRAL_DATABASE usare per risolvere
        # wavelengths/bandwidths (vedi _resolve_meta sotto). Default invariato
        # per non toccare il comportamento su activefire_pairs.
        dataset_type: str = "activefire_pairs",
        # NUOVO: quante bande tenere da tensor[: N] in __getitem__. Default 8
        # = comportamento originale (tensor = tensor[:8]) per activefire_pairs.
        # None = nessun taglio (activefire_baby e' gia' a 3 bande native).
        keep_first_n_bands: int | None = 8,
    ) -> None:
        self.data_root = data_root
        self.img_size = img_size
        self.dataset_type = dataset_type
        self.keep_first_n_bands = keep_first_n_bands
        self.samples: List[Tuple[str, str, int]] = []
        self.wave_cache: torch.Tensor | None = None
        self.band_cache: torch.Tensor | None = None
        self.cache_channels: int | None = None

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

    def _resolve_meta(self, channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self.wave_cache is None
            or self.band_cache is None
            or self.cache_channels != channels
        ):
            # BUG FIX (attivefire_baby): dataset_id era hardcoded a
            # "activefire_pairs" (8 bande). Per un dataset con un numero di
            # canali diverso (es. activefire_baby, 3 bande) questo faceva
            # scattare silenziosamente il fallback in
            # utils/spectral_meta.py:resolve_wave_bandwidth() - waves_np =
            # np.linspace(400, 1000, channels) - cioe' wavelength INVENTATI e
            # fisicamente sbagliati (non i veri B12/B11/B8A a 2200/1610/865nm)
            # passati al hypernetwork wavelength-conditioned. Ora si usa il
            # dataset_type effettivo, che risolve alla entry corretta in
            # SPECTRAL_DATABASE (vedi utils/spectral_meta.py).
            # wave, band = resolve_wave_bandwidth("activefire_pairs", channels, None, None)
            wave, band = resolve_wave_bandwidth(self.dataset_type, channels, None, None)
            self.wave_cache = wave
            self.band_cache = band
            self.cache_channels = channels
        return self.wave_cache, self.band_cache

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample_name, folder, label = self.samples[index]
        path = self.data_root / folder / f"{sample_name}.tif"

        try:
            array = tifffile.imread(path).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            return self.__getitem__((index + 1) % len(self.samples))

        if array.ndim == 2:
            array = array[..., None]
        elif array.ndim == 3 and array.shape[0] < array.shape[2]:
            array = np.moveaxis(array, 0, -1)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float()
        # keep first 8 bands (drop thermal B10/B11 -> 8 no-thermal bands)
        # tensor = tensor[:8]
        # NUOVO: parametrizzato con keep_first_n_bands (default 8, invariato
        # per activefire_pairs). activefire_baby passa None: i .tif hanno
        # gia' solo le 3 bande native B12/B11/B8A, nessun taglio necessario.
        if self.keep_first_n_bands is not None:
            tensor = tensor[: self.keep_first_n_bands]

        original_shape = torch.tensor(tensor.shape[-2:], dtype=torch.int)

        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # per-channel min-max normalization
        for c in range(tensor.shape[0]):
            band = tensor[c]
            bmin = band.min()
            bmax = band.max()
            if (bmax - bmin) > 0:
                tensor[c] = (band - bmin) / (bmax - bmin)

        wave_list, bandwidth = self._resolve_meta(tensor.shape[0])
        meta_info = torch.full((4,), float("nan"), dtype=torch.float32)

        return {
            "image": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "original_shape": original_shape,
            "path": str(path),
            "wavelengths": wave_list.clone(),
            "bandwidth": bandwidth.clone(),
            "meta_info": meta_info,
        }


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    default_data_root = Path("/data/datasets/ndepalma/new_split_activefire")
    default_splits_root = Path("/data/datasets/ndepalma/new_split_activefire")

    parser = argparse.ArgumentParser(
        description=(
            "Semi-supervised fine-tuning of Copernicus-FM backbone on ActiveFire "
            "with center + distillation + anomaly margin losses (PatchCore eval)."
        )
    )
    parser.add_argument("--data-root", type=str, default=str(default_data_root))
    parser.add_argument("--splits-root", type=str, default=str(default_splits_root))

    # NUOVO: quale dataset finetunare (default invariato = activefire_pairs).
    # Deve esistere un'entry corrispondente in config.py:_DATASET_DEFAULTS e
    # in utils/spectral_meta.py:SPECTRAL_DATABASE (per i wavelengths). Vedi
    # blocco di auto-resolve subito dopo parser.parse_args() qui sotto.
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="activefire_pairs",
        help="Dataset da finetunare (es. activefire_pairs, activefire_baby).",
    )

    # Use the SEMI-SUPERVISED splits by default
    parser.add_argument("--train-csv", type=str, default="images_train_semisupervised.csv")
    parser.add_argument("--val-csv", type=str, default="images_val_semisupervised.csv")

    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default="/data/datasets/Copernicus-FM/ckpt/CopernicusFM_ViT_base_varlang_e100.pth",
    )
    parser.add_argument("--out-ckpt-dir", type=str, default=str(base_dir / "ckpt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=max(2, (os.cpu_count() or 4) // 2),
    )

    # Loss weights
    parser.add_argument("--lambda-center", type=float, default=1.0)
    parser.add_argument("--lambda-distill", type=float, default=1.0)
    parser.add_argument(
        "--lambda-anom",
        type=float,
        default=1.0,
        help="Weight for anomaly margin loss (part of the center term).",
    )
    parser.add_argument(
        "--anom-margin",
        type=float,
        default=1.0,
        help="Margin for anomaly distance to center: d_anom >= margin.",
    )

    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--auto-batch", action="store_true", default=True)
    parser.add_argument("--no-auto-batch", dest="auto_batch", action="store_false")
    parser.add_argument("--min-batch-size", type=int, default=4)

    # ===== CACHE OPTIONS (unchanged) =====
    parser.add_argument(
        "--teacher-cache-path",
        type=str,
        default=str(base_dir / "ckpt/activefire_teacher_cache_semisupervised.pt"),
        help="Path to save/load teacher embeddings + center.",
    )
    parser.add_argument(
        "--load-teacher-cache",
        action="store_true",
        help="If set, try to load teacher cache from --teacher-cache-path.",
    )
    parser.add_argument(
        "--save-teacher-cache",
        action="store_true",
        help="If set, save computed teacher cache to --teacher-cache-path.",
    )

    # return parser.parse_args()
    # NUOVO: auto-resolve di data-root/splits-root/teacher-cache-path quando
    # --dataset-type e' diverso da activefire_pairs, SOLO se l'utente non li
    # ha esplicitamente passati (cioe' sono ancora ai default hardcoded per
    # activefire_pairs). Stessa logica gia' usata per HyperFree in questa
    # sessione, cosi' i due backbone restano coerenti tra loro.
    args = parser.parse_args()
    if args.dataset_type != "activefire_pairs":
        _cfg_defaults = build_config(args.dataset_type)
        if args.data_root == str(default_data_root):
            args.data_root = str(_cfg_defaults.data_dir)
        if args.splits_root == str(default_splits_root):
            args.splits_root = str(_cfg_defaults.data_dir)
        if args.teacher_cache_path == str(base_dir / "ckpt/activefire_teacher_cache_semisupervised.pt"):
            args.teacher_cache_path = str(
                base_dir / f"ckpt/{args.dataset_type}_teacher_cache_semisupervised.pt"
            )
    return args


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


def get_feature_map(features: torch.Tensor | List[torch.Tensor]) -> torch.Tensor:
    if isinstance(features, (list, tuple)):
        features = features[-1]
    if features.dim() != 4:
        raise ValueError(f"Expected 4D feature map [B,C,H,W], got {features.shape}")
    return features


def get_embedding(features: torch.Tensor | List[torch.Tensor]) -> torch.Tensor:
    """Average over spatial tokens of the last feature map [B,C,H,W] -> [B,D]."""
    fmap = get_feature_map(features)
    return fmap.flatten(2).mean(dim=2)


def maybe_load_weights(encoder: torch.nn.Module, ckpt_path: Path) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if hasattr(encoder, "load_weights"):
        encoder.load_weights(ckpt_path)
        return
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    msg = encoder.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint from {ckpt_path}: {msg}")


# --------- PRECOMPUTE TEACHER EMBEDDINGS + CENTER (NORMALS ONLY) ---------
@torch.no_grad()
def precompute_teacher_cache(
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Run teacher once on the whole TRAIN loader and cache embeddings by path.
    Center is computed ONLY over NORMAL training samples (label=0).
    """
    teacher.eval()
    cache: Dict[str, torch.Tensor] = {}
    sum_embed = None
    total_normals = 0

    with tqdm(loader, desc="Precomputing teacher embeddings (train)", unit="batch") as pbar:
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            meta_info = batch["meta_info"].to(device, non_blocking=True)
            wavelengths = batch["wavelengths"].to(device, non_blocking=True)
            bandwidth = batch["bandwidth"].to(device, non_blocking=True)
            labels = batch["label"].cpu().numpy()  # [B]
            paths = batch["path"]  # list of str

            with torch.cuda.amp.autocast(enabled=use_amp):
                feats = teacher(images, meta_info, wavelengths, bandwidth)
                z = get_embedding(feats).float().cpu()  # [B,D] on CPU

            # Cache embeddings for ALL samples (normals + anomalies)
            for p, emb in zip(paths, z):
                cache[p] = emb.clone()

            # Accumulate center only on NORMAL samples
            labels_arr = np.asarray(labels, dtype=np.int64)
            normal_mask = labels_arr == 0
            if normal_mask.any():
                z_norm = z[normal_mask]  # [B_norm, D]
                batch_sum = z_norm.sum(dim=0)
                sum_embed = batch_sum if sum_embed is None else sum_embed + batch_sum
                total_normals += z_norm.shape[0]

    if total_normals == 0:
        raise RuntimeError("Cannot initialize center: no NORMAL samples in training loader.")

    center = sum_embed / float(total_normals)  # [D] on CPU
    return cache, center


def freeze_backbone(
    encoder: torch.nn.Module,
    unfreeze_neck_norms: bool = True,
) -> None:
    for param in encoder.parameters():
        param.requires_grad = False

    blocks = None
    blocks_name = None

    # Try to find blocks in the specified order
    if hasattr(encoder, "blocks") and isinstance(getattr(encoder, "blocks"), torch.nn.ModuleList):
        blocks = getattr(encoder, "blocks")
        blocks_name = "blocks"
    elif hasattr(encoder, "encoder") and hasattr(encoder.encoder, "blocks"):
        blocks = encoder.encoder.blocks
        blocks_name = "encoder.blocks"
    elif hasattr(encoder, "backbone") and hasattr(encoder.backbone, "blocks"):
        blocks = encoder.backbone.blocks
        blocks_name = "backbone.blocks"
    elif hasattr(encoder, "transformer") and hasattr(encoder.transformer, "blocks"):
        blocks = encoder.transformer.blocks
        blocks_name = "transformer.blocks"
    elif hasattr(encoder, "model") and hasattr(encoder.model, "blocks"):
        blocks = encoder.model.blocks
        blocks_name = "model.blocks"

    if blocks is not None:
        num_blocks = len(blocks)
        if num_blocks >= 12:
            unfreeze_blocks = 4
        else:
            unfreeze_blocks = math.ceil(num_blocks / 4)

        for blk in blocks[-unfreeze_blocks:]:
            for param in blk.parameters():
                param.requires_grad = True

        if unfreeze_neck_norms:
            for name, module in encoder.named_modules():
                if isinstance(module, torch.nn.LayerNorm):
                    if "blocks." not in name and "encoder.blocks." not in name and "backbone.blocks." not in name and "transformer.blocks." not in name:
                        for param in module.parameters():
                            param.requires_grad = True

        print(f"[INFO] Unfroze last {unfreeze_blocks}/{num_blocks} blocks from {blocks_name}.")
    else:
        # Fallback: unfreeze parameters by name patterns
        for name, param in encoder.named_parameters():
            if (
                "blocks." in name
                or "encoder.blocks." in name
                or "norm" in name
                or "ln" in name
            ):
                param.requires_grad = True
        print("[WARN] Could not locate blocks ModuleList; using name-based unfreeze fallback.")


@torch.no_grad()
def log_first_batch_shapes(
    loader: DataLoader,
    encoder: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> None:
    encoder.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        meta_info = batch["meta_info"].to(device, non_blocking=True)
        wavelengths = batch["wavelengths"].to(device, non_blocking=True)
        bandwidth = batch["bandwidth"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            feats = encoder(images, meta_info, wavelengths, bandwidth)
            fmap = get_feature_map(feats)

        print(f"[INFO] First batch input shape: {tuple(images.shape)}")
        print(f"[INFO] First batch feature map shape: {tuple(fmap.shape)}")
        break


# ============================================================
#  LOSS PRECEDENTE (quella usata finora): center-loss + margin-loss
#  in L2 euclideo, a livello di IMMAGINE (embedding mediato su tutta
#  la griglia di patch), + distillation L2 sull'embedding grezzo.
#  Commentata automaticamente per il test della nuova loss
#  coseno/InfoNCE (vedi blocco "NUOVA LOSS" subito sotto).
#  PER RIPRISTINARE QUESTA VERSIONE: cancella il blocco "NUOVA LOSS"
#  qui sotto e rimuovi le due righe con ''' (apertura/chiusura) che
#  racchiudono questo blocco, cosi' questo codice torna attivo.
#
# RIATTIVATA (NdA): questa e' la stessa identica formula di loss
# (center + margin in L2 euclideo grezzo + distillation L2) gia'
# usata in HyperFree (train_finetune_hyperfree_activefire_semisupervised.py,
# verificato riga per riga in questa sessione) e per cui la convenzione
# anom_margin=100 e' calibrata (vedi ckpt_matteo_margin100/ e il docx:
# "margin fissato per backbone: 1,3 per HyperFree, 100,0 per Copernicus-FM").
# La loss coseno/InfoNCE sotto era solo un test, mai portata su HyperFree:
# per confrontare i due backbone sulla stessa formula di loss va usata
# QUESTA versione, non quella nuova. Rimane cosi' finche' non decidete
# diversamente.
# ============================================================
# '''
def gradient_sanity_check(
    student: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    center: torch.Tensor,
    teacher_cache: Dict[str, torch.Tensor],
    use_amp: bool,
    lambda_center: float,
    lambda_distill: float,
    lambda_anom: float,
    anom_margin: float,
) -> None:
    print("[INFO] Running gradient sanity check (single batch, full-loss formula).")

    student.train()

    # Grab one batch
    batch = None
    for batch in loader:
        if batch is not None:
            break
    if batch is None:
        raise RuntimeError("Gradient sanity check failed: empty training loader.")

    images = batch["image"].to(device, non_blocking=True)
    meta_info = batch["meta_info"].to(device, non_blocking=True)
    wavelengths = batch["wavelengths"].to(device, non_blocking=True)
    bandwidth = batch["bandwidth"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    paths = batch["path"]

    # Ensure we always test full-loss gradient flow, even if training is margin-only
    lambda_center_eff = lambda_center
    lambda_distill_eff = lambda_distill
    if lambda_center_eff == 0.0 and lambda_distill_eff == 0.0:
        lambda_distill_eff = 1.0
        print(
            "[WARN] lambda_center and lambda_distill are 0; "
            "using lambda_distill=1.0 for gradient sanity check."
        )

    student.zero_grad(set_to_none=True)
    center_device = center.to(device)

    with torch.set_grad_enabled(True):
        with torch.cuda.amp.autocast(enabled=use_amp):
            z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)  # [B,D]

            student_features = student(images, meta_info, wavelengths, bandwidth)
            z_student = get_embedding(student_features)  # [B,D]

            normal_mask = (labels == 0)
            anom_mask = (labels == 1)

            center_losses = []
            if normal_mask.any():
                z_norm = z_student[normal_mask]
                diff_center_norm = z_norm - center_device.to(z_norm.dtype)
                loss_center_norm = diff_center_norm.pow(2).sum(dim=1).mean()
                center_losses.append(loss_center_norm)

            if anom_mask.any():
                z_anom = z_student[anom_mask]
                diff_anom = z_anom - center_device.to(z_anom.dtype)
                d_anom = torch.norm(diff_anom, dim=1)
                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                loss_anom_margin = (margin_term ** 2).mean()
                center_losses.append(lambda_anom * loss_anom_margin)

            if len(center_losses) > 0:
                loss_center_total = sum(center_losses)
            else:
                loss_center_total = torch.tensor(0.0, device=device, dtype=z_student.dtype)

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

    sample_norms = []
    for n, p in params_with_grad[:3]:
        grad_norm = float(p.grad.detach().norm().item())
        sample_norms.append((n, grad_norm))
    if sample_norms:
        for name, gnorm in sample_norms:
            print(f"[INFO] Grad norm sample: {name} -> {gnorm:.6e}")

    if len(params_with_nonzero) == 0:
        raise RuntimeError(
            "Gradient sanity check failed: no non-zero gradients on trainable parameters."
        )

    # Clean up grads before real training
    student.zero_grad(set_to_none=True)

def train_one_epoch(
    teacher: torch.nn.Module,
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
    margin_only: bool = False,
) -> float:
    student.train()
    running_loss = 0.0
    num_batches = 0

    center_device = center.to(device)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch",
        leave=False,
    ):
        labels_cpu = batch["label"]   # [B] on CPU
        paths = batch["path"]         # list[str]
        optimizer.zero_grad(set_to_none=True)

        # FIX: maschera booleana che identifica le immagini _post sul batch corrente.
        # Le _pre NON partecipano né alla center loss né alla margin loss:
        # contribuiscono solo alla distillation (che mantiene il modello vicino al teacher).
        is_post_cpu = torch.tensor(
            ["_post" in Path(p).name for p in paths], dtype=torch.bool
        )  # [B], su CPU

        if margin_only:
            # ======== MARGIN-ONLY MODE ========
            # Solo _post anomale: _pre e _post normali vengono scartate.
            anom_post_mask_cpu = (labels_cpu == 1) & is_post_cpu
            if not anom_post_mask_cpu.any():
                continue

            images_anom = batch["image"][anom_post_mask_cpu].to(device, non_blocking=True)
            meta_info_anom = batch["meta_info"][anom_post_mask_cpu].to(device, non_blocking=True)
            wavelengths_anom = batch["wavelengths"][anom_post_mask_cpu].to(device, non_blocking=True)
            bandwidth_anom = batch["bandwidth"][anom_post_mask_cpu].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                student_features = student(images_anom, meta_info_anom, wavelengths_anom, bandwidth_anom)
                z_anom = get_embedding(student_features)  # [B_anom, D]

                diff_anom = z_anom - center_device.to(z_anom.dtype)
                d_anom = torch.norm(diff_anom, dim=1)

                # DEBUG: stampa le distanze al centro per verificare che il margine
                # non sia già soddisfatto (se d_anom.mean() > anom_margin, la loss
                # sarà sempre 0 e il modello non impara nulla).
                print(f"[DEBUG margin-only] d_anom mean={d_anom.mean().item():.4f} "
                      f"min={d_anom.min().item():.4f} margin={anom_margin:.4f}")

                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                loss_anom = (margin_term ** 2).mean()
                loss = lambda_anom * loss_anom

        else:
            # ======== FULL LOSS MODE ========
            labels = labels_cpu.to(device)
            is_post = is_post_cpu.to(device)  # [B], su device

            images = batch["image"].to(device, non_blocking=True)
            meta_info = batch["meta_info"].to(device, non_blocking=True)
            wavelengths = batch["wavelengths"].to(device, non_blocking=True)
            bandwidth = batch["bandwidth"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)  # [B,D]

                student_features = student(images, meta_info, wavelengths, bandwidth)
                z_student = get_embedding(student_features)  # [B,D]

                # FIX: center loss solo sulle _post.
                # Le _pre (is_post=False) NON entrano nella center loss:
                # spingere le _pre verso il centro distorcerebbe la geometria
                # perché PatchCore usa _pre diverse (quelle del test) come memory bank.
                normal_mask = (labels == 0) & is_post   # _post normali
                anom_mask   = (labels == 1) & is_post   # _post anomale

                center_losses = []

                if normal_mask.any():
                    z_norm = z_student[normal_mask]
                    diff_center_norm = z_norm - center_device.to(z_norm.dtype)
                    loss_center_norm = diff_center_norm.pow(2).sum(dim=1).mean()
                    center_losses.append(loss_center_norm)

                if anom_mask.any():
                    z_anom = z_student[anom_mask]
                    diff_anom = z_anom - center_device.to(z_anom.dtype)
                    d_anom = torch.norm(diff_anom, dim=1)

                    # DEBUG: stessa verifica del margine in full mode.
                    print(f"[DEBUG full] d_anom mean={d_anom.mean().item():.4f} "
                          f"min={d_anom.min().item():.4f} margin={anom_margin:.4f}")

                    margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                    loss_anom_margin = (margin_term ** 2).mean()
                    center_losses.append(lambda_anom * loss_anom_margin)

                if center_losses:
                    loss_center_total = sum(center_losses)
                else:
                    loss_center_total = torch.tensor(0.0, device=device, dtype=z_student.dtype)

                # FIX: distillation su TUTTI i campioni del batch (sia _pre che _post).
                # Le _pre contribuiscono solo qui: vogliamo che il modello non dimentichi
                # come rappresentare le immagini pre-evento, perché sono la memory bank del test.
                diff_distill = z_student - z_teacher.to(z_student.dtype)
                loss_distill = diff_distill.pow(2).sum(dim=1).mean()

                loss = lambda_center * loss_center_total + lambda_distill * loss_distill

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)
# '''

# ============================================================
#  NUOVA LOSS (test) — center-loss + margin-loss L2 euclideo ->
#  InfoNCE asimmetrico + hinge in spazio coseno. Ancora a livello
#  di IMMAGINE (stesso embedding mediato da get_embedding()); il
#  passo successivo, se questo test va bene, e' portarla a livello
#  di patch.
#  Per tornare alla loss precedente: cancella questo blocco intero
#  e decommenta il blocco sopra (rimuovi le due righe con ''').
#  NEW_LOSS_TEMPERATURE e' l'unico iperparametro nuovo, non esposto
#  da CLI di proposito per un test rapido: modificalo qui per
#  provare altri valori (range ragionevole: 0.05 - 0.2).
#
# DISATTIVATA (NdA): formula diversa da quella usata in HyperFree
# (coseno/InfoNCE normalizzato invece di L2 euclideo grezzo) e non
# calibrata per anom_margin=100 (qui la distanza coseno e' limitata a
# [0,2], quindi un margin=100 satura il termine e non da' segnale utile).
# Blocco lasciato qui per riprenderlo in futuro se si vuole testare
# davvero questa formula (richiede pero' un margin coerente, es. 0.x-2,
# e la stessa modifica andrebbe portata anche su HyperFree per restare
# confrontabili). Per riattivarla: rimuovi le due righe con '''
# (apertura/chiusura) subito sotto/sopra.
# ============================================================
'''
NEW_LOSS_TEMPERATURE = 0.1


def _l2n(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize lungo `dim` (robusto a vettori nulli)."""
    return x / (x.norm(dim=dim, keepdim=True) + eps)


def gradient_sanity_check(
    student: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    center: torch.Tensor,
    teacher_cache: Dict[str, torch.Tensor],
    use_amp: bool,
    lambda_center: float,
    lambda_distill: float,
    lambda_anom: float,
    anom_margin: float,
) -> None:
    print("[INFO] Running gradient sanity check (single batch, NEW cosine/InfoNCE loss).")

    student.train()

    batch = None
    for batch in loader:
        if batch is not None:
            break
    if batch is None:
        raise RuntimeError("Gradient sanity check failed: empty training loader.")

    images = batch["image"].to(device, non_blocking=True)
    meta_info = batch["meta_info"].to(device, non_blocking=True)
    wavelengths = batch["wavelengths"].to(device, non_blocking=True)
    bandwidth = batch["bandwidth"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    paths = batch["path"]

    lambda_center_eff = lambda_center
    lambda_distill_eff = lambda_distill
    if lambda_center_eff == 0.0 and lambda_distill_eff == 0.0:
        lambda_distill_eff = 1.0
        print(
            "[WARN] lambda_center and lambda_distill are 0; "
            "using lambda_distill=1.0 for gradient sanity check."
        )

    student.zero_grad(set_to_none=True)
    center_n = _l2n(center.to(device).float())

    with torch.set_grad_enabled(True):
        with torch.cuda.amp.autocast(enabled=use_amp):
            z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)

            student_features = student(images, meta_info, wavelengths, bandwidth)
            z_student = get_embedding(student_features).float()

            normal_mask = (labels == 0)
            anom_mask = (labels == 1)

            z_norm_n = _l2n(z_student[normal_mask]) if normal_mask.any() else None
            z_anom_n = _l2n(z_student[anom_mask]) if anom_mask.any() else None

            loss_norm = torch.tensor(0.0, device=device)
            if z_norm_n is not None:
                sim_pos = (z_norm_n * center_n).sum(dim=1) / NEW_LOSS_TEMPERATURE
                if z_anom_n is not None:
                    sim_neg = (z_norm_n @ z_anom_n.t()) / NEW_LOSS_TEMPERATURE
                    neg_sum = torch.exp(sim_neg).sum(dim=1)
                else:
                    neg_sum = torch.zeros_like(sim_pos)
                denom = torch.exp(sim_pos) + 1.0 + neg_sum
                loss_norm = -(sim_pos - torch.log(denom)).mean()

            loss_anom = torch.tensor(0.0, device=device)
            if z_anom_n is not None:
                cos_sim_anom = (z_anom_n * center_n).sum(dim=1)
                d_cos = 1.0 - cos_sim_anom
                margin_term = torch.clamp(anom_margin - d_cos, min=0.0)
                loss_anom = (margin_term ** 2).mean()

            z_teacher_n = _l2n(z_teacher.float())
            z_student_all_n = _l2n(z_student)
            loss_distill = (1.0 - (z_student_all_n * z_teacher_n).sum(dim=1)).mean()

            loss = (
                lambda_center_eff * loss_norm
                + lambda_anom * loss_anom
                + lambda_distill_eff * loss_distill
            )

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


def train_one_epoch(
    teacher: torch.nn.Module,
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
    margin_only: bool = False,
) -> float:
    student.train()
    running_loss = 0.0
    num_batches = 0

    center_n = _l2n(center.to(device).float())

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch",
        leave=False,
    ):
        labels_cpu = batch["label"]
        paths = batch["path"]
        optimizer.zero_grad(set_to_none=True)

        is_post_cpu = torch.tensor(
            ["_post" in Path(p).name for p in paths], dtype=torch.bool
        )

        if margin_only:
            anom_post_mask_cpu = (labels_cpu == 1) & is_post_cpu
            if not anom_post_mask_cpu.any():
                continue

            images_anom = batch["image"][anom_post_mask_cpu].to(device, non_blocking=True)
            meta_info_anom = batch["meta_info"][anom_post_mask_cpu].to(device, non_blocking=True)
            wavelengths_anom = batch["wavelengths"][anom_post_mask_cpu].to(device, non_blocking=True)
            bandwidth_anom = batch["bandwidth"][anom_post_mask_cpu].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                student_features = student(images_anom, meta_info_anom, wavelengths_anom, bandwidth_anom)
                z_anom_n = _l2n(get_embedding(student_features).float())

                cos_sim_anom = (z_anom_n * center_n).sum(dim=1)
                d_cos = 1.0 - cos_sim_anom

                print(f"[DEBUG margin-only NEW-LOSS] d_cos mean={d_cos.mean().item():.4f} "
                      f"min={d_cos.min().item():.4f} margin={anom_margin:.4f}")

                margin_term = torch.clamp(anom_margin - d_cos, min=0.0)
                loss = lambda_anom * (margin_term ** 2).mean()

        else:
            labels = labels_cpu.to(device)
            is_post = is_post_cpu.to(device)

            images = batch["image"].to(device, non_blocking=True)
            meta_info = batch["meta_info"].to(device, non_blocking=True)
            wavelengths = batch["wavelengths"].to(device, non_blocking=True)
            bandwidth = batch["bandwidth"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)

                student_features = student(images, meta_info, wavelengths, bandwidth)
                z_student = get_embedding(student_features).float()

                normal_mask = (labels == 0) & is_post
                anom_mask = (labels == 1) & is_post

                z_norm_n = _l2n(z_student[normal_mask]) if normal_mask.any() else None
                z_anom_n = _l2n(z_student[anom_mask]) if anom_mask.any() else None

                loss_norm = torch.tensor(0.0, device=device, dtype=z_student.dtype)
                if z_norm_n is not None:
                    sim_pos = (z_norm_n * center_n).sum(dim=1) / NEW_LOSS_TEMPERATURE
                    if z_anom_n is not None:
                        sim_neg = (z_norm_n @ z_anom_n.t()) / NEW_LOSS_TEMPERATURE
                        neg_sum = torch.exp(sim_neg).sum(dim=1)
                    else:
                        neg_sum = torch.zeros_like(sim_pos)
                    denom = torch.exp(sim_pos) + 1.0 + neg_sum
                    loss_norm = -(sim_pos - torch.log(denom)).mean()

                loss_anom = torch.tensor(0.0, device=device, dtype=z_student.dtype)
                if z_anom_n is not None:
                    cos_sim_anom = (z_anom_n * center_n).sum(dim=1)
                    d_cos = 1.0 - cos_sim_anom

                    print(f"[DEBUG full NEW-LOSS] d_cos mean={d_cos.mean().item():.4f} "
                          f"min={d_cos.min().item():.4f} margin={anom_margin:.4f}")

                    margin_term = torch.clamp(anom_margin - d_cos, min=0.0)
                    loss_anom = (margin_term ** 2).mean()

                z_teacher_n = _l2n(z_teacher.float())
                z_student_all_n = _l2n(z_student)
                loss_distill = (1.0 - (z_student_all_n * z_teacher_n).sum(dim=1)).mean()

                loss = (
                    lambda_center * loss_norm
                    + lambda_anom * loss_anom
                    + lambda_distill * loss_distill
                )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)
'''


'''def train_one_epoch(
    teacher: torch.nn.Module,  # unused but kept for signature compatibility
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
    margin_only: bool = False,
) -> float:
    """
    Train student using:
      - Full mode (default):
            normals:   center + distillation
            anomalies: margin loss away from center + distillation

      - Margin-only mode (margin_only=True):
            * ignore normals in the loss
            * ignore distillation
            * only anomalies are forwarded through the network
              (batches with only normals are completely skipped)
    """
    student.train()
    running_loss = 0.0
    num_batches = 0

    center_device = center.to(device)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch",
        leave=False,
    ):
        labels_cpu = batch["label"]  # [B] on CPU
        optimizer.zero_grad(set_to_none=True)

        if margin_only:
            # ======== MARGIN-ONLY MODE ========
            anom_mask_cpu = (labels_cpu == 1)
            if not anom_mask_cpu.any():
                # No anomalies in this batch -> skip entirely
                continue

            images_anom = batch["image"][anom_mask_cpu].to(device, non_blocking=True)
            meta_info_anom = batch["meta_info"][anom_mask_cpu].to(device, non_blocking=True)
            wavelengths_anom = batch["wavelengths"][anom_mask_cpu].to(device, non_blocking=True)
            bandwidth_anom = batch["bandwidth"][anom_mask_cpu].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                student_features = student(images_anom, meta_info_anom, wavelengths_anom, bandwidth_anom)
                z_anom = get_embedding(student_features)  # [B_anom, D]

                diff_anom = z_anom - center_device.to(z_anom.dtype)
                d_anom = torch.norm(diff_anom, dim=1)  # [B_anom]

                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                loss_anom = (margin_term ** 2).mean()

                loss = lambda_anom * loss_anom

        else:
            # ======== FULL LOSS MODE (center + distill + margin) ========
            labels = labels_cpu.to(device)  # [B] on device
            images = batch["image"].to(device, non_blocking=True)
            meta_info = batch["meta_info"].to(device, non_blocking=True)
            wavelengths = batch["wavelengths"].to(device, non_blocking=True)
            bandwidth = batch["bandwidth"].to(device, non_blocking=True)
            paths = batch["path"]  # list[str]

            with torch.cuda.amp.autocast(enabled=use_amp):
                # Teacher embeddings from cache (CPU -> device)
                z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)  # [B,D]

                # Student forward
                student_features = student(images, meta_info, wavelengths, bandwidth)
                z_student = get_embedding(student_features)  # [B,D]

                normal_mask = (labels == 0)
                anom_mask = (labels == 1)

                # ----- CENTER PART -----
                center_losses = []

                if normal_mask.any():
                    z_norm = z_student[normal_mask]
                    diff_center_norm = z_norm - center_device.to(z_norm.dtype)
                    loss_center_norm = diff_center_norm.pow(2).sum(dim=1).mean()
                    center_losses.append(loss_center_norm)

                if anom_mask.any():
                    z_anom = z_student[anom_mask]
                    diff_anom = z_anom - center_device.to(z_anom.dtype)
                    d_anom = torch.norm(diff_anom, dim=1)
                    margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                    loss_anom_margin = (margin_term ** 2).mean()
                    center_losses.append(lambda_anom * loss_anom_margin)

                if len(center_losses) > 0:
                    loss_center_total = sum(center_losses)
                else:
                    loss_center_total = torch.tensor(0.0, device=device, dtype=z_student.dtype)

                # ----- DISTILLATION PART -----
                diff_distill = z_student - z_teacher.to(z_student.dtype)
                loss_distill = diff_distill.pow(2).sum(dim=1).mean()

                # ----- TOTAL LOSS -----
                loss = lambda_center * loss_center_total + lambda_distill * loss_distill

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)  '''


# ========= METRIC HELPERS (reused by PatchCore eval) =========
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
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = score

    return best_thresh, best_f1


# ========= PATCHCORE EVALUATION (VAL SET) =========
@torch.no_grad()
def evaluate_patchcore(
    encoder: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float | List[List[int]]]:
    

    encoder.eval()
    memory_sets: List[pc_utils.FeatureSet] = []
    normal_test_sets: List[pc_utils.FeatureSet] = []
    anomalous_sets: List[pc_utils.FeatureSet] = []
    label_map: Dict[str, int] = {}

    with tqdm(loader, desc="PatchCore: extracting features (val)", unit="batch", leave=False) as pbar:
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            meta_info = batch["meta_info"].to(device, non_blocking=True)
            wavelengths = batch["wavelengths"].to(device, non_blocking=True)
            bandwidth = batch["bandwidth"].to(device, non_blocking=True)
            labels = batch["label"].cpu().numpy()  # [B]
            paths = batch["path"]  # list[str]

            with torch.cuda.amp.autocast(enabled=use_amp):
                feats = encoder(images, meta_info, wavelengths, bandwidth)
                feats = get_feature_map(feats)

            feats = feats.detach().cpu()  # [B,C,H,W]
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

                # --- LA TUA NUOVA LOGICA PRE/POST ---
                if "_pre" in img_name:
                    memory_sets.append(fs)
                elif "_post" in img_name:
                    if lbl == 0:
                        normal_test_sets.append(fs)
                    else:
                        anomalous_sets.append(fs)

    print(f"[PatchCore - NUOVA PROPOSTA] Memory Bank (PRE): {len(memory_sets)}")
    print(f"[PatchCore - NUOVA PROPOSTA] Normal Test (POST-NN): {len(normal_test_sets)}")
    print(f"[PatchCore - NUOVA PROPOSTA] Anomaly Test (POST-NA): {len(anomalous_sets)}")

    # Build memory bank
    bank = pc_memory_bank.MemoryBank(
        sampling_ratio=PATCHCORE_SAMPLING_RATIO,
        coreset_method=PATCHCORE_CORESET_METHOD,
        device=device,
    )
    bank.build(memory_sets)

    # Score normal_test + anomalous
    full_test_set = normal_test_sets + anomalous_sets
    image_scores, _ = bank.compute_anomaly_scores(full_test_set, reduction="mean")

    # Collect scores + labels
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


def run_training(args: argparse.Namespace, batch_size: int) -> None:
    device = select_device(args.device)
    set_global_seed(args.seed)

    data_root = Path(args.data_root)
    splits_root = Path(args.splits_root)
    train_csv = resolve_csv_path(args.train_csv, splits_root)
    val_csv = resolve_csv_path(args.val_csv, splits_root)

    # config = build_config("activefire_pairs")
    config = build_config(args.dataset_type)
    config.checkpoint_path = Path(args.teacher_ckpt)
    img_size = config.img_size

    # NUOVO: quante bande tenere per-dataset (vedi ActiveFireCsvDataset sopra).
    # activefire_pairs invariato (8, cioe' il vecchio tensor[:8]);
    # activefire_baby non ha bande da tagliare (gia' 3 native).
    keep_first_n_bands = 8 if args.dataset_type == "activefire_pairs" else None

    # ----------------------------------------------------
    # 1) FULL TRAIN DATASET (for cache + stats)
    # ----------------------------------------------------
    full_train_dataset = ActiveFireCsvDataset(
        csv_path=train_csv,
        data_root=data_root,
        img_size=img_size,
        only_label=None,  # normals + anomalies
        dataset_type=args.dataset_type,
        keep_first_n_bands=keep_first_n_bands,
    )

    # VAL stays the same
    val_dataset = ActiveFireCsvDataset(
        csv_path=val_csv,
        data_root=data_root,
        img_size=img_size,
        only_label=None,
        dataset_type=args.dataset_type,
        keep_first_n_bands=keep_first_n_bands,
    )

    pin_memory = device.type == "cuda"

    full_train_loader = DataLoader(
        full_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Teacher & student
    teacher = build_image_encoder(config)
    maybe_load_weights(teacher, Path(args.teacher_ckpt))
    teacher.to(device)
    teacher.eval()
    teacher.requires_grad_(False)

    student = build_image_encoder(config)
    maybe_load_weights(student, Path(args.teacher_ckpt))
    student.to(device)

    freeze_backbone(student)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Stats from FULL train set
    full_labels = [lbl for _, _, lbl in full_train_dataset.samples]
    n_full_norm = sum(1 for l in full_labels if l == 0)
    n_full_anom = sum(1 for l in full_labels if l == 1)

    # Stats from VAL set
    val_labels = [lbl for _, _, lbl in val_dataset.samples]
    n_val_norm = sum(1 for l in val_labels if l == 0)
    n_val_anom = sum(1 for l in val_labels if l == 1)

    print(f"[INFO] Full train samples: {len(full_train_dataset)} "
          f"(normals={n_full_norm}, anomalies={n_full_anom})")
    print(f"[INFO] Val samples:   {len(val_dataset)} "
          f"(normals={n_val_norm}, anomalies={n_val_anom})")
    print(f"[INFO] Trainable params: {sum(p.numel() for p in trainable_params)}")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] PatchCore config: sampling_ratio={PATCHCORE_SAMPLING_RATIO}, "
          f"coreset_method='{PATCHCORE_CORESET_METHOD}'")

    # Log first batch shapes (input + feature map)
    log_first_batch_shapes(full_train_loader, student, device=device, use_amp=use_amp)

    # ----------------------------------------------------
    # 2) LOAD / BUILD TEACHER CACHE + CENTER (using FULL train)
    # ----------------------------------------------------
    cache_path = Path(args.teacher_cache_path)
    teacher_cache: Dict[str, torch.Tensor]
    center_cpu: torch.Tensor

    if args.load_teacher_cache and cache_path.exists():
        print(f"[INFO] Loading teacher cache from {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        teacher_cache = data["cache"]
        center_cpu = data["center"]
    else:
        print("[INFO] Teacher cache not loaded (flag off or file missing). "
              "Computing cache on FULL train set...")
        teacher_cache, center_cpu = precompute_teacher_cache(
            teacher=teacher,
            loader=full_train_loader,
            device=device,
            use_amp=use_amp,
        )
        if args.save_teacher_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Saving teacher cache to {cache_path}")
            torch.save({"cache": teacher_cache, "center": center_cpu}, cache_path)

    center = center_cpu.to(device)

    # ----------------------------------------------------
    # 3) BUILD THE ACTUAL TRAIN LOADER FOR THIS RUN
    #    - if margin-only: anomalies only (label=1)
    #    - else: full train set (normals + anomalies)
    # ----------------------------------------------------
    margin_only = (args.lambda_center == 0.0 and args.lambda_distill == 0.0)

    if margin_only:
        print("[INFO] Margin-only mode: using ONLY anomalous samples for training.")
        train_dataset = ActiveFireCsvDataset(
            csv_path=train_csv,
            data_root=data_root,
            img_size=img_size,
            only_label=1,  # anomalies only
            dataset_type=args.dataset_type,
            keep_first_n_bands=keep_first_n_bands,
        )
    else:
        print("[INFO] Full loss mode: using normals + anomalies for training.")
        train_dataset = full_train_dataset

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # recompute stats for *actual* train loader
    train_labels = [lbl for _, _, lbl in train_dataset.samples]
    n_train_norm = sum(1 for l in train_labels if l == 0)
    n_train_anom = sum(1 for l in train_labels if l == 1)
    print(f"[INFO] Effective train samples: {len(train_dataset)} "
          f"(normals={n_train_norm}, anomalies={n_train_anom})")

    # After caching, you *can* move teacher off GPU (cache used in training)
    teacher.to("cpu")
    torch.cuda.empty_cache()

    # Gradient sanity check (runs once before training loop)
    gradient_sanity_check(
        student=student,
        loader=train_loader,
        device=device,
        center=center,
        teacher_cache=teacher_cache,
        use_amp=use_amp,
        lambda_center=args.lambda_center,
        lambda_distill=args.lambda_distill,
        lambda_anom=args.lambda_anom,
        anom_margin=args.anom_margin,
    )

    best_auroc = -float("inf")
    out_dir = Path(args.out_ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # best_path = out_dir / "copernicus_activefire_semisupervised_best.pt"
    # NUOVO: nome checkpoint dataset-aware, per non sovrascrivere i run su
    # activefire_pairs (stesso schema gia' usato per HyperFree).
    if args.dataset_type == "activefire_pairs":
        best_filename = "copernicus_activefire_semisupervised_best.pt"
    else:
        best_filename = f"copernicus_{args.dataset_type}_semisupervised_best.pt"
    best_path = out_dir / best_filename

    for epoch in tqdm(range(args.epochs), desc="Epochs"):
        loss = train_one_epoch(
            teacher=teacher,  # unused
            student=student,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            center=center,
            use_amp=use_amp,
            scaler=scaler,
            lambda_center=args.lambda_center,
            lambda_distill=args.lambda_distill,
            lambda_anom=args.lambda_anom,
            anom_margin=args.anom_margin,
            teacher_cache=teacher_cache,
            margin_only=margin_only,
        )

        metrics = evaluate_patchcore(
            encoder=student,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
        )

        auroc = metrics["auroc"]
        if not math.isnan(auroc) and auroc > best_auroc:
            best_auroc = auroc
            torch.save(
                {
                    "backbone_state_dict": student.state_dict(),
                    "center": center.detach().cpu(),
                },
                best_path,
            )

        print(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"loss={loss:.6f} "
            f"PatchCore_auroc={metrics['auroc']:.4f} "
            f"best_f1={metrics['best_f1']:.4f} "
            f"acc={metrics['accuracy']:.4f} "
            f"prec={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f}"
        )
        print(f"[Epoch {epoch + 1}] Confusion matrix (PatchCore): {metrics['confusion_matrix']}")

    print(f"[INFO] Best checkpoint saved to {best_path} (PatchCore AUROC = {best_auroc:.4f})")


def main() -> None:
    args = parse_args()
    batch_size = args.batch_size

    while True:
        try:
            run_training(args, batch_size=batch_size)
            break
        except RuntimeError as exc:
            message = str(exc).lower()
            if (
                args.auto_batch
                and "out of memory" in message
                and torch.cuda.is_available()
                and batch_size > args.min_batch_size
            ):
                new_batch = max(args.min_batch_size, batch_size // 2)
                print(
                    f"[WARN] CUDA OOM at batch size {batch_size}. "
                    f"Retrying with batch size {new_batch}."
                )
                batch_size = new_batch
                torch.cuda.empty_cache()
                continue
            raise


if __name__ == "__main__":
    main()


'''

RUN 1 (safe):                           python3 train_finetune_copernicus_floga_semisupervised.py --data-root ../FLOGA --splits-root "../FLOGA/finetuning data/floga_splits" --teacher-ckpt ckpt/CopernicusFM_ViT_base_varlang_e100.pth --out-ckpt-dir ckpt --epochs 10 --batch-size 4 --min-batch-size 2 --lr 1e-4 --weight-decay 1e-4 --lambda-center 0.3 --lambda-distill 1.0 --lambda-anom 1.0 --anom-margin 0.9 --load-teacher-cache 

RUN 2 (aggressive):                     python3 train_finetune_copernicus_floga_semisupervised.py --data-root ../Datasets/FLOGA --splits-root "../Datasets/FLOGA/finetuning data/floga_splits" --teacher-ckpt ckpt/CopernicusFM_ViT_base_varlang_e100.pth --out-ckpt-dir ckpt --epochs 10 --batch-size 4 --min-batch-size 2 --lr 1e-4 --weight-decay 1e-4 --lambda-center 0.3 --lambda-distill 0.5 --lambda-anom 3.0 --anom-margin 1.3 --load-teacher-cache

RUN 3 (margin only equal to run 2):     python3 train_finetune_copernicus_floga_semisupervised.py --data-root ../Datasets/FLOGA --splits-root "../Datasets/FLOGA/finetuning data/floga_splits" --teacher-ckpt ckpt/CopernicusFM_ViT_base_varlang_e100.pth --out-ckpt-dir ckpt --epochs 10 --batch-size 4 --min-batch-size 2 --lr 1e-4 --weight-decay 1e-4 --lambda-center 0.0 --lambda-distill 0.0 --lambda-anom 3.0 --anom-margin 1.3 --load-teacher-cache

RUN 4 (after gridsearch)                python3 train_finetune_copernicus_floga_semisupervised.py --data-root ../Datasets/FLOGA --splits-root "../Datasets/FLOGA/finetuning data/floga_splits" --teacher-ckpt ckpt/CopernicusFM_ViT_base_varlang_e100.pth --out-ckpt-dir ckpt --epochs 10 --batch-size 4 --min-batch-size 2 --lr 1e-4 --weight-decay 1e-4 --lambda-center 0.5 --lambda-distill 0.3 --lambda-anom 3.0 --anom-margin 1.3 --load-teacher-cache

'''

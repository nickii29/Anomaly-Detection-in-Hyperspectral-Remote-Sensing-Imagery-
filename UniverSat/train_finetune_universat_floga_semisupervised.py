#!/usr/bin/env python3
"""Semi-supervised fine-tuning of UniverSat on FLOGA with
center + distillation + anomaly margin losses, and SubspaceAD-based
validation evaluation.

This is the UniverSat counterpart of
`AnySat/train_finetune_anysat_floga_semisupervised.py`.
The scientific method is IDENTICAL — same three losses, same _pre/_post
split logic, same SubspaceAD validation. Only the backbone "plumbing" changes.

UniverSat is literally "AnySat v2", so the input format is the SAME:
    {"s2": [B, T, 10, H, W], "s2_dates": [B, T]}
That means two of the usual "modification points" (dataset + input dict) are
already satisfied by the Phase-1 extraction code you wrote.

Mapping of the changes vs the AnySat file (the 5 modification points):
    (1) Dataset: IDENTICAL to AnySat — produces {'s2':[1,10,H,W], 's2_dates':[1]}.
        (Class renamed FlogaUniverSatDataset for clarity.)
    (2) Forward: CHANGED. AnySat called
            encoder.anysat(batch, output='patch', patch_size=..)   # channel-LAST
        UniverSat instead calls the encode() API:
            feats, _ = encoder.model.encode(data, patch_size=.., output_grid=G)
        which returns (B, G*G, D) with register tokens already stripped; we
        reshape to channel-FIRST [B, D, G, G].
        CRUCIAL: we call encoder.model.encode() DIRECTLY (not the wrapper's
        forward, which is @torch.no_grad()) so gradients flow into the student.
    (3) Model construction: UNCHANGED pattern — build_image_encoder(config)
        loads UniverSat via from_pretrained (HuggingFace Hub), same as AnySat
        loaded via torch.hub.
    (4) freeze_backbone: CHANGED for UniverSat's block structure. UniverSat's
        trunk is a stack of self-attention blocks (SAx12) under the released
        `_UniverSatModel` core. We auto-detect that ModuleList and unfreeze the
        last k blocks + register tokens + top-level norms. Heavy logging is
        printed so you can VERIFY the detected trunk matches the real model
        (run the introspection snippet in the module docstring at the bottom).
    (5) All forward call sites adapted to universat_forward_patch().

Key points (unchanged from AnySat/Copernicus):
    - Semi-supervised splits (train includes a subset of anomalies).
    - Teacher UniverSat backbone is frozen and used for:
        * distillation (student stays close to teacher on all samples),
        * defining a normal center from NORMAL training samples only.
    - Student UniverSat backbone is fine-tuned:
        * normals: pulled toward the center (center loss) + distillation.
        * anomalies: pushed away from the center via a margin loss + distillation.
    - _pre tiles -> PCA/memory fit; _post tiles -> test (normal/anomalous).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode, resize
from tqdm import tqdm

# Local modules (reuse the Phase-1 backbone wrapper and config/norm helpers)
from config import build_config
# [MOD-GRID] patch size calcolata dalla griglia nativa richiesta (--grid)
from config import patch_size_for_grid
from model import build_image_encoder
from norm_stats import get_s2_norm_stats


# =============================================================================
#  (1) DATASET — IDENTICAL to AnySat (UniverSat uses the same s2 dict)
# =============================================================================
class FlogaUniverSatDataset(Dataset):
    """Load FLOGA .pt tensors listed in a CSV with labels, formatted for UniverSat.

    Output dict per sample:
        {
            "s2":        [1, 10, H, W]  (T=1, 10 S2 channels, normalised)
            "s2_dates":  [1]            (placeholder day-of-year)
            "label":     scalar long
            "path":      str
        }
    """

    # FLOGA -> UniverSat "s2" band map (9 -> 10). Slot 6 (B8) duplicates B8a (idx 8).
    # FLOGA order:     [B2, B3, B4, B5, B6, B7, B11, B12, B8a]  (idx 0..8)
    # UniverSat "s2":  [B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12]
    #   (verified against modality_registry.py WAVELENGTHS['s2'])
    FLOGA_TO_S2_BAND_MAP = (0, 1, 2, 3, 4, 5, 8, 8, 6, 7)

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        img_size: int,
        s2_mean: List[float],
        s2_std: List[float],
        placeholder_doy: int = 120,
        only_label: int | None = None,
    ) -> None:
        self.data_root = data_root
        self.img_size = img_size
        self.placeholder_doy = placeholder_doy
        self.samples: List[Tuple[str, str, int]] = []

        # Normalisation buffers, shaped [10,1,1] for broadcasting on [10,H,W]
        self.s2_mean = torch.tensor(s2_mean, dtype=torch.float32).view(-1, 1, 1)
        self.s2_std = torch.tensor(s2_std, dtype=torch.float32).view(-1, 1, 1)
        self.band_map = torch.tensor(self.FLOGA_TO_S2_BAND_MAP, dtype=torch.long)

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
        path = self.data_root / folder / f"{sample_name}.pt"

        try:
            tensor = torch.load(path, map_location="cpu").float()
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            return self.__getitem__((index + 1) % len(self.samples))

        if tensor.ndim != 3 or tensor.shape[0] != 9:
            print(f"[WARN] Invalid shape for {path}: {tuple(tensor.shape)}")
            return self.__getitem__((index + 1) % len(self.samples))

        # Resize to img_size (bilinear), same as the extraction dataloader
        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # (1a) Reorder + pad 9 -> 10 bands to UniverSat "s2" layout
        tensor = tensor[self.band_map]  # [10, H, W]

        # (1b) Normalise with S2 mean/std (UniverSat "s2" expects standardised SR)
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
#  ARGS — CHANGED slightly vs AnySat: no output_modality knob
# =============================================================================
def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    default_data_root = base_dir / "../FLOGA"
    default_splits_root = base_dir / "../FLOGA/finetuning data/floga_splits"

    parser = argparse.ArgumentParser(
        description=(
            "Semi-supervised fine-tuning of UniverSat backbone on FLOGA "
            "with center + distillation + anomaly margin losses (SubspaceAD eval)."
        )
    )
    parser.add_argument("--data-root", type=str, default=str(default_data_root))
    parser.add_argument("--splits-root", type=str, default=str(default_splits_root))

    parser.add_argument("--train-csv", type=str, default="images_train_semisupervised.csv")
    parser.add_argument("--val-csv", type=str, default="images_val_semisupervised.csv")

    parser.add_argument("--out-ckpt-dir", type=str, default=str(base_dir / "ckpt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--num-workers", type=int, default=max(2, (os.cpu_count() or 4) // 2)
    )

    # ---- UniverSat-specific knobs ----
    # [MOD-GRID] default None -> 160 m come prima (oppure calcolata da --grid)
    parser.add_argument("--patch-size-m", type=int, default=None,
                        help="UniverSat patch size in METRES (multiple of 10). "
                             "Default 160: with img-size 128 @10m this gives an 8x8 "
                             "patch grid, matching the frozen extraction.")
    # [MOD-GRID] griglia NATIVA GxG ottenuta cambiando la patch size
    parser.add_argument("--grid", type=int, default=None,
                        help="[MOD-GRID] Griglia NATIVA delle feature patch (es. 4 -> 4x4): "
                             "patch_size_m = img_size * 10 m / G (128 px -> 320 m). "
                             "Usare lo STESSO --grid in main.py per estrarre con il checkpoint.")
    parser.add_argument("--img-size", type=int, default=128,
                        help="Spatial size (px) tiles are resized to (S2-native 10m).")
    parser.add_argument("--unfreeze", type=str, default="proportional",
                        choices=["proportional", "last_block", "last_n",
                                 "full", "frozen"],
                        help="Which UniverSat parameters to fine-tune. "
                             "'proportional' (default) mirrors the AnySat/"
                             "Copernicus/HyperFree rule for a fair comparison.")
    parser.add_argument("--unfreeze-n", type=int, default=2,
                        help="Number of trailing trunk blocks to unfreeze when "
                             "--unfreeze=last_n.")

    # SubspaceAD params
    parser.add_argument("--tau", type=float, default=0.99, help="PCA explained variance")
    parser.add_argument("--rho", type=float, default=0.05, help="TVaR percentage")

    # Loss weights (UNCHANGED from AnySat)
    parser.add_argument("--lambda-center", type=float, default=1.0)
    parser.add_argument("--lambda-distill", type=float, default=1.0)
    parser.add_argument("--lambda-anom", type=float, default=1.0,
                        help="Weight for anomaly margin loss.")
    parser.add_argument("--anom-margin", type=float, default=1.0,
                        help="Margin for anomaly distance to center: d_anom >= margin.")

    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--auto-batch", action="store_true", default=True)
    parser.add_argument("--no-auto-batch", dest="auto_batch", action="store_false")
    parser.add_argument("--min-batch-size", type=int, default=2)

    # Custom S2 normalisation stats (optional). If omitted, fallback used.
    parser.add_argument("--s2-mean", type=float, nargs=10, default=None,
                        help="10 S2 channel means (UniverSat 's2' order).")
    parser.add_argument("--s2-std", type=float, nargs=10, default=None,
                        help="10 S2 channel stds (UniverSat 's2' order).")

    parser.add_argument("--no-teacher-baseline", action="store_true",
                        help="Skip the frozen-teacher SubspaceAD baseline "
                             "computed once before training.")

    # ===== CACHE OPTIONS (UNCHANGED) =====
    # [MOD-GRID] default None -> ckpt/floga_teacher_cache_universat.pt come prima
    # (con patch diversa da 160 m: ..._p<patch>.pt, per non riusare la cache 8x8)
    parser.add_argument("--teacher-cache-path", type=str, default=None,
                        help="Path to save/load teacher embeddings + center. Default: "
                             "ckpt/floga_teacher_cache_universat.pt (+ _p<patch> se la "
                             "patch non e' 160 m).")
    parser.add_argument("--load-teacher-cache", action="store_true")
    parser.add_argument("--save-teacher-cache", action="store_true")

    return parser.parse_args()


# =============================================================================
#  UTILITIES — UNCHANGED from AnySat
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
#  (2) FEATURE / EMBEDDING EXTRACTION — CHANGED for UniverSat
# =============================================================================
def universat_forward_patch(
    encoder: torch.nn.Module,
    batch_dev: Dict[str, torch.Tensor],
    patch_size_m: int,
) -> torch.Tensor:
    """Run UniverSat and return a channel-FIRST patch map [B, C, H, W].

    Calls encoder.model.encode() DIRECTLY (not the wrapper forward, which is
    @torch.no_grad()) so gradients flow into the student's unfrozen params.

    The output grid side G is derived from the input size and patch size the
    same way config.__post_init__ does: G = H / (patch_size_m / 10). With
    img_size=128 and patch_size_m=160 -> G=8, i.e. an 8x8x768 map, matching
    the frozen extraction.
    """
    data = {"s2": batch_dev["s2"], "s2_dates": batch_dev["s2_dates"]}
    H = batch_dev["s2"].shape[-2]
    gsd = 10  # UniverSat 's2' native resolution (metres/pixel)
    G = max(1, H // (patch_size_m // gsd))

    feats, _ = encoder.model.encode(
        data, patch_size=patch_size_m, output_grid=G
    )  # (B, G*G, D), registers already stripped

    B, N, D = feats.shape
    if N != G * G:
        raise RuntimeError(
            f"UniverSat encode returned {N} tokens but output_grid={G} expects "
            f"{G * G}. Check patch_size_m / img_size."
        )
    feats = feats.reshape(B, G, G, D).permute(0, 3, 1, 2).contiguous()
    return feats  # [B, D, G, G]


def get_feature_map(features: torch.Tensor) -> torch.Tensor:
    """Validate a 4D feature map [B,C,H,W]. (Kept for API parity.)"""
    if features.dim() != 4:
        raise ValueError(f"Expected 4D feature map [B,C,H,W], got {features.shape}")
    return features


def embedding_from_patch_map(fmap: torch.Tensor) -> torch.Tensor:
    """Average over spatial tokens of the patch map [B,C,H,W] -> [B,D].

    Mirrors AnySat/Copernicus get_embedding (mean-pooling), keeping the loss
    space aligned with what the AD pipeline observes (the patch tokens).
    """
    fmap = get_feature_map(fmap)
    return fmap.flatten(2).mean(dim=2)


def _build_batch_dev(batch: dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """Move the UniverSat input tensors to device, dropping non-tensor keys."""
    return {
        "s2": batch["s2"].to(device, non_blocking=True),
        "s2_dates": batch["s2_dates"].to(device, non_blocking=True),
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
                fmap = universat_forward_patch(teacher, batch_dev, patch_size_m)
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
#  (4) FREEZE / UNFREEZE — CHANGED for UniverSat's block structure
# =============================================================================
def _find_trunk(core: nn.Module) -> Tuple[str, nn.ModuleList]:
    """Auto-detect UniverSat's main transformer trunk = the longest ModuleList.

    UniverSat's released core (_UniverSatModel) stacks its self-attention blocks
    (block_type contains 'SAx12' -> 12 blocks) in a ModuleList. The UPE's axial
    blocks form shorter ModuleLists, so the longest one is the SA trunk.
    Returns (name, module_list). Raises if none is found.
    """
    best_name, best = None, None
    for name, mod in core.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            if best is None or len(mod) > len(best):
                best_name, best = name, mod
    if best is None:
        raise RuntimeError("No ModuleList trunk found inside UniverSat core.")
    return best_name, best


def freeze_backbone(
    encoder: torch.nn.Module, mode: str = "proportional", n: int = 2
) -> None:
    """Freeze the UniverSat backbone and selectively unfreeze parts.

    UniverSat structure (via from_pretrained):
        encoder                -> UniverSatWrapper (nn.Module)
        encoder.model          -> _UniverSatHub / UniverSat (HF wrapper)
        encoder.model.model    -> _UniverSatModel (the released core)
        <core>.<trunk>         -> ModuleList of self-attention blocks (SAx12)

    Modes:
        'frozen'       -> nothing trainable (linear-probing style)
        'proportional' -> unfreeze the last k trunk blocks with the SAME rule as
                          the AnySat/Copernicus/HyperFree scripts:
                          k = 4 if num_blocks >= 12 else ceil(num_blocks / 4).
                          For a fair cross-backbone comparison.
        'last_block'   -> unfreeze the last trunk block + registers + norms
        'last_n'       -> unfreeze the last `n` trunk blocks + registers + norms
        'full'         -> unfreeze everything

    NOTE: the trunk is auto-detected and its name is printed. Verify it against
    the real model with the introspection snippet at the bottom of this file,
    and switch to an explicit name here if the detection is ever wrong.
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
        print("[INFO] Full fine-tune: all UniverSat parameters trainable.")
        return

    core = encoder.model.model  # the released _UniverSatModel

    # --- log the core's top-level structure so you can verify the detection ---
    print("[INFO] UniverSat core top-level children:")
    for name, mod in core.named_children():
        n_params = sum(p.numel() for p in mod.parameters())
        print(f"    - {name}: {type(mod).__name__} ({n_params / 1e6:.2f}M params)")

    trunk_name, trunk = _find_trunk(core)
    num_blocks = len(trunk)
    print(f"[INFO] Detected transformer trunk: '{trunk_name}' with {num_blocks} blocks.")

    def _unfreeze_extras() -> int:
        """Unfreeze register tokens (direct params on core) and top-level norms."""
        extra = 0
        for pname, p in core.named_parameters(recurse=False):
            if any(k in pname.lower() for k in ("register", "reg_token", "cls")):
                p.requires_grad = True
                extra += p.numel()
        for cname, cmod in core.named_children():
            if isinstance(cmod, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d,
                                 nn.BatchNorm2d)):
                for p in cmod.parameters():
                    p.requires_grad = True
                    extra += p.numel()
        return extra

    def _unfreeze_last_k(k: int, tag: str) -> None:
        k_eff = max(1, min(k, num_blocks))
        unfrozen = 0
        for blk in trunk[-k_eff:]:
            for p in blk.parameters():
                p.requires_grad = True
                unfrozen += p.numel()
        extra = _unfreeze_extras()
        print(f"[INFO] [{tag}] Unfroze last {k_eff}/{num_blocks} trunk blocks "
              f"({unfrozen} params) + registers/norms ({extra} params).")

    if mode == "proportional":
        # SAME formula as AnySat/Copernicus/HyperFree.
        k = 4 if num_blocks >= 12 else math.ceil(num_blocks / 4)
        _unfreeze_last_k(k, "proportional")
    elif mode == "last_block":
        _unfreeze_last_k(1, "last_block")
    elif mode == "last_n":
        _unfreeze_last_k(n, "last_n")
    else:
        raise ValueError(f"Unknown unfreeze mode: '{mode}'")

    total_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"[INFO] Total trainable params after freeze: {total_trainable}")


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
            fmap = universat_forward_patch(encoder, batch_dev, patch_size_m)
        print(f"[INFO] First batch s2 shape: {tuple(batch['s2'].shape)}")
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

            fmap = universat_forward_patch(student, batch_dev, patch_size_m)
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
            "Gradient sanity check failed: no non-zero gradients on trainable parameters. "
            "Likely the detected trunk is wrong or the encode() path was run under "
            "no_grad — check freeze_backbone logging."
        )
    student.zero_grad(set_to_none=True)


# =============================================================================
#  TRAIN ONE EPOCH — forward calls CHANGED, all loss logic UNCHANGED
#  (including the _pre/_post handling)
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
        # teacher, since the AD pipeline uses _pre as the memory/PCA fit).
        is_post_cpu = torch.tensor(
            ["_post" in Path(p).name for p in paths], dtype=torch.bool
        )

        if margin_only:
            # ======== MARGIN-ONLY MODE ========
            anom_post_mask_cpu = (labels_cpu == 1) & is_post_cpu
            if not anom_post_mask_cpu.any():
                continue

            sub = {
                "s2": batch["s2"][anom_post_mask_cpu].to(device, non_blocking=True),
                "s2_dates": batch["s2_dates"][anom_post_mask_cpu].to(device, non_blocking=True),
            }
            with torch.cuda.amp.autocast(enabled=use_amp):
                fmap = universat_forward_patch(student, sub, patch_size_m)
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

                fmap = universat_forward_patch(student, batch_dev, patch_size_m)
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
#  METRICS — UNCHANGED from AnySat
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
#  SUBSPACE AD EVALUATION — forward call CHANGED, logic UNCHANGED from AnySat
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
                feats = universat_forward_patch(encoder, batch_dev, patch_size_m)

            feats = feats.detach().cpu()
            B, C, H, W = feats.shape
            if C_dim is None:
                C_dim = C

            for i in range(B):
                img_name = Path(paths[i]).name
                lbl = int(labels[i])
                t_flat = feats[i].view(C, -1).T

                if "_pre" in img_name:
                    pre_tensors.append(t_flat)
                    if sum_x is None:
                        sum_x = torch.zeros(C, dtype=torch.float64)
                    sum_x += t_flat.sum(dim=0).double()
                    n_patches += t_flat.shape[0]
                elif "_post" in img_name:
                    post_tensors.append(t_flat)
                    post_labels.append(lbl)

    if n_patches == 0:
        return {"auroc": float("nan"), "best_f1": 0.0, "accuracy": 0.0,
                "precision": 0.0, "recall": 0.0, "confusion_matrix": [[0, 0], [0, 0]]}

    mu = (sum_x / n_patches).float().to(device)
    cov = torch.zeros((C_dim, C_dim), device=device, dtype=torch.float64)
    for t_flat in pre_tensors:
        x_centered = t_flat.to(device) - mu
        cov += (x_centered.T.double() @ x_centered.double())
    cov = (cov / (n_patches - 1)).float()

    L, V = torch.linalg.eigh(cov)
    L, idx = torch.sort(L, descending=True)
    V = V[:, idx]
    explained_variance = torch.cumsum(L, dim=0) / torch.sum(L)
    r = torch.searchsorted(explained_variance, tau).item() + 1
    C_pca = V[:, :r]
    print(f"[SubspaceAD] PCA Val: retained {r}/{C_dim} components.")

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
#  ORCHESTRATION — model construction CHANGED (UniverSat config), flow UNCHANGED
# =============================================================================
def _check_teacher_cache_patch(data, cache_path, patch_size_m, legacy_patch_size_m=None):
    """[MOD-GRID] Non riusare una teacher cache calcolata con un'altra patch size.

    Le embedding del teacher (media dei token di patch) dipendono dalla patch:
    ricaricare quella della griglia 8x8 in un run 4x4 non darebbe errori ma
    falserebbe in silenzio center e distillation. Le cache salvate prima di
    questa modifica non hanno 'patch_size_m': si assume legacy_patch_size_m.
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

    # S2 normalisation stats (custom or fallback)
    s2_mean, s2_std = get_s2_norm_stats(args.s2_mean, args.s2_std)

    # [MOD-GRID] risoluzione di patch_size_m (idempotente: in caso di OOM
    # main() richiama run_training con gli stessi args). G resta calcolata da
    # universat_forward_patch come H // (patch_size_m / 10): con --grid e'
    # proprio la griglia richiesta (latente = uscita, nessun ricampionamento).
    if args.grid is not None:
        _floga_cfg = build_config("floga")
        _floga_cfg.img_size = args.img_size
        ps_grid = patch_size_for_grid(_floga_cfg, args.grid)
        if args.patch_size_m is not None and int(args.patch_size_m) != ps_grid:
            raise SystemExit(
                f"[ERRORE] [MOD-GRID] --grid {args.grid} richiede patch_size_m={ps_grid} m "
                f"ma e' stato passato --patch-size-m {args.patch_size_m}: usane uno solo.")
        args.patch_size_m = ps_grid
        print(f"[INFO] [MOD-GRID] --grid {args.grid} -> patch_size_m = {ps_grid} m "
              f"(img_size {args.img_size} px)")
    if args.patch_size_m is None:
        args.patch_size_m = 160
    if args.teacher_cache_path is None:
        _tag = "" if int(args.patch_size_m) == 160 else f"_p{args.patch_size_m}"
        args.teacher_cache_path = str(Path(__file__).resolve().parent
                                      / f"ckpt/floga_teacher_cache_universat{_tag}.pt")

    img_size = args.img_size
    patch_size_m = args.patch_size_m

    # ---- Datasets ----
    full_train_dataset = FlogaUniverSatDataset(
        csv_path=train_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
    )
    val_dataset = FlogaUniverSatDataset(
        csv_path=val_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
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

    # ---- (3) Teacher & student via from_pretrained (HuggingFace Hub) ----
    config = build_config("floga")
    config.patch_size_m = patch_size_m
    config.img_size = img_size
    # We do explicit encode() forwards here, so the wrapper's extract_modes /
    # output_grid are irrelevant during fine-tuning.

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
    print(f"[INFO] SubspaceAD Val: tau={args.tau}, rho={args.rho}")

    log_first_batch_shapes(full_train_loader, student, device, use_amp, patch_size_m)

    # ---- Teacher cache + center ----
    cache_path = Path(args.teacher_cache_path)
    print(f"[INFO] teacher_cache_path = {cache_path}")
    if args.load_teacher_cache and cache_path.exists():
        print(f"[INFO] Loading teacher cache from {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        # [MOD-GRID] le cache salvate prima di questa modifica erano a 160 m
        _check_teacher_cache_patch(data, cache_path, patch_size_m, legacy_patch_size_m=160)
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
        train_dataset = FlogaUniverSatDataset(
            csv_path=train_csv, data_root=data_root, img_size=img_size,
            s2_mean=s2_mean, s2_std=s2_std, only_label=1,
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

    # ---- TEACHER BASELINE (SubspaceAD on VAL, frozen backbone) ----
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
    best_path = out_dir / "universat_floga_semisupervised_best.pt"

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

    print(f"[INFO] Best checkpoint saved to {best_path} (SubspaceAD AUROC = {best_auroc:.4f})")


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
INTROSPECTION SNIPPET — run once on the server to VERIFY the freeze target.
--------------------------------------------------------------------------
Confirms the auto-detected trunk name/length in freeze_backbone(). CPU is fine.

    import sys
    sys.path.insert(0, "/home/ndepalma/UniverSat")   # your local clone
    import torch.nn as nn
    from hubconf import UniverSat
    m = UniverSat.from_pretrained("g-astruc/UniverSat")
    core = m.model
    print("CORE:", type(core).__name__)
    for name, mod in core.named_children():
        n = sum(p.numel() for p in mod.parameters())
        print(f"  child {name}: {type(mod).__name__} ({n/1e6:.1f}M)")
    for name, mod in core.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            print(f"  ModuleList {name}: len={len(mod)}")


EXAMPLE RUN
-----------
python3 train_finetune_universat_floga_semisupervised.py \
    --data-root /data/datasets/FLOGA \
    --splits-root /data/datasets/ndepalma/new_split \
    --out-ckpt-dir /home/ndepalma/universat_ckpt \
    --teacher-cache-path /home/ndepalma/universat_ckpt/teacher_cache.pt \
    --img-size 128 --patch-size-m 160 \
    --batch-size 16 --min-batch-size 4 \
    --num-workers 8 \
    --lr 1e-4 --weight-decay 1e-4 \
    --epochs 10 \
    --lambda-center 1.0 --lambda-distill 0.1 \
    --lambda-anom 2.0 --anom-margin 4.0 \
    --unfreeze proportional \
    --save-teacher-cache

NOTE — using the fine-tuned weights for extraction later:
    The checkpoint saves student.state_dict() under "backbone_state_dict".
    UniverSat/model.py currently has NO local-checkpoint loading branch (unlike
    AnySat's local_ckpt). To re-extract features with the fine-tuned network,
    we'll add a small `local_ckpt` load path to model.py (load the
    backbone_state_dict into UniverSatWrapper). That's the next step after
    fine-tuning, mirroring what AnySat does.
"""

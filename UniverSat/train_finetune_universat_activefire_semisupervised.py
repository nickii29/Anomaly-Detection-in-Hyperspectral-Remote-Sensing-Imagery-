#!/usr/bin/env python3
"""Semi-supervised fine-tuning of UniverSat on ActiveFire with
center + distillation + anomaly margin losses, and SubspaceAD-based
validation evaluation.

This is the UniverSat counterpart of
`AnySat/train_finetune_anysat_floga_semisupervised.py`.
The scientific method is IDENTICAL — same three losses, same _pre/_post
split logic, same SubspaceAD validation. Only the backbone "plumbing" changes.

NOTE (post-fix): this file originally treated UniverSat as "AnySat v2" and
reused AnySat's fixed 10-slot "s2" band map + FLOGA-scale normalisation for
ActiveFire. That was WRONG for ActiveFire: it duplicated the Landsat red band
into S2's red-edge slots and applied Sentinel-2-reflectance-scale stats to raw
Landsat DNs (~10000-20000), and assumed GSD=10m on a tile that is really
~60m/pixel. UniverSat's config.py already defines a correct SNAPSHOT /
spectral-override mode for ActiveFire ("ms" modality, real wavelengths_um,
real input_res_m, pixel_scale) used by the frozen extraction (main.py) --
this file now uses that SAME mode via ActiveFireUniverSatDataset + `config`
(see build_config("activefire_pairs")), instead of reimplementing the old
AnySat-style mapping independently.

Mapping of the changes vs the AnySat file (the 5 modification points):
    (1) Dataset: CHANGED — produces {<cfg.modality_key>: [C,H,W]} using the
        real wavelength-conditioned SNAPSHOT mode (see NOTE above), not
        AnySat's fixed 10-slot "s2" dict.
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
import logging
import tifffile
from config import build_config
# [MOD-GRID] patch size e output_grid coerenti (griglia nativa)
from config import apply_patch_grid, set_patch_size, describe_patch_geometry
from model import build_image_encoder
from norm_stats import get_s2_norm_stats

# silenzia i warning innocui di tifffile sul tag GDAL_NODATA ('0.0')
logging.getLogger("tifffile").setLevel(logging.ERROR)


# =============================================================================
#  (1) DATASET — IDENTICAL to AnySat (UniverSat uses the same s2 dict)
# =============================================================================
class ActiveFireUniverSatDataset(Dataset):
    """Load ActiveFire .tif tiles listed in a CSV with labels, formatted for
    UniverSat's spectral-override ("ms") SNAPSHOT mode -- SAME convention as
    the frozen extraction dataloader (UniverSat/dataloader.py), NOT the old
    AnySat-style fixed 10-slot "s2" band map (real bands, real wavelengths,
    real GSD, no red-edge duplication, no FLOGA-scale normalisation).

    Output dict per sample:
        {
            <cfg.modality_key>: [C, H, W]  (n_input_bands real Landsat bands,
                                             scaled by cfg.pixel_scale)
            "label":     scalar long
            "path":      str
        }
    """

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        cfg: "BackboneConfig",
        only_label: int | None = None,
    ) -> None:
        self.data_root = data_root
        self.cfg = cfg
        self.img_size = cfg.img_size
        self.n_input_bands = cfg.n_input_bands
        self.modality_key = cfg.modality_key
        self.pixel_scale = cfg.pixel_scale
        self.samples: List[Tuple[str, str, int]] = []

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

        if tensor.ndim != 3 or tensor.shape[0] < self.n_input_bands:
            print(f"[WARN] Invalid shape for {path}: {tuple(tensor.shape)}")
            return self.__getitem__((index + 1) % len(self.samples))

        # Resize to img_size (bilinear), same as the frozen extraction dataloader
        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # Keep the first n_input_bands REAL bands as-is (drop trailing thermal),
        # same selection as UniverSat/dataloader.py's use_spectral_override
        # branch. NO band duplication into fake S2 slots, NO FLOGA-scale
        # normalisation -- just the DN->reflectance pixel_scale from config.
        tensor = tensor[: self.n_input_bands]
        tensor = tensor * self.pixel_scale

        return {
            self.modality_key: tensor,   # [C, H, W] snapshot, "ms"
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }


# =============================================================================
#  ARGS — CHANGED slightly vs AnySat: no output_modality knob
# =============================================================================
def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    default_data_root = Path("/data/datasets/ndepalma/new_split_activefire")
    default_splits_root = Path("/data/datasets/ndepalma/new_split_activefire")

    parser = argparse.ArgumentParser(
        description=(
            "Semi-supervised fine-tuning of UniverSat backbone on ActiveFire "
            "with center + distillation + anomaly margin losses (SubspaceAD eval)."
        )
    )
    parser.add_argument("--data-root", type=str, default=str(default_data_root))
    parser.add_argument("--splits-root", type=str, default=str(default_splits_root))
    parser.add_argument("--dataset-preset", type=str, default="activefire_pairs",
                        choices=["activefire_pairs", "activefire_baby_pairs"],
                        help="Preset di config.py (bande, lunghezze d'onda, "
                             "pixel_scale, geometria). Default = comportamento "
                             "originale (ActiveFire 8 bande). Per ActiveFire_baby "
                             "usare 'activefire_baby_pairs' insieme a --data-root/"
                             "--splits-root .../new_split_activefire_baby.")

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
    parser.add_argument("--patch-size-m", type=int, default=None,
                        help="UniverSat patch size in METRES. Default: taken from "
                             "config.py's activefire_pairs preset (960 m -- "
                             "geometrically consistent with the real ~60 m/pixel "
                             "GSD of resized ActiveFire tiles, giving an 8x8 patch "
                             "grid that matches the frozen extraction). Override "
                             "only if you know what you're doing.")
    parser.add_argument("--img-size", type=int, default=None,
                        help="Spatial size (px) tiles are resized to. Default: "
                             "taken from config.py's activefire_pairs preset (128).")
    # [MOD-GRID] griglia NATIVA GxG ottenuta cambiando la patch size
    parser.add_argument("--grid", type=int, default=None,
                        help="[MOD-GRID] Griglia NATIVA delle feature patch (es. 4 -> 4x4): "
                             "patch_size_m = img_size * input_res_m / G (128*60/4 = 1920 m) "
                             "e output_grid = G. Usare lo STESSO --grid in main.py per "
                             "estrarre con il checkpoint. Alternativa a --patch-size-m.")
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
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Accumulate gradients over this many micro-batches "
                             "before each optimizer step, so the EFFECTIVE batch "
                             "size (--batch-size * --grad-accum-steps) can exceed "
                             "what fits in GPU memory at once. E.g. --batch-size 2 "
                             "--grad-accum-steps 2 approximates an effective batch "
                             "of 4 while only ever holding 2 samples in memory.")

    # Custom S2 normalisation stats (optional). If omitted, fallback used.
    parser.add_argument("--s2-mean", type=float, nargs=10, default=None,
                        help="10 S2 channel means (UniverSat 's2' order).")
    parser.add_argument("--s2-std", type=float, nargs=10, default=None,
                        help="10 S2 channel stds (UniverSat 's2' order).")

    parser.add_argument("--no-teacher-baseline", action="store_true",
                        help="Skip the frozen-teacher SubspaceAD baseline "
                             "computed once before training.")

    # ===== CACHE OPTIONS =====
    # default=None: se non passato, run_training() lo deriva da --dataset-preset
    # (es. ckpt/activefire_baby_pairs_teacher_cache_universat.pt), cosi' la cache
    # di un preset non viene mai riusata per sbaglio con l'altro. Per il preset
    # originale il nome resta quello di prima (activefire_teacher_cache_universat.pt).
    parser.add_argument("--teacher-cache-path", type=str, default=None,
                        help="Path to save/load teacher embeddings + center. "
                             "Default: derivato da --dataset-preset.")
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
    cfg: "BackboneConfig",
) -> torch.Tensor:
    """Run UniverSat and return a channel-FIRST patch map [B, C, H, W].

    Calls encoder.model.encode() DIRECTLY (not the wrapper forward, which is
    @torch.no_grad()) so gradients flow into the student's unfrozen params.

    Mirrors UniverSatWrapper.forward() in model.py: when cfg.use_spectral_override
    is True (ActiveFire "ms" modality, an UNREGISTERED key) we pass wavelengths/
    input_res/subpatches explicitly, exactly like the frozen extraction path --
    NOT the old fixed-"s2"-slot / GSD=10 assumption this function used before.
    """
    mod_key = cfg.modality_key
    G = cfg.output_grid["patch"]

    if cfg.use_spectral_override:
        data = {mod_key: batch_dev[mod_key]}
        encode_extra = dict(
            wavelengths={mod_key: list(cfg.wavelengths_um)},
            input_res={mod_key: cfg.input_res_m},
            subpatches={mod_key: 1},
        )
    else:
        date_key = f"{mod_key}_dates"
        data = {mod_key: batch_dev[mod_key], date_key: batch_dev[date_key]}
        encode_extra = {}

    feats, _ = encoder.model.encode(
        data, patch_size=cfg.patch_size_m, output_grid=G, **encode_extra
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


def _build_batch_dev(batch: dict, device: torch.device, cfg: "BackboneConfig") -> Dict[str, torch.Tensor]:
    """Move the UniverSat input tensors to device, dropping non-tensor keys."""
    mod_key = cfg.modality_key
    out = {mod_key: batch[mod_key].to(device, non_blocking=True)}
    if not cfg.use_spectral_override:
        date_key = f"{mod_key}_dates"
        out[date_key] = batch[date_key].to(device, non_blocking=True)
    return out


# =============================================================================
#  (3) TEACHER CACHE + CENTER — forward call CHANGED, logic UNCHANGED
# =============================================================================
@torch.no_grad()
def precompute_teacher_cache(
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    cfg: "BackboneConfig",
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Run teacher once on the whole TRAIN loader and cache embeddings by path.
    Center is computed ONLY over NORMAL training samples (label=0)."""
    teacher.eval()
    cache: Dict[str, torch.Tensor] = {}
    sum_embed = None
    total_normals = 0

    with tqdm(loader, desc="Precomputing teacher embeddings (train)", unit="batch") as pbar:
        for batch in pbar:
            batch_dev = _build_batch_dev(batch, device, cfg)
            labels = batch["label"].cpu().numpy()
            paths = batch["path"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                fmap = universat_forward_patch(teacher, batch_dev, cfg)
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
    device: torch.device, use_amp: bool, cfg: "BackboneConfig",
) -> None:
    encoder.eval()
    for batch in loader:
        batch_dev = _build_batch_dev(batch, device, cfg)
        with torch.cuda.amp.autocast(enabled=use_amp):
            fmap = universat_forward_patch(encoder, batch_dev, cfg)
        print(f"[INFO] First batch {cfg.modality_key} shape: {tuple(batch[cfg.modality_key].shape)}")
        print(f"[INFO] First batch patch feature map shape: {tuple(fmap.shape)}")
        break


def gradient_sanity_check(
    student: torch.nn.Module, loader: DataLoader, device: torch.device,
    center: torch.Tensor, teacher_cache: Dict[str, torch.Tensor], use_amp: bool,
    lambda_center: float, lambda_distill: float, lambda_anom: float,
    anom_margin: float, cfg: "BackboneConfig",
) -> None:
    print("[INFO] Running gradient sanity check (single batch, full-loss formula).")
    student.train()

    batch = None
    for batch in loader:
        if batch is not None:
            break
    if batch is None:
        raise RuntimeError("Gradient sanity check failed: empty training loader.")

    batch_dev = _build_batch_dev(batch, device, cfg)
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

            fmap = universat_forward_patch(student, batch_dev, cfg)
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
    cfg: "BackboneConfig",
    margin_only: bool = False,
    grad_accum_steps: int = 1,
) -> float:
    """Gradient accumulation: accumulate `grad_accum_steps` micro-batches of
    size `loader.batch_size` before calling optimizer.step(), so the
    EFFECTIVE batch size (batch_size * grad_accum_steps) can exceed what fits
    in GPU memory at once -- only one micro-batch's activations are ever held
    in memory, same as a plain single-batch step."""
    student.train()
    running_loss = 0.0
    num_batches = 0
    center_device = center.to(device)
    accum_counter = 0
    optimizer.zero_grad(set_to_none=True)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch", leave=False,
    ):
        labels_cpu = batch["label"]
        paths = batch["path"]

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

            mod_key = cfg.modality_key
            sub_raw = {mod_key: batch[mod_key][anom_post_mask_cpu]}
            if not cfg.use_spectral_override:
                date_key = f"{mod_key}_dates"
                sub_raw[date_key] = batch[date_key][anom_post_mask_cpu]
            sub = _build_batch_dev(sub_raw, device, cfg)
            with torch.cuda.amp.autocast(enabled=use_amp):
                fmap = universat_forward_patch(student, sub, cfg)
                z_anom = embedding_from_patch_map(fmap)
                d_anom = torch.norm(z_anom - center_device.to(z_anom.dtype), dim=1)
                margin_term = torch.clamp(anom_margin - d_anom, min=0.0)
                loss = lambda_anom * (margin_term ** 2).mean()

        else:
            # ======== FULL LOSS MODE ========
            labels = labels_cpu.to(device)
            is_post = is_post_cpu.to(device)
            batch_dev = _build_batch_dev(batch, device, cfg)

            with torch.cuda.amp.autocast(enabled=use_amp):
                z_teacher = torch.stack([teacher_cache[p] for p in paths]).to(device)

                fmap = universat_forward_patch(student, batch_dev, cfg)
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

        # Scale down so grads accumulated over `grad_accum_steps` micro-batches
        # approximate the gradient of one effective_batch = batch_size *
        # grad_accum_steps -sized batch, without extra memory.
        scaler.scale(loss / grad_accum_steps).backward()
        running_loss += loss.item()
        num_batches += 1
        accum_counter += 1

        if accum_counter == grad_accum_steps:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0

    # Flush a leftover partial accumulation group at the end of the loader.
    if accum_counter > 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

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
    use_amp: bool, cfg: "BackboneConfig", tau: float = 0.99, rho: float = 0.05,
) -> Dict[str, float | List[List[int]]]:
    encoder.eval()
    pre_tensors, post_tensors, post_labels = [], [], []
    sum_x, n_patches, C_dim = None, 0, None

    with tqdm(loader, desc="SubspaceAD (Val)", unit="batch", leave=False) as pbar:
        for batch in pbar:
            batch_dev = _build_batch_dev(batch, device, cfg)
            labels = batch["label"].cpu().numpy()
            paths = batch["path"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                feats = universat_forward_patch(encoder, batch_dev, cfg)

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

    # Run on CPU: cov is tiny (embed_dim x embed_dim); this avoids a
    # cusolverDnCreate() GPU handle allocation that can fail with
    # CUSOLVER_STATUS_INTERNAL_ERROR when GPU memory is under heavy
    # pressure from the training run.
    L, V = torch.linalg.eigh(cov.cpu())
    L, V = L.to(device), V.to(device)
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
    if cached is not None and float(cached) != float(patch_size_m):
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

    # UniverSat config (ActiveFire "ms" spectral-override preset) -- the SAME
    # config used by the frozen extraction (main.py): real wavelengths_um,
    # real input_res_m (GSD-corrected), pixel_scale, patch_size_m, output_grid.
    # This keeps fine-tuning input identical in convention to the fixed baseline.
    config = build_config(args.dataset_preset)
    print(f"[INFO] dataset_preset='{args.dataset_preset}' -> "
          f"n_input_bands={config.n_input_bands}, "
          f"wavelengths_um={config.wavelengths_um}, "
          f"pixel_scale={config.pixel_scale}, input_res_m={config.input_res_m}")
    if config.checkpoint_path is not None:
        print(f"[WARN] config.checkpoint_path = {config.checkpoint_path} -- teacher e "
              f"student NON partirebbero dai pesi pretrained. Deve essere None.")
    if args.img_size is not None:
        config.img_size = args.img_size
    # [MOD-GRID] patch size e output_grid SEMPRE coerenti. Prima output_grid
    # restava 8 (scritto nel preset) anche cambiando --patch-size-m, e
    # UniverSat ricampionava in silenzio la griglia latente a 8x8.
    # Idempotente: in caso di OOM main() richiama run_training con gli stessi args.
    if args.grid is not None:
        apply_patch_grid(config, args.grid)
        if args.patch_size_m is not None and float(args.patch_size_m) != float(config.patch_size_m):
            raise SystemExit(
                f"[ERRORE] [MOD-GRID] --grid {args.grid} richiede patch_size_m="
                f"{config.patch_size_m} m ma e' stato passato --patch-size-m "
                f"{args.patch_size_m}: usane uno solo.")
        # registrata in vars(args) -> salvata nel checkpoint
        args.patch_size_m = config.patch_size_m
    elif args.patch_size_m is not None:
        set_patch_size(config, args.patch_size_m)
    print(f"[INFO] [MOD-GRID] {describe_patch_geometry(config)}")
    img_size = config.img_size
    patch_size_m = config.patch_size_m

    # ---- Datasets ----
    full_train_dataset = ActiveFireUniverSatDataset(
        csv_path=train_csv, data_root=data_root, cfg=config, only_label=None,
    )
    val_dataset = ActiveFireUniverSatDataset(
        csv_path=val_csv, data_root=data_root, cfg=config, only_label=None,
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
    # `config` already built above (img_size/patch_size_m already applied).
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
    print(f"[INFO] Batch size: {batch_size} | grad_accum_steps: {args.grad_accum_steps} "
          f"| EFFECTIVE batch size: {batch_size * args.grad_accum_steps}")
    print(f"[INFO] Unfreeze mode: {args.unfreeze}")
    print(f"[INFO] SubspaceAD Val: tau={args.tau}, rho={args.rho}")

    log_first_batch_shapes(full_train_loader, student, device, use_amp, config)

    # ---- Teacher cache + center ----
    if args.teacher_cache_path is not None:
        cache_path = Path(args.teacher_cache_path)
    else:
        base_dir = Path(__file__).resolve().parent
        # [MOD-GRID] patch diversa da quella del preset (960 m) -> suffisso
        # _p<patch>, cosi' la cache della griglia 8x8 non viene ricaricata per
        # sbaglio. Con la patch del preset il nome resta quello di prima.
        _legacy_ps = build_config(args.dataset_preset).patch_size_m
        _tag = "" if float(patch_size_m) == float(_legacy_ps) else f"_p{patch_size_m:g}"
        if args.dataset_preset == "activefire_pairs":
            # nome invariato rispetto a prima, per poter riusare cache gia' salvate
            cache_path = base_dir / f"ckpt/activefire_teacher_cache_universat{_tag}.pt"
        else:
            cache_path = base_dir / f"ckpt/{args.dataset_preset}_teacher_cache_universat{_tag}.pt"
    print(f"[INFO] teacher_cache_path = {cache_path}")
    if args.load_teacher_cache and cache_path.exists():
        print(f"[INFO] Loading teacher cache from {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        # [MOD-GRID] le cache salvate prima di questa modifica sono tutte
        # alla patch del preset (960 m)
        _check_teacher_cache_patch(data, cache_path, patch_size_m,
                                   legacy_patch_size_m=build_config(args.dataset_preset).patch_size_m)
        teacher_cache = data["cache"]
        center_cpu = data["center"]
    else:
        print("[INFO] Computing teacher cache on FULL train set...")
        teacher_cache, center_cpu = precompute_teacher_cache(
            teacher=teacher, loader=full_train_loader,
            device=device, use_amp=use_amp, cfg=config,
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
        train_dataset = ActiveFireUniverSatDataset(
            csv_path=train_csv, data_root=data_root, cfg=config, only_label=1,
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
            use_amp=use_amp, cfg=config,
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
        cfg=config,
    )

    best_auroc = -float("inf")
    out_dir = Path(args.out_ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "universat_activefire_semisupervised_best.pt"
    last_path = out_dir / "universat_activefire_semisupervised_last.pt"

    for epoch in tqdm(range(args.epochs), desc="Epochs"):
        loss = train_one_epoch(
            teacher=teacher, student=student, loader=train_loader,
            optimizer=optimizer, device=device, center=center,
            use_amp=use_amp, scaler=scaler,
            lambda_center=args.lambda_center, lambda_distill=args.lambda_distill,
            lambda_anom=args.lambda_anom, anom_margin=args.anom_margin,
            teacher_cache=teacher_cache, cfg=config,
            margin_only=margin_only, grad_accum_steps=args.grad_accum_steps,
        )

        # Save immediately after training, BEFORE eval -- so a crash in
        # evaluate_subspacead (e.g. a transient CUSOLVER error) never loses
        # a full epoch's training. Overwritten every epoch.
        torch.save(
            {
                "backbone_state_dict": student.state_dict(),
                "center": center.detach().cpu(),
                "args": vars(args),
                "epoch": epoch,
            },
            last_path,
        )
        print(f"[INFO] Epoch {epoch + 1} training weights saved to {last_path}")

        try:
            metrics = evaluate_subspacead(
                encoder=student, loader=val_loader, device=device,
                use_amp=use_amp, cfg=config,
                tau=args.tau, rho=args.rho,
            )
        except Exception as e:
            print(f"[WARN] evaluate_subspacead failed at epoch {epoch + 1}: {e!r}")
            print(f"[WARN] Training weights are safe in {last_path}; continuing to next epoch.")
            continue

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

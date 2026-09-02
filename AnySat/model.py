"""Wrapper around the AnySat model for feature extraction.

This module exposes a single `AnySatBackbone` nn.Module with a forward signature
similar to (but simpler than) the Copernicus/HyperFree wrappers: it takes the
AnySat-shaped batch dict produced by `dataloader.py` and returns one or more
feature tensors.

Two extraction modes are supported (both per the AnySat README):

    'patch'  -> [B, D,  H_p, W_p]  one D-vector per patch    (cheap)
    'dense'  -> [B, 2D, H_s, W_s]  one 2D-vector per sub-patch (richer)

We can return either or both. When `config.extract_modes` contains both, the
forward returns a dict {'patch': tensor, 'dense': tensor}.

Loading the pretrained weights goes through torch.hub by default, which clones
the AnySat repo behind the scenes and downloads the HuggingFace checkpoint:
    https://huggingface.co/g-astruc/AnySat
If a `local_ckpt` path is provided, we still build the architecture via
torch.hub but reuse local weights to avoid network access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn as nn

from config import BackboneConfig


def set_deterministic() -> None:
    """Light-touch determinism settings (do not over-constrain for perf)."""
    torch.manual_seed(0)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _to_channel_first(t: torch.Tensor) -> torch.Tensor:
    """Convert AnySat's channel-LAST [B, H, W, C] output to channel-FIRST
    [B, C, H, W], as expected by PatchCore and the rest of this repo.

    AnySat's forward_release returns:
        output='patch'  -> [B, num_patches, num_patches, C]
        output='dense'  -> [B, size, size, 2C]
    Both are channel-last and must be permuted.
    """
    if t.dim() != 4:
        raise ValueError(
            f"Expected 4D channel-last tensor [B,H,W,C]; got {tuple(t.shape)}"
        )
    return t.permute(0, 3, 1, 2).contiguous()


# -----------------------------------------------------------------------------
# Main wrapper
# -----------------------------------------------------------------------------
class AnySatBackbone(nn.Module):
    """nn.Module wrapping the pretrained AnySat model.

    Args:
        config: BackboneConfig holding patch_size, modes, device, etc.

    Notes:
        * The actual AnySat model is loaded via torch.hub from the public
          repository `gastruc/anysat`. This downloads code into the torch hub
          cache the first time it is called.
        * We don't keep the AnySat model frozen in __init__ by default, but
          feature-extraction scripts will call `eval()` and `no_grad()`.
    """

    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.config = config

        # ------------------------------------------------------------------
        # 1) Build / load AnySat
        # ------------------------------------------------------------------
        # torch.hub.load returns an AnySat nn.Module that wraps the underlying
        # AnyModule. The `pretrained=True` flag pulls the checkpoint from
        # HuggingFace. We toggle flash_attn only if explicitly requested.
        print(
            f"[INFO] Loading AnySat via torch.hub (model_size={config.model_size}, "
            f"flash_attn={config.flash_attn})"
        )
        anysat = torch.hub.load(
            "gastruc/anysat",
            "anysat",
            pretrained=(config.local_ckpt is None),
            flash_attn=config.flash_attn,
            force_reload=False,
        )

        self.anysat = anysat

        # If a local checkpoint was provided, load it manually on top
        if config.local_ckpt is not None:
            ckpt_path = Path(config.local_ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Local AnySat checkpoint not found: {ckpt_path}"
                )
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "backbone_state_dict" in state:
                # Checkpoint FINETUNATO: e' lo state_dict dell'intero wrapper
                # (chiavi tipo 'anysat.model....'), quindi si carica su self.
                sd = state["backbone_state_dict"]
                missing, unexpected = self.load_state_dict(sd, strict=False)
                print(
                    f"[INFO] Loaded FINETUNED checkpoint {ckpt_path} into wrapper "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )
            else:
                # Checkpoint base/pretrained: state_dict del modello interno
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                missing, unexpected = self.anysat.model.load_state_dict(state, strict=False)
                print(
                    f"[INFO] Loaded local checkpoint {ckpt_path} into anysat.model "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )

        self.eval()
        for p in self.parameters():
            p.requires_grad = False  # frozen by default; turn on for fine-tune

    # ----------------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------------
    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run AnySat in one of the configured extraction modes.

        Args:
            batch: dict with the AnySat input format; at minimum it must
                contain 's2' [B, T, 10, H, W] and 's2_dates' [B, T].

        Returns:
            * If exactly one mode in config.extract_modes: the corresponding
              tensor as documented by AnySat (`'patch'` → [B, D, h, w];
              `'dense'` → [B, 2D, H, W]).
            * If multiple modes: a dict {mode: tensor}.
        """
        modes = self.config.extract_modes
        if not modes:
            raise ValueError("config.extract_modes is empty")

        # Build the kwargs once; the AnySat hub wrapper validates them.
        common_kwargs = {
            "patch_size": self.config.patch_size_m,
        }

        outputs: Dict[str, torch.Tensor] = {}
        for mode in modes:
            if mode == "patch":
                # AnySat returns [B, H, W, C] (channel-LAST)
                raw = self.anysat(batch, output="patch", **common_kwargs)
                outputs["patch"] = _to_channel_first(raw)
            elif mode == "dense":
                # AnySat returns [B, H, W, 2C] (channel-LAST)
                raw = self.anysat(
                    batch,
                    output="dense",
                    output_modality=self.config.output_modality,
                    **common_kwargs,
                )
                outputs["dense"] = _to_channel_first(raw)
            elif mode == "tile":
                # AnySat returns [B, C] already; leave as-is
                outputs["tile"] = self.anysat(
                    batch, output="tile", **common_kwargs
                )
            elif mode == "all":
                outputs["all"] = self.anysat(
                    batch, output="all", **common_kwargs
                )
            else:
                raise ValueError(f"Unknown extract mode: '{mode}'")

        # If only one mode was requested, unwrap for convenience
        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return outputs


def build_image_encoder(config: BackboneConfig) -> AnySatBackbone:
    set_deterministic()
    return AnySatBackbone(config)


__all__ = ["AnySatBackbone", "build_image_encoder"]

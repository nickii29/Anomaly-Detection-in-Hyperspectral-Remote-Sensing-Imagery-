"""Builds the UniverSat backbone as an nn.Module matching the interface used
for AnySat/HyperFree/Copernicus-FM: forward(batch_dict) -> Tensor[B,C,H,W]
or Dict[mode -> Tensor[B,C,H,W]].
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

from config import BackboneConfig


class UniverSatWrapper(nn.Module):
    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.model = self._load_pretrained()

        # Carica un eventuale checkpoint FINETUNATO (se checkpoint_path is None
        # resta frozen con i pesi pretrained di from_pretrained).
        ckpt = getattr(config, "checkpoint_path", None)
        if ckpt is not None:
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"UniverSat checkpoint not found: {ckpt_path}")
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "backbone_state_dict" in state:
                # state_dict dell'intero wrapper (chiavi 'model....') -> carica su self
                sd = state["backbone_state_dict"]
                missing, unexpected = self.load_state_dict(sd, strict=False)
                print(f"[INFO] Loaded FINETUNED checkpoint {ckpt_path} into wrapper "
                      f"(missing={len(missing)}, unexpected={len(unexpected)})")
            else:
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                missing, unexpected = self.model.load_state_dict(state, strict=False)
                print(f"[INFO] Loaded checkpoint {ckpt_path} into model "
                      f"(missing={len(missing)}, unexpected={len(unexpected)})")

        # Frozen backbone: no gradients needed for PatchCore feature extraction.
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def _load_pretrained(self) -> nn.Module:
        cfg = self.config
        # Preferred path: local checkout of gastruc/UniverSat on PYTHONPATH,
        # gives `from hubconf import UniverSat`.
        if cfg.universat_repo_path is not None:
            repo_path = str(Path(cfg.universat_repo_path).resolve())
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
        try:
            from hubconf import UniverSat  # type: ignore
            print(f"[INFO] Loading UniverSat via local hubconf ({cfg.hf_repo_id})")
            return UniverSat.from_pretrained(cfg.hf_repo_id)
        except ImportError:
            print("[INFO] Local hubconf not found on path; falling back to torch.hub")
            return torch.hub.load("gastruc/UniverSat", "from_pretrained")

    @torch.no_grad()
    def forward(self, batch: dict) -> torch.Tensor | dict:
        cfg = self.config
        mod_key = cfg.modality_key       # "s2" (registered) or "ms" (snapshot)

        if cfg.use_spectral_override:
            # Unregistered modality (e.g. ActiveFire "ms"): UniverSat needs the
            # wavelengths/resolution/subpatches passed explicitly per call --
            # exactly the pattern used in extract_universat_hyperseg.py. Without
            # these the registry lookup for an unknown key is not defined.
            data = {mod_key: batch[mod_key]}
            encode_extra = dict(
                wavelengths={mod_key: list(cfg.wavelengths_um)},
                input_res={mod_key: cfg.input_res_m},
                subpatches={mod_key: 1},
            )
        else:
            date_key = f"{mod_key}_dates"    # "s2_dates"
            data = {mod_key: batch[mod_key], date_key: batch[date_key]}
            encode_extra = {}

        outputs: dict[str, torch.Tensor] = {}
        for mode in cfg.extract_modes:
            grid = cfg.output_grid[mode]
            feats, _ = self.model.encode(
                data,
                patch_size=cfg.patch_size_m,
                output_grid=grid,
                **encode_extra,
            )
            # feats: (B, G*G, D) -> (B, D, G, G) to match the [C,H,W] convention
            # used by the rest of the PatchCore pipeline (see extract_features.py).
            B, N, D = feats.shape
            assert N == grid * grid, (
                f"Unexpected token count {N} for output_grid={grid} "
                f"(expected {grid*grid}); check model.encode() output shape."
            )
            feats = feats.reshape(B, grid, grid, D).permute(0, 3, 1, 2).contiguous()
            outputs[mode] = feats

        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return outputs


def build_image_encoder(config: BackboneConfig) -> nn.Module:
    return UniverSatWrapper(config)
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
# [MOD-GRID] risoluzione usata da UniverSat per il tile (override o registry)
from config import input_res_m_of


class UniverSatWrapper(nn.Module):
    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.config = config
        self._warned_grid = False   # [MOD-GRID] avviso output_grid != latente, una volta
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
                self._warn_ckpt_patch(state.get("args"))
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

    def _warn_ckpt_patch(self, ck_args) -> None:
        """[MOD-GRID] Avvisa se il checkpoint e' stato finetunato con un'altra patch.

        Gli script di training salvano vars(args). Nel training ActiveFire
        patch_size_m=None significa "patch del preset" (960 m).
        """
        if not isinstance(ck_args, dict) or "patch_size_m" not in ck_args:
            return
        ck_ps = ck_args.get("patch_size_m")
        if ck_ps is None:
            try:
                from config import build_config
                ck_ps = build_config(self.config.dataset_type).patch_size_m
            except Exception:
                return
        if float(ck_ps) != float(self.config.patch_size_m):
            print(f"[WARN] [MOD-GRID] checkpoint finetunato con patch_size_m={ck_ps} m, "
                  f"ma l'estrazione usa patch_size_m={self.config.patch_size_m} m: "
                  f"griglia di training e di estrazione diverse. Per un confronto pulito "
                  f"rifai il fine-tuning con la stessa patch (--grid / --patch-size-m), "
                  f"oppure dichiaralo in tesi.")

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

        # [MOD-GRID] griglia LATENTE reale, calcolata come hubconf.encode():
        # pixel per patch = patch_size_m / res, lato = H // pixel per patch.
        # Se output_grid['patch'] e' diverso, UniverSat ricampiona internamente
        # (Bilinear_out + CA_Sub) e la griglia non e' piu' quella nativa.
        res = input_res_m_of(cfg)
        patch_px = max(int((cfg.patch_size_m / 10) * 10 / res), 1)
        latent_side = max(data[mod_key].shape[-1] // patch_px, 1)
        g_native = getattr(cfg, "patch_grid", None)
        if g_native and latent_side != g_native:
            raise ValueError(
                f"[MOD-GRID] griglia latente {latent_side}x{latent_side} (tile "
                f"{data[mod_key].shape[-1]} px, patch {cfg.patch_size_m} m = {patch_px} px) "
                f"ma era richiesta la griglia nativa {g_native}x{g_native}.")

        outputs: dict[str, torch.Tensor] = {}
        for mode in cfg.extract_modes:
            grid = cfg.output_grid[mode]
            if mode == "patch" and grid != latent_side:
                msg = (f"output_grid={grid} ma la griglia latente e' "
                       f"{latent_side}x{latent_side}: UniverSat ricampiona "
                       f"{latent_side}->{grid} invece di dare la griglia nativa.")
                if g_native:
                    raise ValueError(f"[MOD-GRID] {msg}")
                if not self._warned_grid:
                    print(f"[WARN] [MOD-GRID] {msg}")
                    self._warned_grid = True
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
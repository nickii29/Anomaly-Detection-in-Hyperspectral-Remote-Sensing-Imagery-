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

import contextlib
import sys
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
                # [MOD-GRID] il checkpoint salva gli args del training: avvisa
                # se e' stato finetunato con una patch size diversa da quella
                # usata ora in estrazione (es. finetunato a 160 m = 8x8,
                # estratto a 320 m = 4x4).
                ck_args = state.get("args") or {}
                ck_ps = ck_args.get("patch_size_m") if isinstance(ck_args, dict) else None
                if ck_ps is not None and int(ck_ps) != int(config.patch_size_m):
                    print(
                        f"[WARN] [MOD-GRID] checkpoint finetunato con patch_size_m={ck_ps} m, "
                        f"ma l'estrazione usa patch_size_m={config.patch_size_m} m: "
                        f"griglia di training e di estrazione diverse. Per un confronto "
                        f"pulito rifai il fine-tuning con la stessa patch (--grid / "
                        f"--patch-size-m), oppure dichiaralo in tesi.")
                # [MOD-3B] avvisa se il checkpoint viene da un altro
                # --dataset-preset (es. finetunato a 10 bande, estratto a 3)
                ck_preset = ck_args.get("dataset_preset") if isinstance(ck_args, dict) else None
                if ck_preset is not None and ck_preset != config.dataset_type:
                    print(
                        f"[WARN] [MOD-3B] checkpoint finetunato con --dataset-preset "
                        f"'{ck_preset}', ma l'estrazione usa '{config.dataset_type}': "
                        f"controlla che sia il checkpoint giusto.")
            else:
                # Checkpoint base/pretrained: state_dict del modello interno
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                missing, unexpected = self.anysat.model.load_state_dict(state, strict=False)
                print(
                    f"[INFO] Loaded local checkpoint {ckpt_path} into anysat.model "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )

        # [MOD-L8] controllo projector_<modalita'> + stampa pad_parameter
        # Info sulla modalita' nativa: il proiettore esiste e, se si usa la
        # mask per le bande mancanti, con che valore vengono sostituite.
        modality = getattr(config, "modality", "s2")
        proj = getattr(self.anysat.model, f"projector_{modality}", None)
        if proj is None:
            raise AttributeError(f"AnySat non ha projector_{modality}")
        if hasattr(proj, "pad_parameter"):
            print(f"[INFO] projector_{modality}.pad_parameter = "
                  f"{float(proj.pad_parameter):.6f} (valore usato per le bande "
                  f"mancanti con missing_band_fill='mask')")

        self.eval()
        for p in self.parameters():
            p.requires_grad = False  # frozen by default; turn on for fine-tune

    # ----------------------------------------------------------------------
    # [MOD-L8] NUOVO metodo forward_anysat (supporta l8_mask)
    # Chiamata ad AnySat (unico punto d'ingresso, usato anche dal training)
    # ----------------------------------------------------------------------
    def forward_anysat(
        self,
        batch: Dict[str, torch.Tensor],
        output: str,
        patch_size_m: int,
        output_modality: str | None = None,
    ):
        """Chiama AnySat con il dict di input.

        Senza chiavi '*_mask' passa dal wrapper torch.hub come prima
        (comportamento invariato per s2). Con una '*_mask' il wrapper hub non
        e' utilizzabile (tratta 'l8_mask' come un'immagine e va in errore sui
        suoi assert), quindi si replicano i suoi controlli e si chiama
        direttamente model.forward_release, che la mask la supporta (e' la
        stessa funzione chiamata dal wrapper: scale = patch_size // 10).
        """
        if patch_size_m % 10 != 0:
            raise ValueError(f"patch_size_m deve essere multiplo di 10, e' {patch_size_m}")
        x = {k: v for k, v in batch.items()
             if torch.is_tensor(v) and k not in ("label",)}
        kwargs = {}
        if output == "dense":
            kwargs["output_modality"] = output_modality or ""

        if not any(k.endswith("_mask") for k in x):
            return self._pool_patch(
                self.anysat(x, patch_size_m, output=output, **kwargs), output)

        extents = {}
        for k, v in x.items():
            if k.endswith("_dates") or k.endswith("_mask"):
                continue
            if v.dim() != 5 or v.shape[-1] != v.shape[-2]:
                raise ValueError(f"{k}: atteso [B,T,C,H,W] quadrato, ricevuto {tuple(v.shape)}")
            extents[k] = v.shape[-1] * self.anysat.res[k]
        if len(set(round(e, 6) for e in extents.values())) > 1:
            raise ValueError(f"Estensioni incompatibili tra modalita': {extents}")
        # [MOD-L8] a GSD nativa (768 px) il forward originale non entra in
        # 12 GB: usa la versione a blocchi (stesso risultato, vedi sotto).
        chunk_rows = getattr(self.config, "spatial_chunk_rows", 0)
        if chunk_rows and output in ("patch", "tile", "all"):
            return self._pool_patch(self._forward_release_chunked(
                x, patch_size_m // 10, output, chunk_rows), output)
        return self._pool_patch(self.anysat.model.forward_release(
            x, patch_size_m // 10, output=output, **kwargs), output)

    # [MOD-L8] NUOVO: media della mappa di patch fino a output_pool_grid x
    # output_pool_grid (AdaptiveAvgPool, come Copernicus-FM per il 4x4).
    def _pool_patch(self, raw, output):
        # [MOD-GRID] controllo della griglia NATIVA (prima di qualunque media):
        # con --grid G la mappa di patch che esce da AnySat deve essere GxG.
        g_native = getattr(self.config, "patch_grid", None)
        if output == "patch" and g_native and tuple(raw.shape[1:3]) != (g_native, g_native):
            raise ValueError(
                f"[MOD-GRID] AnySat ha restituito una griglia {raw.shape[1]}x{raw.shape[2]} "
                f"ma era richiesta la griglia nativa {g_native}x{g_native} "
                f"(patch_size_m={self.config.patch_size_m}): controlla img_size/patch_size_m.")
        g = getattr(self.config, "output_pool_grid", None)
        if output != "patch" or not g:
            return raw
        if raw.shape[1] % g or raw.shape[2] % g:
            raise ValueError(f"Griglia di patch {raw.shape[1]}x{raw.shape[2]} non "
                             f"divisibile per output_pool_grid={g}")
        t = raw.permute(0, 3, 1, 2)                                 # [B,C,H,W]
        t = torch.nn.functional.adaptive_avg_pool2d(t, g)           # [B,C,g,g]
        return t.permute(0, 2, 3, 1).contiguous()                   # [B,g,g,C]

    # [MOD-L8] NUOVO: forward_release di AnySat eseguito a blocchi di righe di patch
    def _forward_release_chunked(self, x, scale: int, output: str, chunk_rows: int):
        """Replica ESATTA di AnyModule.forward_release (una modalita', no modis,
        output patch/tile/all), ma projector + spatial_encoder vengono eseguiti
        su strisce di `chunk_rows` righe di patch alla volta.

        E' equivalente perche' entrambi lavorano in modo indipendente:
          - projector (LTAE): per singolo pixel;
          - spatial_encoder: per singola patch (attenzione tra i sub-patch
            della stessa patch).
        Solo dopo, i token di patch (uno per patch) passano nei blocchi
        transformer globali, identici all'originale. Il picco di memoria passa
        da ~(tutti i pixel del tile) a ~(pixel di una striscia).
        """
        model = self.anysat.model
        mods = [m for m in x if not (m.endswith("_dates") or m.endswith("_mask"))]
        if len(mods) != 1 or mods[0] == "modis":
            raise ValueError(f"forward a blocchi supporta una sola modalita' (non modis), ricevute {mods}")
        mod = mods[0]
        img = x[mod]
        dates = x[f"{mod}_dates"]
        mask = x.get(f"{mod}_mask")
        proj = getattr(model, f"projector_{mod}")
        B = img.shape[0]
        s_px = max(1, scale // getattr(proj, "reduce_scale", 1))   # pixel per lato di patch
        n = img.shape[-1] // s_px                                    # patch per lato

        # [MOD-L8] FIX memoria nel fine-tuning: se projector e spatial_encoder
        # sono congelati (es. --unfreeze proportional), li eseguo senza grafo
        # dei gradienti. Senza questo, la l8_mask fa passare il pad_parameter
        # (che PatchLTAEMulti mette temporaneamente requires_grad=True) e
        # PyTorch conserva TUTTE le attivazioni di questa parte -> OOM.
        # I gradienti dei parametri allenabili (ultimi blocchi, cls, norm)
        # restano identici: questa parte non ha parametri da allenare.
        front_trainable = any(
            p.requires_grad
            for name, p in list(proj.named_parameters())
            + list(model.spatial_encoder.named_parameters())
            if not name.endswith("pad_parameter")
        )
        ctx = contextlib.nullcontext() if front_trainable else torch.no_grad()

        rows = []
        with ctx:
            for r0 in range(0, n, chunk_rows):
                r1 = min(r0 + chunk_rows, n)
                strip = img[..., r0 * s_px:r1 * s_px, :n * s_px]
                if mask is not None:
                    tok = proj(strip, dates, scale, mask)
                else:
                    tok = proj(strip, dates, scale)                      # [B*n_strip, s_px^2, D]
                tok = model.spatial_encoder.forward_release(tok, mod, scale)  # [B*n_strip, D]
                rows.append(tok.view(B, (r1 - r0) * n, -1))
        tokens = torch.cat(rows, dim=1)                              # [B, n*n, D] (row-major)

        C = tokens.shape[-1]
        pos_fn = sys.modules[type(model).__module__].get_2d_sincos_pos_embed_with_scale
        pos_embed = pos_fn(C, n, scale, cls_token=True).to(tokens.device)
        tokens = tokens + pos_embed[:, 1:, :]
        if model.cls_token is not None:
            cls_tokens = (model.cls_token + pos_embed[:, :1, :]).expand(B, -1, -1)
            tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = model.patch_drop(tokens)
        tokens = model.norm_pre(tokens)
        for blk in model.blocks[:-1]:
            tokens = blk(tokens)
        tokens = model.blocks[-1].forward_release(tokens, n_modalities=1, modis=False, scale=scale)
        if output == "tile":
            return tokens[:, 0, :]
        if output == "patch":
            return tokens[:, 1:, :].reshape(B, n, n, C)
        return tokens

    # ----------------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------------
    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run AnySat in one of the configured extraction modes.

        Args:
            batch: dict with the AnySat input format; at minimum it must
                contain '<mod>' [B, T, C, H, W] and '<mod>_dates' [B, T]
                (+ opzionale '<mod>_mask').

        Returns:
            * If exactly one mode in config.extract_modes: the corresponding
              tensor as documented by AnySat (`'patch'` → [B, D, h, w];
              `'dense'` → [B, 2D, H, W]).
            * If multiple modes: a dict {mode: tensor}.
        """
        modes = self.config.extract_modes
        if not modes:
            raise ValueError("config.extract_modes is empty")

        # [MOD-L8] forward usa forward_anysat invece di self.anysat(...)
        ps = self.config.patch_size_m

        outputs: Dict[str, torch.Tensor] = {}
        for mode in modes:
            if mode == "patch":
                # AnySat returns [B, H, W, C] (channel-LAST)
                raw = self.forward_anysat(batch, "patch", ps)
                outputs["patch"] = _to_channel_first(raw)
            elif mode == "dense":
                # AnySat returns [B, H, W, 2C] (channel-LAST)
                raw = self.forward_anysat(
                    batch, "dense", ps,
                    output_modality=self.config.output_modality)
                outputs["dense"] = _to_channel_first(raw)
            elif mode == "tile":
                # AnySat returns [B, C] already; leave as-is
                outputs["tile"] = self.forward_anysat(batch, "tile", ps)
            elif mode == "all":
                outputs["all"] = self.forward_anysat(batch, "all", ps)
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

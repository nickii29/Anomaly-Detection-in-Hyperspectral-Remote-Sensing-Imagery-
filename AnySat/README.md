# AnySat Backbone

Self-contained feature extractor that wraps the pretrained **AnySat** model
([CVPR 2025](https://arxiv.org/abs/2412.14123),
[github.com/gastruc/AnySat](https://github.com/gastruc/AnySat)) into the same
HyperFree-style layout used by `Copernicus-FM` in this repository, so that the
existing `patchcore/` pipeline can consume its features without changes.

## Files

- `config.py` — `BackboneConfig` dataclass + per-dataset presets (FLOGA by default).
- `dataloader.py` — Reads FLOGA `.pt` tiles, reorders 9 bands to AnySat's 10-channel
  Sentinel-2 layout, normalises, and packs into the dict AnySat expects.
- `norm_stats.py` — Sentinel-2 mean/std fallback (DOFA values, extended to 10 channels).
- `model.py` — `AnySatBackbone` wrapper. Loads AnySat through `torch.hub`,
  exposes a forward that runs one or several of the AnySat output modes.
- `main.py` — Entry point: iterates the dataset and saves `.pt` feature tensors
  under `Extracted Features/features_anysat/<mode>/<sample>.pt`.
- `sanity_check.py` — Minimal script that verifies AnySat can be loaded and
  produces tensors of the expected shape on a random batch.
- `compute_floga_s2_stats.py` — Standalone script that computes proper FLOGA
  Sentinel-2 mean/std for use in `config.py` (do this once on the training set).

## How FLOGA maps to AnySat's Sentinel-2 input

| AnySat S2 slot | Wavelength | Source FLOGA band |
|---|---|---|
| 0 (B2)  | 490 nm  | FLOGA idx 0 |
| 1 (B3)  | 560 nm  | FLOGA idx 1 |
| 2 (B4)  | 665 nm  | FLOGA idx 2 |
| 3 (B5)  | 705 nm  | FLOGA idx 3 |
| 4 (B6)  | 740 nm  | FLOGA idx 4 |
| 5 (B7)  | 783 nm  | FLOGA idx 5 |
| 6 (B8)  | 842 nm  | **duplicated from FLOGA B8a (idx 8)** |
| 7 (B8a) | 865 nm  | FLOGA idx 8 |
| 8 (B11) | 1610 nm | FLOGA idx 6 |
| 9 (B12) | 2190 nm | FLOGA idx 7 |

The "missing B8" is filled by duplicating B8a, which is spectrally adjacent
(865 vs 842 nm). This is an approximation; a future improvement is to
interpolate linearly between B7 (783 nm) and B8a (865 nm) for a better B8 guess.

## Workflow

### Step 1 — Sanity check (no data needed)

```bash
cd AnySat-Backbone
python sanity_check.py
```

This downloads AnySat through `torch.hub` (~1 GB the first time) and runs a
random batch through. Expected output: two tensor shapes, one for `'patch'`
and one for `'dense'` mode.

### Step 2 — Compute FLOGA-specific normalisation stats (optional but recommended)

```bash
python compute_floga_s2_stats.py \
    --train-csv ../FLOGA/finetuning\ data/floga_splits/images_train_semisupervised.csv \
    --base-root ../FLOGA
```

Copy the printed `s2_mean` and `s2_std` lists into `BackboneConfig` defaults in
`config.py`. If you skip this step, the DOFA fallback in `norm_stats.py` is used
(works, but suboptimal).

### Step 3 — Extract features

```bash
python main.py
```

Reads the FLOGA CSV defined in `config.py`, runs AnySat on every tile, and
saves per-sample `.pt` files. By default both `'patch'` and `'dense'` modes are
extracted in one pass into two subdirectories.

### Step 4 — Run PatchCore (existing pipeline, no changes)

For the `'patch'` features:

```bash
cd ../patchcore
python3 full_patchcore_pipeline.py \
    --features-folder ../anysat_backbone/Extracted\ Features/features_anysat/patch \
    --labels-csv ../FLOGA/finetuning\ data/floga_splits/images_test_semisupervised.csv \
    --bank-dir banks \
    --results-root results/anysat_patch \
    --dataset-name flogatest_anysat_patch \
    --sampling-ratio 0.1 \
    --coreset-method random
```

For the `'dense'` features just point `--features-folder` to the `dense/` subdir
and adjust `--dataset-name`.

## Output tensor shapes

For a FLOGA tile resized to `img_size=60` pixels @ 10 m (so 600 m × 600 m tile)
and `patch_size_m=20` (giving 30×30 patches):

| Mode | Output shape (per tile) | Notes |
|---|---|---|
| `'patch'` | `[768, 30, 30]` | one vector per 20 m patch (post combiner) |
| `'dense'` | `[1536, 60, 60]` | one vector per 10 m sub-patch (patch ⊕ sub-patch) |
| `'tile'`  | `[768]`         | single CLS-token vector (use for fine-tuning losses) |

Adjust `patch_size_m` in `config.py` to trade off feature map resolution vs.
memory and inference speed. Keep the number of patches per tile under ~1024
(AnySat README recommendation).


## Notes on multi-modality

AnySat is multi-modal but here we use **only Sentinel-2**. To add e.g.
Sentinel-1, extend `dataloader.py` to also load and pack `s1` (or `s1-asc`) and
the model wrapper will pick it up automatically — AnySat reads the modality
keys present in the dict.

## Acknowledgements

- AnySat: G. Astruc et al., *AnySat: One Earth Observation Model for Many
  Resolutions, Scales, and Modalities*, CVPR 2025.
  [Repo](https://github.com/gastruc/AnySat) ·
  [Weights](https://huggingface.co/g-astruc/AnySat)

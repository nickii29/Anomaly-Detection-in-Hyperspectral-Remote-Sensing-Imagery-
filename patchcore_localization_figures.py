#!/usr/bin/env python3
"""
patchcore_localization_figures.py

FIGURE DI LOCALIZZAZIONE per PatchCore (prova visiva per la tesi/difesa).

Complementare a `pixel_level_metrics.py`:
  - pixel_level_metrics.py  -> il NUMERO (AUROC per-pixel): quanto bene localizza.
  - QUESTO SCRIPT           -> l'IMMAGINE: mostra DOVE localizza.

Per ogni immagine POST anomala con maschera GT non vuota produce un pannello:

    [ RGB ] [ Heatmap anomalia ] [ RGB + heatmap + contorno GT ] [ Maschera GT ]

La heatmap nasce dagli score patch-per-patch (`_patches.csv` che PatchCore gia'
salva): gli score vengono rimessi in griglia (side x side) e "gonfiati"
(upsampling bilinear) alla risoluzione piena, esattamente come in
pixel_level_metrics.py. L'orientamento (righe/colonne o trasposto) viene scelto
UNA volta per dataset confrontando con le GT, così un eventuale scambio
righe/colonne non falsa le figure.

--------------------------------------------------------------------------------
USO TIPICO (sul server, nell'env con torch/pandas/matplotlib):

    # una singola backbone
    python patchcore_localization_figures.py \
        --patches /data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv \
        --out-dir figs/hyperfree_frozen \
        --max 20

    # tutte le backbone del registro in un colpo (usa i percorsi qui sotto)
    python patchcore_localization_figures.py --all --out-root figs_localizzazione --max 15

    # NUOVO: heatmap anche delle immagini NORMALI (POST senza incendio, maschera
    # GT vuota) -- es. ActiveFire_baby. Le normali finiscono in <out-dir>/normali/,
    # le anomale restano in <out-dir>/ come prima.
    python patchcore_localization_figures.py --dataset activefire_baby \
        --manifest-csv /data/datasets/ActiveFire_baby/manifest.csv \
        --dataset-root /data/datasets/ActiveFire_baby \
        --patches <stesso _patches.csv di TEST usato per pixel_level_metrics.py> \
        --out-dir figs_af_baby/hyperfree_frozen \
        --images both --max 20

    NUOVO (23/10) -- SCALA DI COLORE GLOBALE PER TUTTE LE FIGURE (confronto onesto)
    Di default ora OGNI figura (anomale E normali, qualunque --images) usa la
    stessa scala di colore del proprio modello: vmin/vmax = percentili
    --p-low/--p-high (default 1-99) di TUTTI gli score patch delle immagini POST
    del _patches.csv di TEST (normali + anomale). Dentro una backbone quindi
    stesso colore = stesso score in qualunque immagine: una normale con score
    bassi resta scura, un'anomala e' chiara solo se il modello le da' davvero
    score alti. Tra backbone diverse gli score NON hanno la stessa unita' di
    misura (es. Copernicus ~10-200, HyperFree ~0.1-0.8): ogni backbone ha la sua
    colorbar, calcolata pero' con la stessa regola. I vmin/vmax usati vengono
    salvati in <out-dir>/_scala_colore.json (utile per la didascalia in tesi).
    La vecchia scala per immagine resta disponibile solo esplicitamente
    (--norm per-image): stira ogni heatmap sul proprio range, quindi qualunque
    immagine (anche una normale) sembra avere zone calde -> NON usarla per
    confronti. I testi delle figure sono in inglese (vedi DATASET_TEXT).
    Le normali possono avere un ordinamento separato (--sort-by-normal; con
    random e lo stesso --seed = le stesse 20 per tutte le backbone, come le
    figure precedenti), cosi' un solo lancio con --images both rifa' anomale +
    normali con gli stessi criteri di prima.

    Per rigenerare TUTTO (FLOGA + ActiveFire_baby, stesse immagini di prima):
        bash run_heatmaps_scala_globale.sh

    NUOVO (24/10) -- ORIENTAMENTO: --orientation auto|normal|transpose.
    Su ActiveFire_baby i due AUROC coarse erano quasi identici (es. HyperFree
    finetuned 0.433 vs 0.434) e "auto" traspone per un millesimo, mentre
    segmentazione/pixel_level_metrics.py (metriche della tesi) legge SEMPRE la
    griglia riga per riga. Ora "auto" traspone solo con un margine >=
    ORIENT_MIN_MARGIN, e run_heatmaps_scala_globale.sh forza "normal" su
    ActiveFire_baby. L'orientamento usato e i due AUROC finiscono in
    _scala_colore.json.

    NUOVO (24/10) -- il tipo di scala (global / per-image) non compare piu' nel
    titolo della figura: resta in _scala_colore.json ("norm") e nel log.
    Figure con scala per immagine, stesse immagini delle globali:
        NORM=per-image bash run_heatmaps_scala_globale.sh   (-> heatmap_per_image/)

Le maschere GT e le RGB vengono cercate nelle cartelle di default (vedi CONFIG).
Per ActiveFire in futuro: cambi solo i percorsi (mask-root, rgb-dir) o le voci
del registro qui sotto, il resto dello script resta identico.
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import json
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# NUOVO (ActiveFire_baby): riusa manifest/maschera .bin da pixel_level_metrics.py
# (stessa cartella), cosi' le figure restano coerenti al 100% con le metriche
# pixel-level gia' calcolate (stesso caricamento, nessuna logica duplicata).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "segmentazione"))  # pixel_level_metrics.py e' in segmentazione/
from pixel_level_metrics import load_manifest, load_mask  # noqa: E402


# ==========================================================================
# CONFIG  (allineata a pixel_level_metrics.py — cambia qui per ActiveFire)
# ==========================================================================
MASK_ROOT_DEFAULT = "/data/datasets/FLOGA/FLOGA_GT"          # <base>_mask.pt
RGB_DIR_DEFAULT   = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"  # <key>.png
RGB_DIR_DEFAULT_ACTIVEFIRE = "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire"  # generata da
                                                                                            # EmbeddingProjector/generate_activefire_rgb.py

# Registro dei _patches.csv per backbone (solo PatchCore, come chiesto per FLOGA).
# Stessi percorsi di pixel_level_metrics.py -> EXPLICIT_PATCHES["patchcore", ...].
REGISTRY = {
    "universat_frozen":
        "/data/datasets/ndepalma/patchcore/results/universat_frozen/random/0.1_patches.csv",
    "universat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/universat_finetuned/random/0.1_patches.csv",
    "anysat_frozen":
        "/home/ndepalma/anysat_results/flogatest_anysat_baseline/random/0.1_patches.csv",
    "anysat_finetuned":
        "/home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1_patches.csv",
    "copernicus_frozen":
        "/data/datasets/ndepalma/patchcore/results/copernicusfm/baseline_copernicus_floga/random/0.1_patches.csv",
    "copernicus_finetuned":
        "/data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1_patches.csv",
    "hyperfree_frozen":
        "/data/datasets/ndepalma/patchcore/results/hyperfree/baseline_hyperfree_floga/random/0.1_patches.csv",
    "hyperfree_finetuned":
        "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree/random/0.1_patches.csv",
}

BURN_FRAC = 0.20   # una patch e' "bruciata" se >20% della sua area lo e' (solo per scegliere l'orientamento)
# NUOVO (24/10): in --orientation auto si traspone solo se l'AUROC coarse del
# trasposto supera quello normale di almeno questo margine. Sotto, la
# differenza e' rumore (ActiveFire_baby: 0.433 vs 0.434) e si tiene "normal".
ORIENT_MIN_MARGIN = 0.05

# Registro _patches.csv per ActiveFire (solo PatchCore). Stessi percorsi di
# pixel_level_metrics.py -> EXPLICIT_PATCHES_ACTIVEFIRE["patchcore", ...].
REGISTRY_ACTIVEFIRE = {
    "universat_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_universat/random/0.1_patches.csv",
    # UniverSat finetuned su ActiveFire: run "ft_margin10_10ep" (18 settembre),
    # quello della tabella della tesi (PatchCore AUROC img 0.7427; SubspaceAD
    # sullo stesso run 0.6126). NON activefire_finetuned_universat_sep13 (0.6893).
    "universat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_ft_margin10_10ep/random/0.1_patches.csv",
    "anysat_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_anysat/random/0.1_patches.csv",
    "anysat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_anysat/random/0.1_patches.csv",
    "copernicus_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen_copernicus/random/0.1_patches.csv",
    "copernicus_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned_copernicus/random/0.1_patches.csv",
    "hyperfree_frozen":
        "/data/datasets/ndepalma/patchcore/results/activefire_frozen/random/0.1_patches.csv",
    "hyperfree_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_finetuned/random/0.1_patches.csv",
}

# Le maschere ActiveFire sono .tif, divise per continente + una cartella 'masks'
# (stessi percorsi e stessa logica di pixel_level_metrics.py).
ACTIVEFIRE_MASK_DIRS = [
    "/data/datasets/ActiveFire/masks",
    "/data/datasets/ActiveFire/Africa_masks",
    "/data/datasets/ActiveFire/Asia_masks",
    "/data/datasets/ActiveFire/Europe_masks",
    "/data/datasets/ActiveFire/North_America_masks",
    "/data/datasets/ActiveFire/Oceania_masks",
    "/data/datasets/ActiveFire/South_America_masks",
]
ACTIVEFIRE_ANNOTATORS = ["intersection", "voting", "Kumar-Roy", "Murphy", "Schroeder"]

# NUOVO: ActiveFire_baby (dataset attuale, diverso dal vecchio "activefire" sopra).
# Maschere .bin (float32, 256x256) indicizzate da manifest.csv (colonna
# mask_path) -- stesso schema di pixel_level_metrics.py, NON i .tif multi-
# annotatore del vecchio ActiveFire. Non serve un REGISTRY hardcoded: usa
# --patches <file> con LO STESSO _patches.csv gia' passato come
# --test-patches-csv a pixel_level_metrics.py per quella combinazione, cosi'
# le figure sono coerenti al 100% con le metriche gia' calcolate. Se vuoi
# anche --all, popola questo dict con i path v2 (bank/model condiviso
# VAL/TEST) delle combo PatchCore.
RGB_DIR_DEFAULT_ACTIVEFIRE_BABY = "/data/datasets/ndepalma/EmbeddingProjector/RGB_activefire_baby"
# NUOVO (23/10): registro compilato, cosi' --all funziona anche su
# ActiveFire_baby. Percorsi di TEST presi da EmbeddingProjector/
# umap_explorer_complete.py e da patch_level_score_distribution_analysis.py
# (blocchi 19/10 e 21/10, "verificato su Urania il 21/10": AUROC immagine =
# report, TEST 569/57), tutti DOPO il fix layout .bin (hwc). I frozen sono
# stati salvati con un'altra --results-root -> cartelle annidate. Se una
# combinazione ha un CSV diverso, cambia solo la riga qui sotto
# (file mancante = [SKIP]).
REGISTRY_ACTIVEFIRE_BABY = {
    "universat_frozen":
        "/data/datasets/ndepalma/patchcore/results/universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc/random/0.1_patches.csv",
    "universat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_universat_hwc/random/0.1_patches.csv",
    "anysat_frozen":
        "/data/datasets/ndepalma/patchcore/results/anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc/random/0.1_patches.csv",
    "anysat_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_anysat_l8_256_hwc/random/0.1_patches.csv",
    "copernicus_frozen":
        "/data/datasets/ndepalma/patchcore/results/copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc/random/0.1_patches.csv",
    "copernicus_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_copernicus/random/0.1_patches.csv",
    "hyperfree_frozen":
        "/data/datasets/ndepalma/patchcore/results/hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc/random/0.1_patches.csv",
    "hyperfree_finetuned":
        "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_hyperfree/random/0.1_patches.csv",
}

# NUOVO (23/10): testi delle figure (in inglese) che dipendono dal dataset.
# - "image": titolo del primo pannello. FLOGA e il vecchio ActiveFire usano
#   RGB vere (B4-B3-B2: generate_floga_rgb.py / generate_activefire_rgb.py);
#   per ActiveFire_baby i PNG sono falso colore B12/B11/B8A -> R/G/B
#   (generate_activefire_baby_rgb.py, default --band-order 0 1 2).
# - "gt": cosa contiene la maschera GT.
DATASET_TEXT = {
    "floga":           {"image": "RGB",                        "gt": "burned area"},
    "activefire":      {"image": "RGB",                        "gt": "active fire"},
    # "activefire_baby": {"image": "False color (B12, B11, B8A)", "gt": "active fire"},  # 23/10
    "activefire_baby": {"image": "RGB",                        "gt": "active fire"},  # NUOVO (10/11): solo "RGB"
}

# NUOVO (23/10): nome leggibile della backbone nel titolo della figura
# (chiave del registro, es. "hyperfree_finetuned" -> "HyperFree finetuned").
BACKBONE_NAMES = {"hyperfree": "HyperFree", "copernicus": "Copernicus-FM",
                  "universat": "UniverSat", "anysat": "AnySat"}


def pretty_model_name(key):
    """'hyperfree_finetuned' -> 'HyperFree finetuned'. Chiavi sconosciute: invariate."""
    if not key:
        return ""
    head, _, tail = str(key).partition("_")
    if head not in BACKBONE_NAMES:
        return str(key)
    return f"{BACKBONE_NAMES[head]} {tail}".strip()


def load_activefire_baby_mask(base, manifest, dataset_root):
    """base = sample_key del manifest.csv (stesso schema di pixel_level_metrics.py:
    k.endswith('_post') -> base = k[:-len('_post')])."""
    meta = manifest.get(base)
    if meta is None:
        return None
    try:
        return load_mask(dataset_root, meta["mask_path"]).astype(np.float32)
    except Exception as e:
        print(f"[WARN] {base}: errore caricando la maschera ({meta.get('mask_path')}): {e}")
        return None


_AF_INDEX = None


def _activefire_index(mask_dirs=None):
    """Indice una-tantum { stem_senza_estensione -> path } di tutte le .tif."""
    global _AF_INDEX
    if _AF_INDEX is not None:
        return _AF_INDEX
    dirs = mask_dirs or ACTIVEFIRE_MASK_DIRS
    idx = {}
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".tif"):
                idx.setdefault(fn[:-4], os.path.join(d, fn))
    _AF_INDEX = idx
    print(f"[INFO] ActiveFire: indicizzate {len(idx)} maschere .tif.")
    return idx


def _read_tif_mask(path):
    try:
        import tifffile
        arr = tifffile.imread(path)
    except Exception:
        from PIL import Image
        arr = np.asarray(Image.open(path))
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] <= 4 else arr[..., 0]
    if arr.ndim != 2:
        return None
    return (arr > 0).astype(np.float32)


def load_activefire_mask(base):
    """base es. 'LC08_..._RT_p00177' (senza _post). Cerca la .tif
    <scene>_<annotatore>_p<id>.tif con priorita' agli annotatori."""
    idx = _activefire_index()
    head, sep, tail = base.rpartition("_p")
    if not sep:
        return None
    for ann in ACTIVEFIRE_ANNOTATORS:
        p = idx.get(f"{head}_{ann}_p{tail}")
        if p:
            m = _read_tif_mask(p)
            if m is not None and m.ndim == 2:
                return m
    return None


# ==========================================================================
# I/O maschere e RGB
# ==========================================================================
def stem_key(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


def load_pixel_mask(base, mask_root):
    """Carica <base>_mask.pt, binarizza (bruciato=1). None se assente/non 2D."""
    p = os.path.join(mask_root, base + "_mask.pt")
    if not os.path.exists(p):
        return None
    try:
        t = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        t = torch.load(p, map_location="cpu", weights_only=False)
    m = t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)
    m = np.squeeze(m)
    if m.ndim == 3:
        m = m[0] if m.shape[0] <= 4 else m[..., 0]
    if m.ndim != 2:
        return None
    return (m > 0).astype(np.float32)


def load_rgb(key, rgb_dir):
    """Carica la RGB gia' generata (<key>.png). None se assente. -> [H,W,3] in [0,1]."""
    if not rgb_dir:
        return None
    p = os.path.join(rgb_dir, key + ".png")
    if not os.path.exists(p):
        return None
    try:
        from PIL import Image
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        return arr
    except Exception:
        return None


def downsample_mask_frac(m, side):
    """Frazione bruciata per patch su griglia side x side (per l'orientamento)."""
    H, W = m.shape
    hs, ws = H // side, W // side
    if hs == 0 or ws == 0:
        from PIL import Image
        im = Image.fromarray((m * 255).astype("uint8")).resize((side, side))
        return np.asarray(im, dtype="float32") / 255.0
    m = m[:hs * side, :ws * side]
    return m.reshape(side, hs, side, ws).mean(axis=(1, 3))


def upsample_scoremap(grid, out_hw, mode="bilinear"):
    """Upsampla una mappa (side,side) a out_hw=(H,W)."""
    t = torch.from_numpy(np.ascontiguousarray(grid)).float()[None, None]
    if mode == "bilinear":
        up = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
    else:
        up = F.interpolate(t, size=out_hw, mode="nearest")
    return up[0, 0].numpy()


# ==========================================================================
# Caricamento _patches.csv -> {key: array score per patch}
# ==========================================================================
def load_patches(patches_csv):
    df = pd.read_csv(patches_csv)

    # auto-detect colonne (robusto a naming diversi)
    def pick(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None
    c_img = pick(["image_name", "image", "filename", "name"])
    c_idx = pick(["patch_index", "patch_id", "index", "idx"])
    c_sc  = pick(["patch_score", "score", "anomaly_score", "value"])
    if c_img is None or c_idx is None or c_sc is None:
        raise ValueError(
            f"Colonne non riconosciute in {patches_csv}: {list(df.columns)}. "
            "Attese image_name/patch_index/patch_score."
        )
    df = df.rename(columns={c_img: "image_name", c_idx: "patch_index", c_sc: "patch_score"})
    df["_key"] = df["image_name"].map(stem_key)
    df = df.sort_values(["_key", "patch_index"])
    by_key = {k: g["patch_score"].to_numpy(float) for k, g in df.groupby("_key", sort=False)}
    return by_key, df["patch_score"].to_numpy(float)


def as_square_grid(scores):
    """array patch -> griglia (side, side) o None se non e' un quadrato perfetto."""
    n = len(scores)
    side = int(round(np.sqrt(n)))
    if side * side != n or side < 2:
        return None
    return scores.reshape(side, side)


# ==========================================================================
# Scelta orientamento globale (normal vs transpose) come in pixel_level_metrics
# ==========================================================================
def choose_orientation(by_key, mask_loader, mode="auto"):
    """Sceglie l'orientamento con soglia BURN_FRAC (20%% della patch bruciata).
    Se meno di 5 immagini hanno patch 'bruciate' a quella soglia (tipico di
    ActiveFire: fuochi di pochi pixel, nessuna patch arriva al 20%%), ripete
    con soglia 0 (patch bruciata = contiene almeno un pixel di fuoco).

    NUOVO (24/10) mode:
      - "normal" / "transpose": orientamento FORZATO. "normal" = griglia letta
        riga per riga, esattamente come segmentazione/pixel_level_metrics.py
        (flat.reshape(gh, gw), non traspone mai) -> figure coerenti con le
        metriche pixel-level della tesi.
      - "auto": come prima, ma si traspone solo se il trasposto e' meglio di
        almeno ORIENT_MIN_MARGIN; altrimenti "normal" (prima bastava +0.001,
        cioe' un lancio di moneta quando il modello non localizza)."""
    orient, a_n, a_t, n_used = _choose_orientation(by_key, mask_loader, BURN_FRAC)
    if n_used < 5:
        print(f"[INFO] orientamento: solo {n_used} immagini utili con soglia {BURN_FRAC:.0%} "
              f"(fuochi troppo piccoli) -> riprovo con soglia 'almeno 1 pixel di fuoco'.")
        orient, a_n, a_t, n_used = _choose_orientation(by_key, mask_loader, 0.0)
    print(f"[INFO] orientamento calcolato su {n_used} immagini anomale.")
    if mode in ("normal", "transpose"):
        print(f"[INFO] orientamento FORZATO a '{mode}' (--orientation {mode}).")
        return mode, a_n, a_t
    if orient == "transpose" and not (a_t - a_n >= ORIENT_MIN_MARGIN):
        print(f"[ATTENZIONE] il trasposto e' meglio solo di {a_t - a_n:+.3f} (< {ORIENT_MIN_MARGIN}): "
              f"differenza non significativa -> tengo 'normal' (riga per riga, come pixel_level_metrics.py).")
        orient = "normal"
    return orient, a_n, a_t


def _choose_orientation(by_key, mask_loader, burn_frac):
    from sklearn.metrics import roc_auc_score

    pools = {"normal": {"s": [], "y": []}, "transpose": {"s": [], "y": []}}
    for k, s in by_key.items():
        if not k.endswith("_post"):
            continue
        grid = as_square_grid(s)
        if grid is None:
            continue
        base = k[:-5]
        mask = mask_loader(base)
        if mask is None or mask.sum() == 0 or mask.sum() == mask.size:
            continue
        side = grid.shape[0]
        yb = (downsample_mask_frac(mask, side) > burn_frac).astype(int).ravel()
        if yb.min() == yb.max():
            continue
        pools["normal"]["s"].append(grid.ravel());    pools["normal"]["y"].append(yb)
        pools["transpose"]["s"].append(grid.T.ravel()); pools["transpose"]["y"].append(yb)

    def auroc(o):
        if not pools[o]["s"]:
            return float("nan")
        y = np.concatenate(pools[o]["y"]); x = np.concatenate(pools[o]["s"])
        if y.min() == y.max():
            return float("nan")
        return float(roc_auc_score(y, x))

    a_n, a_t = auroc("normal"), auroc("transpose")
    orient = "normal" if np.nan_to_num(a_n, nan=-1) >= np.nan_to_num(a_t, nan=-1) else "transpose"
    return orient, a_n, a_t, len(pools["normal"]["s"])


# ==========================================================================
# Normalizzazione colore globale della heatmap (scala di colore coerente)
# ==========================================================================
def global_color_range(all_scores, p_low=1.0, p_high=99.0):
    vmin = float(np.percentile(all_scores, p_low))
    vmax = float(np.percentile(all_scores, p_high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def post_scores(by_key, all_scores):
    """NUOVO (23/10): score patch delle sole immagini POST (normali + anomale),
    cioe' esattamente la popolazione da cui escono le figure. Con la pipeline
    attuale il _patches.csv di TEST contiene gia' solo POST (le PRE finiscono
    nella memory bank), quindi di solito coincide con all_scores; se non ci
    sono chiavi _post si ricade su tutti gli score."""
    post = [s for k, s in by_key.items() if k.endswith("_post")]
    return np.concatenate(post) if post else np.asarray(all_scores, dtype=float)


# ==========================================================================
# Figura per una singola immagine
# ==========================================================================
def make_figure(key, grid, mask, rgb, vmin, vmax, out_png,
                cmap="inferno", overlay_alpha=0.5, norm_mode="global",
                p_low=2.0, p_high=98.0, extra="", texts=None, model_label=""):
    """Salva il pannello RGB | Heatmap | Overlay(+contorno GT) | GT per una immagine.
    Testi della figura in inglese; texts = voce di DATASET_TEXT (titolo del
    primo pannello e contenuto della GT), model_label = nome del modello nel titolo.

    norm_mode:
      - "global" (DEFAULT dal 23/10): vmin/vmax globali del modello, uguali per
                     TUTTE le figure di quel _patches.csv (normali e anomale):
                     stesso colore = stesso score in ogni immagine -> confronto
                     onesto. Gli score fuori da [vmin, vmax] saturano ai colori
                     estremi (le punte della colorbar lo segnalano).
      - "per-image": la scala usa il range di QUESTA immagine (percentili
                     p_low/p_high). Fa risaltare la struttura interna, ma stira
                     ogni immagine su tutta la colormap: anche una normale sembra
                     avere zone calde -> solo per esplorare, NON per confronti.
    """
    texts = texts or DATASET_TEXT["floga"]
    H, W = mask.shape
    heat = upsample_scoremap(grid, (H, W), mode="bilinear")

    if norm_mode == "per-image":
        lo = float(np.percentile(heat, p_low))
        hi = float(np.percentile(heat, p_high))
        if hi <= lo:
            hi = lo + 1e-6
        norm = Normalize(vmin=lo, vmax=hi)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    has_rgb = rgb is not None
    ncols = 4 if has_rgb else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4.4))
    ci = 0

    if has_rgb:
        # se la RGB non e' alla risoluzione della mask, la ridimensiono
        if rgb.shape[:2] != (H, W):
            from PIL import Image
            rgb_img = np.asarray(
                Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((W, H)),
                dtype=np.float32,
            ) / 255.0
        else:
            rgb_img = rgb
        axes[ci].imshow(rgb_img); axes[ci].set_title(texts["image"]); axes[ci].axis("off"); ci += 1

    # heatmap
    im = axes[ci].imshow(heat, cmap=cmap, norm=norm)
    axes[ci].set_title("Anomaly heatmap (PatchCore)")
    axes[ci].axis("off")
    cb = fig.colorbar(im, ax=axes[ci], fraction=0.046, pad=0.04, extend="both")
    cb.set_label("Anomaly score")
    ci += 1

    # overlay: sfondo (RGB o heatmap) + heatmap semitrasparente + contorno GT
    if has_rgb:
        axes[ci].imshow(rgb_img)
        axes[ci].imshow(heat, cmap=cmap, norm=norm, alpha=overlay_alpha)
    else:
        axes[ci].imshow(heat, cmap=cmap, norm=norm)
    is_normal = not bool(np.any(mask > 0))
    if not is_normal:   # immagine normale: maschera vuota -> niente contorno (evita warning matplotlib)
        axes[ci].contour(mask, levels=[0.5], colors="lime", linewidths=1.4)
    axes[ci].set_title("Overlay" if is_normal else "Overlay + GT contour")
    axes[ci].axis("off")
    ci += 1

    # maschera GT
    axes[ci].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[ci].set_title("GT mask (empty: normal)" if is_normal else f"GT mask ({texts['gt']})")
    axes[ci].axis("off")

    tag = "NORMAL" if is_normal else "ANOMALOUS"
    head = f"{model_label}  |  " if model_label else ""
    # 24/10: il tipo di scala non compare piu' nel titolo (resta in _scala_colore.json e nel log)
    # fig.suptitle(f"{head}{key}  [{tag}]  patch score max={np.max(grid):.3f}  mean={np.mean(grid):.3f}"
    #              f"{extra}", fontsize=10)  # 24/10
    # NUOVO (10/11): nel titolo solo il nome del modello (--label) e il nome del sample;
    # niente [ANOMALOUS/NORMAL], score max/mean, pixel AUROC ne' tipo di scala.
    # Normale/anomala si vede comunque dal titolo del pannello della GT.
    fig.suptitle(f"{head}{key}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
# Metrica di "bonta' localizzazione" per immagine (per ordinare gli esempi)
# ==========================================================================
def pixel_auroc(grid, mask):
    """AUROC per-pixel della singola immagine: heatmap (upsampling bilinear,
    come nelle figure) contro la maschera GT a piena risoluzione. 1.0 = tutti
    i pixel di fuoco sono piu' caldi di tutto lo sfondo; 0.5 = a caso.
    Funziona anche con fuochi di pochi pixel (a differenza di loc_ratio, che
    lavora sulla griglia coarse e con fuochi piccoli da' NaN)."""
    from sklearn.metrics import roc_auc_score
    y = (mask > 0).ravel().astype(int)
    if y.min() == y.max():
        return float("nan")
    heat = upsample_scoremap(grid, mask.shape, mode="bilinear")
    return float(roc_auc_score(y, heat.ravel()))


def loc_ratio(grid, mask):
    """rapporto score-medio-dentro / score-medio-fuori sulla griglia coarse."""
    side = grid.shape[0]
    md = downsample_mask_frac(mask, side) > BURN_FRAC
    if not md.any() or md.all():
        return float("nan")
    inside = grid[md].mean()
    outside = grid[~md].mean()
    return float(inside / outside) if outside > 1e-9 else float("nan")


# ==========================================================================
# Pipeline per un singolo _patches.csv
# ==========================================================================
def _sort_and_cut(cands, sort_by, max_imgs, seed=0):
    """Ordina un gruppo di candidati e lo tronca a max_imgs.
    ratio/area non esistono per le normali (maschera vuota): per loro 'ratio'
    e 'area' ricadono su 'score' (score patch MASSIMO decrescente = prima i
    casi che piu' assomigliano a un falso allarme)."""
    is_normal_group = bool(cands) and cands[0]["normal"]
    sb = sort_by
    if is_normal_group and sb in ("ratio", "area", "pixauroc"):
        sb = "score"
    if sb == "pixauroc":
        cands.sort(key=lambda d: (np.nan_to_num(d["pix_auroc"], nan=-1)), reverse=True)
    elif sb == "ratio":
        cands.sort(key=lambda d: (np.nan_to_num(d["ratio"], nan=-1)), reverse=True)
    elif sb == "area":
        cands.sort(key=lambda d: d["area"], reverse=True)
    elif sb == "score":
        cands.sort(key=lambda d: d["max_score"], reverse=True)
    elif sb == "random":
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(cands))
        cands = [cands[i] for i in idx]
    # "none" -> ordine naturale
    if max_imgs and max_imgs > 0:
        cands = cands[:max_imgs]
    return cands


def run_one(patches_csv, out_dir, mask_loader, rgb_dir, max_imgs, sort_by,
            cmap, overlay_alpha, norm_mode="global", only_images=None,
            images="anomalous", seed=0, sort_by_normal=None,
            p_low=1.0, p_high=99.0, texts=None, model_label="", orientation="auto"):
    """images: 'anomalous' (default, comportamento originale), 'normal' (solo
    POST con maschera GT vuota) o 'both'. Le anomale vanno in out_dir, le
    normali in out_dir/normali.
    sort_by_normal: ordinamento delle normali (None = come sort_by, con
    ratio/area/pixauroc -> score come prima). p_low/p_high: percentili della
    scala globale. texts/model_label: testi in inglese della figura."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n=== {patches_csv}")
    by_key, all_scores = load_patches(patches_csv)

    orient, a_n, a_t = choose_orientation(by_key, mask_loader, orientation)
    print(f"[INFO] orientamento scelto: {orient}  (AUROC coarse normal={a_n:.3f} transpose={a_t:.3f})")

    # NUOVO (23/10): scala globale calcolata su TUTTE le patch POST del TEST
    # (normali + anomale), indipendente da quali immagini vengono disegnate:
    # stessa scala per anomale e normali, anche se generate in lanci separati.
    pool = post_scores(by_key, all_scores)
    vmin, vmax = global_color_range(pool, p_low, p_high)
    if norm_mode == "global":
        print(f"[INFO] scala colore GLOBALE (uguale per tutte le figure di questo modello): "
              f"vmin={vmin:.4f} vmax={vmax:.4f}  = percentili {p_low:g}-{p_high:g} di "
              f"{pool.size} score patch POST")
    else:
        print(f"[INFO] scala colore PER IMMAGINE (riferimento globale del modello: "
              f"vmin={vmin:.4f} vmax={vmax:.4f}).")
    with open(os.path.join(out_dir, "_scala_colore.json"), "w") as f:
        json.dump({"patches_csv": str(patches_csv), "model": model_label, "norm": norm_mode,
                   "vmin": vmin, "vmax": vmax, "p_low": p_low, "p_high": p_high,
                   "n_patch_post": int(pool.size),
                   "n_img_post": int(sum(k.endswith("_post") for k in by_key)),
                   "orientation": orient, "orientation_mode": orientation,
                   "auroc_coarse_normal": None if np.isnan(a_n) else a_n,
                   "auroc_coarse_transpose": None if np.isnan(a_t) else a_t}, f, indent=2)

    want_anom = images in ("anomalous", "both")
    want_norm = images in ("normal", "both")

    # raccogli le immagini POST (anomale con mask valida e/o normali con mask vuota)
    candidates = []
    n_no_mask = 0
    for k, s in by_key.items():
        if not k.endswith("_post"):
            continue
        grid = as_square_grid(s)
        if grid is None:
            continue
        if orient == "transpose":
            grid = grid.T
        base = k[:-5]
        mask = mask_loader(base)
        if mask is None:
            n_no_mask += 1
            continue
        is_normal = mask.sum() == 0
        if is_normal and not want_norm:
            continue
        if not is_normal and (not want_anom or mask.sum() == mask.size):
            continue
        r = loc_ratio(grid, mask) if not is_normal else float("nan")
        pa = pixel_auroc(grid, mask) if (not is_normal and sort_by == "pixauroc") else float("nan")
        area = float((mask > 0).mean())
        candidates.append({"key": k, "base": base, "grid": grid, "mask": mask,
                           "ratio": r, "pix_auroc": pa, "area": area, "normal": bool(is_normal),
                           "max_score": float(np.max(grid)), "mean_score": float(np.mean(grid))})
    if n_no_mask:
        print(f"[INFO] {n_no_mask} immagini POST saltate perche' senza maschera GT caricabile.")

    if not candidates:
        print("[WARN] nessuna immagine POST adatta (controlla --images): niente figure.")
        return 0

    if only_images:
        wanted = set(only_images)
        found_keys = {d["key"] for d in candidates}
        missing = wanted - found_keys
        if missing:
            print(f"[WARN] chiavi richieste non trovate (o senza mask valida): {sorted(missing)}")
        candidates = [d for d in candidates if d["key"] in wanted]
    else:
        # --max vale PER GRUPPO (anomale / normali)
        anom = _sort_and_cut([d for d in candidates if not d["normal"]], sort_by, max_imgs, seed)
        norm = _sort_and_cut([d for d in candidates if d["normal"]], sort_by_normal or sort_by,
                             max_imgs, seed)
        candidates = anom + norm

    norm_dir = os.path.join(out_dir, "normali")
    n_done = 0
    for d in candidates:
        rgb = load_rgb(d["key"], rgb_dir)
        dest = norm_dir if d["normal"] else out_dir
        os.makedirs(dest, exist_ok=True)
        out_png = os.path.join(dest, d["key"] + ".png")
        make_figure(d["key"], d["grid"], d["mask"], rgb, vmin, vmax, out_png,
                    cmap=cmap, overlay_alpha=overlay_alpha, norm_mode=norm_mode,
                    extra=(f"  pixel AUROC={d['pix_auroc']:.3f}" if not np.isnan(d["pix_auroc"]) else ""),
                    texts=texts, model_label=model_label)
        n_done += 1
    n_norm = sum(d["normal"] for d in candidates)
    print(f"[OK] salvate {n_done} figure ({n_done - n_norm} anomale in {out_dir}, "
          f"{n_norm} normali in {norm_dir})")

    # riepilogo csv (utile per scegliere quali mostrare alla prof)
    summ = pd.DataFrame([{"key": d["key"], "tipo": "normale" if d["normal"] else "anomala",
                          "loc_ratio": d["ratio"], "pix_auroc": d["pix_auroc"], "area_frac": d["area"],
                          "max_score": d["max_score"], "mean_score": d["mean_score"]}
                         for d in candidates])
    summ_path = os.path.join(out_dir, "_riepilogo.csv")
    summ.to_csv(summ_path, index=False)
    print(f"[OK] riepilogo -> {summ_path}")
    return n_done


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Figure di localizzazione PatchCore "
                                             "(FLOGA / ActiveFire / ActiveFire_baby).")
    ap.add_argument("--patches", help="Un singolo file _patches.csv.")
    ap.add_argument("--all", action="store_true",
                    help="Elabora tutte le backbone del REGISTRY.")
    ap.add_argument("--only", nargs="+", default=None,
                    help="Con --all: limita a queste chiavi del registro (es. hyperfree_frozen).")
    ap.add_argument("--out-dir", default="figs_localizzazione",
                    help="Cartella output (modalita' singola).")
    ap.add_argument("--out-root", default="figs_localizzazione",
                    help="Cartella radice output (modalita' --all: una sottocartella per backbone).")
    ap.add_argument("--dataset", choices=["floga", "activefire", "activefire_baby"], default="floga",
                    help="Dataset: 'floga' (REGISTRY, maschere .pt), 'activefire' "
                         "(REGISTRY_ACTIVEFIRE, maschere .tif con annotatori -- dataset VECCHIO) "
                         "o 'activefire_baby' (NUOVO: maschere .bin via manifest.csv, richiede "
                         "anche --manifest-csv e --dataset-root).")
    ap.add_argument("--manifest-csv", default=None,
                    help="Solo per --dataset activefire_baby: manifest.csv (stesso di pixel_level_metrics.py).")
    ap.add_argument("--dataset-root", default=None,
                    help="Solo per --dataset activefire_baby: root da cui risolvere mask_path del manifest.")
    ap.add_argument("--mask-root", default=MASK_ROOT_DEFAULT,
                    help="Root delle GT mask FLOGA (<base>_mask.pt). Ignorato per --dataset activefire.")
    ap.add_argument("--rgb-dir", default=None,
                    help="Cartella RGB gia' generate (<key>.png). Default: RGB_floga per FLOGA, "
                         "RGB_activefire per ActiveFire (genera con "
                         "EmbeddingProjector/generate_activefire_rgb.py). "
                         "Cartella vuota/inesistente = figure senza pannello RGB.")
    ap.add_argument("--max", type=int, default=20,
                    help="Numero massimo di immagini per backbone (0 = tutte).")
    ap.add_argument("--only-images", nargs="+", default=None,
                    help="Limita alle sole immagini con queste chiavi esatte "
                         "(es. sample00000046_60_2021_post). Se impostato, ignora "
                         "--max e --sort-by: genera tutte e sole quelle richieste.")
    ap.add_argument("--sort-by", choices=["ratio", "pixauroc", "area", "score", "random", "none"], default="ratio",
                    help="Ordine con cui scegliere gli esempi (ratio=localizza meglio prima, su griglia coarse; "
                         "pixauroc=AUROC per-pixel della singola immagine, localizza meglio prima -- "
                         "da usare con fuochi piccoli (ActiveFire), dove ratio e' quasi sempre NaN; "
                         "score=score patch massimo decrescente; random=campione casuale, vedi --seed). "
                         "Vale per le anomale; per le normali vedi --sort-by-normal.")
    ap.add_argument("--sort-by-normal", choices=["ratio", "pixauroc", "area", "score", "random", "none"],
                    default=None,
                    help="NUOVO: ordine delle NORMALI (default: come --sort-by; ratio/area/pixauroc "
                         "non esistono per le normali e ricadono su 'score'). Con 'random' e lo "
                         "stesso --seed si ottengono le stesse normali per tutte le backbone "
                         "(cosi' erano state fatte le figure precedenti).")
    ap.add_argument("--images", choices=["anomalous", "normal", "both"], default="anomalous",
                    help="Quali immagini POST: anomalous (default, come prima), normal (maschera GT "
                         "vuota, es. ActiveFire_baby has_burnt=0) o both. Le normali vanno in "
                         "<out-dir>/normali/. --max vale per ciascun gruppo.")
    ap.add_argument("--seed", type=int, default=0, help="Seed per --sort-by random.")
    ap.add_argument("--cmap", default="inferno")
    ap.add_argument("--alpha", type=float, default=0.5, help="Trasparenza heatmap nell'overlay.")
    ap.add_argument("--norm", choices=["global", "per-image"], default="global",
                    help="Scala di colore heatmap. global (DEFAULT dal 23/10, per TUTTE le figure) = "
                         "una scala per modello, uguale per normali e anomale (percentili "
                         "--p-low/--p-high di tutte le patch POST del TEST): figure confrontabili. "
                         "per-image = ogni heatmap stirata sul proprio range: solo per esplorare, "
                         "NON per confronti (anche una normale sembra avere zone calde).")
    ap.add_argument("--p-low", type=float, default=1.0,
                    help="Percentile basso della scala globale (default 1).")
    ap.add_argument("--p-high", type=float, default=99.0,
                    help="Percentile alto della scala globale (default 99).")
    ap.add_argument("--orientation", choices=["auto", "normal", "transpose"], default="auto",
                    help="NUOVO (24/10): come rimettere in griglia gli score patch. normal = riga per "
                         "riga, come segmentazione/pixel_level_metrics.py (consigliato per "
                         "ActiveFire_baby, cosi' le figure sono coerenti con le metriche della tesi). "
                         "auto = scelta dai dati, ma si traspone solo se l'AUROC coarse trasposto e' "
                         f"meglio di almeno {ORIENT_MIN_MARGIN}.")
    ap.add_argument("--label", default=None,
                    help="Nome del modello nel titolo della figura (solo modalita' singola, es. "
                         "'HyperFree finetuned'). Con --all viene dalla chiave del registro.")
    args = ap.parse_args()
    if args.norm == "per-image":
        print("[INFO] --norm per-image: ogni heatmap usa il range della propria immagine "
              "(percentili 2-98), quindi i colori non sono confrontabili tra immagini diverse.")
    if not 0 <= args.p_low < args.p_high <= 100:
        raise SystemExit("--p-low/--p-high: servono 0 <= p-low < p-high <= 100.")
    return args


def main():
    args = parse_args()

    if args.dataset == "activefire_baby":
        if not args.manifest_csv or not args.dataset_root:
            raise SystemExit("--dataset activefire_baby richiede anche --manifest-csv e --dataset-root.")
        manifest = load_manifest(Path(args.manifest_csv))
        dataset_root = Path(args.dataset_root)
        registry = REGISTRY_ACTIVEFIRE_BABY
        mask_loader = lambda base: load_activefire_baby_mask(base, manifest, dataset_root)
        rgb_dir = args.rgb_dir if args.rgb_dir is not None else RGB_DIR_DEFAULT_ACTIVEFIRE_BABY
        print(f"[INFO] Dataset = ActiveFire_baby (maschere .bin via manifest, "
              f"{len(manifest)} sample indicizzati).")
    elif args.dataset == "activefire":
        registry = REGISTRY_ACTIVEFIRE
        if args.images == "anomalous":
            mask_loader = load_activefire_mask
        else:
            # In ActiveFire (vecchio) le patch NORMALI per costruzione NON hanno
            # nessuna maschera .tif (build_activefire_splits.py: label 0 = "patch
            # SENZA nessuna maschera"), quindi load_activefire_mask ritorna None e
            # verrebbero scartate. Con --images normal/both una maschera assente
            # = maschera vuota 256x256 (le anomale hanno sempre la 'intersection').
            def mask_loader(base):
                m = load_activefire_mask(base)
                return m if m is not None else np.zeros((256, 256), np.float32)
        rgb_dir = args.rgb_dir if args.rgb_dir is not None else RGB_DIR_DEFAULT_ACTIVEFIRE
        print("[INFO] Dataset = ActiveFire (maschere .tif, solo PatchCore).")
    else:
        registry = REGISTRY
        mask_loader = lambda base: load_pixel_mask(base, args.mask_root)
        rgb_dir = args.rgb_dir if args.rgb_dir is not None else RGB_DIR_DEFAULT
        print("[INFO] Dataset = FLOGA (maschere .pt).")

    texts = DATASET_TEXT[args.dataset]   # testi in inglese delle figure
    common = dict(only_images=args.only_images, images=args.images, seed=args.seed,
                  sort_by_normal=args.sort_by_normal, p_low=args.p_low, p_high=args.p_high,
                  texts=texts, orientation=args.orientation)

    if args.all:
        keys = list(registry.keys())
        if args.only:
            keys = [k for k in keys if k in set(args.only)]
        if not keys:
            print("[WARN] registro vuoto (o --only senza corrispondenze): niente da fare.")
        total = 0
        for k in keys:
            csv = registry[k]
            if not os.path.exists(csv):
                print(f"[SKIP] {k}: manca {csv}")
                continue
            out_dir = os.path.join(args.out_root, k)
            total += run_one(csv, out_dir, mask_loader, rgb_dir,
                             args.max, args.sort_by, args.cmap, args.alpha, args.norm,
                             model_label=pretty_model_name(k), **common)
        print(f"\n[FINE] totale figure: {total}")
    else:
        if not args.patches:
            raise SystemExit("Usa --patches <file.csv> oppure --all.")
        if not os.path.exists(args.patches):
            raise SystemExit(f"File non trovato: {args.patches}")
        run_one(args.patches, args.out_dir, mask_loader, rgb_dir,
                args.max, args.sort_by, args.cmap, args.alpha, args.norm,
                model_label=args.label or "", **common)


if __name__ == "__main__":
    main()

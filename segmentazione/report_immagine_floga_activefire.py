#!/usr/bin/env python3
"""
report_immagine_floga_activefire.py
===================================
Il "capitolo 3" del report di ActiveFire_baby (LIVELLO IMMAGINE: quali immagini
anomale vengono classificate normali, quali normali vengono classificate
anomale, e perche') rifatto per FLOGA e per ActiveFire (Landsat-8, split
new_split_activefire). Nessuna metrica di segmentazione.

Usa SOLO file che esistono gia' sul server, nessuna nuova estrazione:
  <cartella risultati>/0.1.csv          score immagine (media delle patch) + label
  <cartella risultati>/0.1_patches.csv  score delle patch (per sapere DOVE e' alto)
  immagini PRE/POST e maschere GT (FLOGA_GT/*_mask.pt, ActiveFire *_masks/*.tif).

SOGLIA (livello immagine)
  Di default e' la stessa di patchcore/image_level_metrics.py, cioe' quella dei
  numeri a livello immagine gia' in tesi: argmax F1 sugli score immagine del
  TEST, "anomala se score > soglia". Gli elenchi di FN e FP sono quindi
  esattamente quelli dietro a quell'F1. Il VAL gia' scorato di FLOGA/ActiveFire
  contiene solo POST con fuoco, quindi una soglia immagine argmax F1 sul VAL non
  si puo' calcolare. Con --soglie-csv (colonne backbone,soglia) si impone invece
  una soglia fissa per backbone.

PER OGNI BACKBONE (<out-dir>/<backbone>/)
  immagini.csv               tutte le POST del TEST: score, esito TP/FN/FP/TN, ...
  falsi_negativi.csv         anomale classificate normali + descrittori +
                             motivo_suggerito (euristico) + 'categoria' vuota da compilare
  falsi_positivi.csv         normali classificate anomale + categoria_suggerita + 'categoria'
  fig_immagine_distribuzione.png
  mosaico_falsi_negativi.png  coppie PRE | POST in falso colore (stessa scala per PRE e POST);
  mosaico_falsi_positivi.png  riquadri rossi = patch con score sopra la soglia immagine
  riepilogo.json

PER IL DATASET (<out-dir>/)
  riepilogo_immagine.csv              tabella 3.1 (AUROC, soglia, TP/FN/FP/TN, P, R, F1)
  riepilogo_motivi.csv                motivi dei FN e categorie dei FP, per backbone
  immagini_anomale.csv                ogni anomala del TEST: esito per backbone
  immagini_normali_falsi_allarmi.csv  normali classificate anomale da almeno un backbone
  fig_motivi_fn.png, fig_categorie_fp.png
  fig_matrice_anomale.png (<= 200 anomale) oppure fig_backbone_concordi.png
  mosaico_anomale_mancate_da_tutti.png, mosaico_normali_fp_ricorrenti.png
  capitolo3_<dataset>.md     bozza del capitolo con tabelle e figure gia' compilate
                             (pandoc capitolo3_floga.md -o capitolo3_floga.docx)

DESCRITTORI (sui valori delle bande cosi' come sono su disco)
  NBR = (NIR-SWIR2)/(NIR+SWIR2), dNBR = NBR_PRE - NBR_POST (> 0.1: la vegetazione
  e' calata, tipico del bruciato); rapporto_blu = blu_POST / blu_PRE e
  rapporto_nir = NIR_POST / NIR_PRE (blu > 1.3 e NIR > 1.1: nuvole nella POST;
  blu > 1.3 ma NIR no: foschia o fumo; blu < 1/1.3: PRE nuvolosa o ombre nella
  POST); NDWI = (G-NIR)/(G+NIR) (> 0.1: acqua, nella PRE o nella POST);
  NDSI = (G-SWIR1)/(G+SWIR1) (> 0.4: neve); corr_nir = correlazione tra il NIR
  della PRE e quello della POST (< 0.2: le due immagini non si somigliano, es.
  scena diversa o PRE notturna); lum = luminosita' media delle bande ottiche (PRE
  "buia" se < 10% della mediana delle PRE normali); pixel tipo fuoco = test di
  Schroeder senza soglie assolute (SWIR2 > 2.5 NIR, SWIR2 > SWIR1, SWIR2 > 3 volte
  la mediana della scena); pixel senza dati = tutte le bande <= 0 o non finite.
  FP: calcolati sulle patch "calde" (score > soglia immagine, quelle che alzano
  la media). FN: calcolati sui pixel della maschera GT.

CATEGORIE SUGGERITE (vale la prima regola vera; soglie in testa al file)
  FP: GT_non_vuota (label 0 ma maschera con pixel > 0), POST_buia, PRE_buia,
      bordo_senza_dati (PRE o POST), possibile_fuoco_non_in_GT (da 3 pixel tipo fuoco
      fino al 2% dell'immagine, con POST non buia), neve, nuvole_POST,
      foschia_o_fumo_POST, PRE_nuvolosa_o_ombre_POST, acqua, coppia_non_corrispondente,
      cambiamento_tipo_bruciato (dNBR alto: forse un bruciato non in GT),
      scena_intera_diversa (>= 50% delle patch sopra soglia), altro.
  Inoltre, per ogni FP e per un campione casuale di normali (campione_normali.csv),
  le stesse caratteristiche a livello di immagine (flag_*): il capitolo le confronta
  per dire quali sono sovra-rappresentate tra i falsi allarmi.
  FN: visto_ma_diluito (la patch piu' alta dell'immagine contiene fuoco, il fuoco
      sta su meno di meta' delle patch, ma la media resta sotto soglia),
      nuvole_o_senza_dati_sul_fuoco, immagine_in_parte_senza_dati (>= 30%),
      segnale_debole (dNBR basso sul GT), piccolo_non_visto, grande_non_visto.
  Backbone con soglia "degenere" (classificano anomala > 50% delle normali,
  --fpr-max-confronto) restano nelle tabelle ma sono esclusi dal confronto 3.4.
  Servono a smistare: la colonna 'categoria' resta da compilare a mano.

USO (dalla cartella principale del repo; numpy, pandas, scipy, scikit-learn,
matplotlib, tifffile; torch solo per FLOGA, es. conda activate hyperfree):
  python3 segmentazione/report_immagine_floga_activefire.py --dataset floga
  python3 segmentazione/report_immagine_floga_activefire.py --dataset activefire
I percorsi dei risultati sono in segmentazione/combinazioni_capitolo3_<dataset>.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Circle, Patch, Rectangle  # noqa: E402
from scipy.ndimage import center_of_mass, label as cc_label  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score  # noqa: E402

STRUCT8 = np.ones((3, 3), dtype=int)
EPS = 1e-6

# ---- soglie delle categorie suggerite (euristiche, modificabili) ------------
NODATA_IMG_MIN = 0.005      # immagine "con bordo senza dati" se >= 0.5% dei pixel e' senza dati
FP_BORDO_PATCH = 0.5        # FP "bordo" se >= meta' delle patch calde tocca il bordo senza dati...
FP_BORDO_PIX = 0.10         # ...oppure >= 10% dei pixel delle patch calde e' senza dati
RAPPORTO_BLU_NUVOLE = 1.3   # blu POST / blu PRE
RAPPORTO_NIR_NUVOLE = 1.1   # NIR POST / NIR PRE: le nuvole sono chiare anche nel NIR, fumo e foschia no
DNBR_CAMBIAMENTO = 0.10     # dNBR sopra cui c'e' un calo di vegetazione (USGS: 0.10 = bruciato lieve)
NDWI_ACQUA = 0.10
SCENA_INTERA = 0.5          # frazione di patch sopra soglia per "scena intera diversa"
FN_NODATA_GT = 0.2          # frazione dei pixel GT senza dati (o nuvola) per "coperto"
FN_NODATA_IMG = 0.3         # FN "immagine in parte senza dati" se >= 30% dei pixel e' senza dati
FN_DILUITO_MAX = 0.5        # "visto ma diluito" solo se il fuoco occupa <= meta' delle patch
DNBR_DEBOLE = 0.10          # dNBR sul GT sotto cui il segnale e' debole
NDSI_NEVE = 0.4             # NDSI = (G-SWIR1)/(G+SWIR1) sopra cui e' neve
FUOCO_MIN_PX = 3            # FP "possibile fuoco non in GT" se la POST ha >= 3 pixel tipo fuoco
CORR_MIN = 0.2              # correlazione NIR PRE-POST sotto cui la coppia non corrisponde
PRE_BUIA = 0.1              # PRE (o POST) "buia" se la luminosita' < 10% della mediana del campione di normali
FUOCO_MAX_FRAC = 0.02       # oltre il 2% dell'immagine i "pixel tipo fuoco" sono un artefatto (es. POST quasi nera)
FPR_MAX_CONFRONTO = 0.5     # backbone con soglia "degenere" (classifica anomala > 50% delle normali)

FP_CATS = ["GT_non_vuota", "POST_buia", "PRE_buia", "bordo_senza_dati", "possibile_fuoco_non_in_GT", "neve",
           "nuvole_POST", "foschia_o_fumo_POST", "PRE_nuvolosa_o_ombre_POST", "acqua", "coppia_non_corrispondente",
           "cambiamento_tipo_bruciato", "scena_intera_diversa", "altro", "non_descritta"]
# caratteristiche a livello di IMMAGINE, calcolate allo stesso modo per i FP e per un campione casuale di
# normali: dicono se una caratteristica e' sovra-rappresentata tra i falsi allarmi
FLAGS = ["bordo_senza_dati", "POST_buia", "PRE_buia", "nuvole_o_foschia_POST", "PRE_nuvolosa_o_ombre_POST",
         "neve", "acqua", "PRE_POST_scorrelate", "pixel_tipo_fuoco"]
FLAG_TXT = {"bordo_senza_dati": "bordo senza dati (PRE o POST)", "POST_buia": "POST quasi nera",
            "PRE_buia": "PRE quasi nera", "nuvole_o_foschia_POST": "POST piu' chiara nel blu (nuvole/foschia)",
            "PRE_nuvolosa_o_ombre_POST": "PRE piu' chiara nel blu (PRE nuvolosa / ombre)",
            "neve": "neve (NDSI > 0.4)", "acqua": "acqua (NDWI medio > 0.1)",
            "PRE_POST_scorrelate": "PRE e POST scorrelate (corr NIR < 0.2)",
            "pixel_tipo_fuoco": "pixel tipo fuoco nella POST"}
FLAG_SHORT = {"bordo_senza_dati": "bordo", "POST_buia": "POST nera", "PRE_buia": "PRE nera",
              "nuvole_o_foschia_POST": "nuvole/foschia POST", "PRE_nuvolosa_o_ombre_POST": "PRE nuvolosa/ombre",
              "neve": "neve", "acqua": "acqua", "PRE_POST_scorrelate": "PRE-POST scorrelate",
              "pixel_tipo_fuoco": "pixel tipo fuoco"}
FN_CATS = ["visto_ma_diluito", "nuvole_o_senza_dati_sul_fuoco", "immagine_in_parte_senza_dati", "segnale_debole",
           "piccolo_non_visto", "grande_non_visto"]
FP_COL = {"GT_non_vuota": "#8c564b", "bordo_senza_dati": "#7f7f7f", "nuvole_POST": "#9ecae1",
          "foschia_o_fumo_POST": "#c6dbef", "possibile_fuoco_non_in_GT": "#d62728", "PRE_buia": "#252525",
          "POST_buia": "#000000",
          "neve": "#dadaeb", "coppia_non_corrispondente": "#bcbd22",
          "PRE_nuvolosa_o_ombre_POST": "#3182bd", "cambiamento_tipo_bruciato": "#e6550d", "acqua": "#17becf",
          "scena_intera_diversa": "#9467bd", "altro": "#c7c7c7", "non_descritta": "#f0f0f0"}
FN_COL = {"visto_ma_diluito": "#2ca02c", "nuvole_o_senza_dati_sul_fuoco": "#9ecae1",
          "immagine_in_parte_senza_dati": "#7f7f7f",
          "segnale_debole": "#bcbd22", "piccolo_non_visto": "#ff7f0e", "grande_non_visto": "#d62728"}

AF_MASK_DIRS = [
    "/data/datasets/ActiveFire/masks",
    "/data/datasets/ActiveFire/Africa_masks",
    "/data/datasets/ActiveFire/Asia_masks",
    "/data/datasets/ActiveFire/Europe_masks",
    "/data/datasets/ActiveFire/North_America_masks",
    "/data/datasets/ActiveFire/Oceania_masks",
    "/data/datasets/ActiveFire/South_America_masks",
]
# stessa priorita' di patchcore_segmentation_masks.py: la GT e' l'intersection
AF_ANNOTATORS = ["intersection", "voting", "Kumar-Roy", "Murphy", "Schroeder"]

DATASETS = {
    "floga": dict(
        nome="FLOGA", ext=".pt",
        post_dir="/data/datasets/FLOGA/FLOGA_POST", pre_dir="/data/datasets/FLOGA/FLOGA_PRE",
        mask_root="/data/datasets/FLOGA/FLOGA_GT",
        # bande su disco: [B2, B3, B4, B5, B6, B7, B11, B12, B8A]
        bande=dict(blue=0, green=1, red=2, nir=8, swir1=6, swir2=7),
        falso_colore=(7, 6, 8), falso_colore_nome="B12-B11-B8A",
        oggetto="bruciato", aree="aree", area1="area", px_nome="pixel bruciati",
        gt_stile="contorno", piccolo=("frac", 0.05), piccolo_txt="meno del 5% dell'immagine bruciato",
        bins=("frac", [(0.0, 0.01, "<1%"), (0.01, 0.05, "1-5%"), (0.05, 0.20, "5-20%"), (0.20, 1.01, ">=20%")])),
    "activefire": dict(
        nome="ActiveFire", ext=".tif",
        post_dir="/data/datasets/ndepalma/new_split_activefire/ActiveFire_POST",
        pre_dir="/data/datasets/ndepalma/new_split_activefire/ActiveFire_PRE",
        mask_root=None,
        # bande su disco: [B1, B2, B3, B4, B5, B6, B7, B9, (B10, B11 termiche)]
        bande=dict(blue=1, green=2, red=3, nir=4, swir1=5, swir2=6),
        falso_colore=(6, 5, 4), falso_colore_nome="B7-B6-B5",
        oggetto="fuoco", aree="fuochi", area1="fuoco", px_nome="pixel di fuoco",
        gt_stile="cerchi", piccolo=("px", 20), piccolo_txt="meno di 20 pixel di fuoco",
        bins=("px", [(1, 5, "1-4 px"), (5, 20, "5-19 px"), (20, 100, "20-99 px"), (100, 10 ** 9, ">=100 px")])),
}


# ---------------------------------------------------------------------------
# utilita'
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def fin(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and np.isfinite(x)


def fmt(x, nd=None):
    """nd=None: formato dei CSV (interi senza decimali, altrimenti 6 cifre significative);
    nd=k: k decimali fissi (titoli delle figure)."""
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return ""
        v = float(x)
        v = 0.0 if abs(v) < 1e-9 else v
        if nd is not None:
            return f"{v:.{nd}f}"
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    if isinstance(x, (np.integer,)):
        return str(int(x))
    if isinstance(x, (np.bool_, bool)):
        return str(bool(x))
    return str(x)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def safe_auc(y, s) -> float:
    y = np.asarray(y); s = np.asarray(s)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def stem_of(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


def scena_breve(key: str, dataset: str) -> str:
    """ActiveFire: LC08_L1TP_026024_20200811_20200812_01_RT_p00692 -> 026024_20200811_p00692."""
    if dataset == "activefire":
        p = key.split("_")
        if len(p) >= 8 and p[0].startswith("LC"):
            return f"{p[2]}_{p[3]}_{p[-1]}"
    return key


def cell_ids(h: int, w: int, g: int) -> np.ndarray:
    """Indice di cella (row-major) di ogni pixel per una griglia g x g (stesso mapping
    di pixel_level_metrics.patch_fire_counts)."""
    rows = np.minimum((np.arange(h) * g) // h, g - 1)
    cols = np.minimum((np.arange(w) * g) // w, g - 1)
    return rows[:, None] * g + cols[None, :]


def cell_box(i: int, j: int, g: int, h: int, w: int):
    return (i * h) // g, ((i + 1) * h) // g, (j * w) // g, ((j + 1) * w) // g


def resize_nearest(a: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """(H,W) o (C,H,W) -> stessa cosa a dimensione hw, nearest."""
    h, w = a.shape[-2:]
    if (h, w) == tuple(hw):
        return a
    r = np.minimum((np.arange(hw[0]) * h) // hw[0], h - 1)
    c = np.minimum((np.arange(hw[1]) * w) // hw[1], w - 1)
    return a[..., r[:, None], c[None, :]]


# ---------------------------------------------------------------------------
# lettura immagini e maschere
# ---------------------------------------------------------------------------
def _torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch vecchio senza weights_only
        return torch.load(path, map_location="cpu")


def _as_numpy(obj) -> np.ndarray:
    if isinstance(obj, dict):
        for k in ("image", "img", "data", "S2", "s2", "x", "input", "mask", "label"):
            if k in obj:
                obj = obj[k]
                break
        else:
            vals = [v for v in obj.values() if hasattr(v, "shape")]
            if not vals:
                raise ValueError("dict senza array")
            obj = vals[0]
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().float().numpy()
    return np.asarray(obj, dtype=np.float32)


def to_chw(a: np.ndarray) -> np.ndarray:
    a = np.squeeze(np.asarray(a, dtype=np.float32))
    if a.ndim == 2:
        a = a[None]
    if a.ndim == 4:
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"shape inattesa {a.shape}")
    if a.shape[0] > a.shape[-1]:          # HWC -> CHW (stessa regola di generate_activefire_rgb.py)
        a = np.moveaxis(a, -1, 0)
    return np.ascontiguousarray(a)


def to_2d(a: np.ndarray) -> np.ndarray | None:
    a = np.squeeze(np.asarray(a, dtype=np.float32))
    if a.ndim == 3:
        a = a[0] if a.shape[0] <= 4 else a[..., 0]
    return a if a.ndim == 2 else None


def nodata_of(img: np.ndarray) -> np.ndarray:
    return (~np.isfinite(img) | (img <= 0)).all(axis=0)


class Data:
    """Immagini, maschere e descrittori con cache (le immagini NON restano in memoria)."""

    def __init__(self, dataset: str, cfg: dict, post_dir: str, pre_dir: str, mask_root: str | None,
                 use_pre: bool = True, af_mask_dirs: list[str] | None = None):
        self.ds, self.cfg = dataset, cfg
        self.af_mask_dirs = af_mask_dirs or AF_MASK_DIRS
        self.post_dir, self.pre_dir = Path(post_dir), Path(pre_dir)
        self.mask_root = Path(mask_root) if mask_root else None
        self.use_pre = use_pre
        self._minfo: dict = {}
        self._counts: dict = {}
        self._desc: dict = {}
        self._af_idx = None
        self._warned = Counter()

    def warn_once(self, tag: str, msg: str, n: int = 3) -> None:
        self._warned[tag] += 1
        if self._warned[tag] <= n:
            log(f"[WARN] {msg}")

    # -------- immagini
    def img_path(self, base: str, which: str) -> Path | None:
        d = self.post_dir if which == "post" else self.pre_dir
        for p in (d / f"{base}_{which}{self.cfg['ext']}", d / f"{base}{self.cfg['ext']}"):
            if p.is_file():
                return p
        return None

    def load_image(self, base: str, which: str) -> np.ndarray | None:
        p = self.img_path(base, which)
        if p is None:
            self.warn_once(f"noimg_{which}", f"immagine {which.upper()} non trovata per {base} "
                                             f"(cercata in {self.post_dir if which == 'post' else self.pre_dir})")
            return None
        try:
            if self.cfg["ext"] == ".pt":
                return to_chw(_as_numpy(_torch_load(p)))
            import tifffile
            return to_chw(tifffile.imread(p))
        except Exception as e:  # noqa: BLE001
            self.warn_once(f"errimg_{which}", f"{p}: errore di lettura ({e})")
            return None

    # -------- maschere
    def _af_index(self) -> dict:
        if self._af_idx is None:
            idx = {}
            for d in self.af_mask_dirs:
                if os.path.isdir(d):
                    for fn in os.listdir(d):
                        if fn.endswith(".tif"):
                            idx.setdefault(fn[:-4], os.path.join(d, fn))
            self._af_idx = idx
            log(f"[INFO] ActiveFire: indicizzate {len(idx)} maschere .tif")
        return self._af_idx

    def mask_raw(self, base: str) -> np.ndarray | None:
        try:
            if self.ds == "floga":
                p = self.mask_root / f"{base}_mask.pt"
                return to_2d(_as_numpy(_torch_load(p))) if p.is_file() else None
            idx = self._af_index()
            head, sep, tail = base.rpartition("_p")
            if not sep:
                return None
            import tifffile
            for ann in AF_ANNOTATORS:
                p = idx.get(f"{head}_{ann}_p{tail}")
                if p:
                    return to_2d(tifffile.imread(p))
        except Exception as e:  # noqa: BLE001
            self.warn_once("errmask", f"{base}: errore leggendo la maschera ({e})")
        return None

    def mask_info(self, base: str) -> dict | None:
        """{'px','n_comp','shape','bits','px_gt1','valori'} (fuoco = valore > 0, come negli
        altri script) oppure None se la maschera non c'e'."""
        if base not in self._minfo:
            m = self.mask_raw(base)
            if m is None:
                self._minfo[base] = None
            else:
                b = np.nan_to_num(m) > 0
                vals = np.unique(np.nan_to_num(m))
                self._minfo[base] = {
                    "px": int(b.sum()), "n_comp": int(cc_label(b, structure=STRUCT8)[1]) if b.any() else 0,
                    "shape": b.shape, "bits": np.packbits(b.ravel()),
                    "px_gt1": int((np.nan_to_num(m) > 1.5).sum()),
                    "valori": ";".join(f"{v:g}" for v in vals[:8]) + (";..." if vals.size > 8 else "")}
        return self._minfo[base]

    def mask(self, base: str) -> np.ndarray | None:
        mi = self.mask_info(base)
        if mi is None:
            return None
        h, w = mi["shape"]
        return np.unpackbits(mi["bits"], count=h * w).reshape(h, w).astype(bool)

    def counts(self, base: str, g: int) -> np.ndarray | None:
        if (base, g) not in self._counts:
            m = self.mask(base)
            if m is None:
                self._counts[(base, g)] = None
            else:
                cid = cell_ids(*m.shape, g).ravel()
                self._counts[(base, g)] = np.bincount(cid, weights=m.ravel(), minlength=g * g
                                                      ).reshape(g, g).astype(np.int64)
        return self._counts[(base, g)]

    # -------- descrittori
    def describe(self, base: str, grids: list[int], want_mask: bool) -> dict:
        if base in self._desc:
            return self._desc[base]
        post = self.load_image(base, "post")
        if post is None:
            self._desc[base] = {"ok": False}
            return self._desc[base]
        pre = self.load_image(base, "pre") if self.use_pre else None
        h, w = post.shape[1:]
        if pre is not None and pre.shape[1:] != (h, w):
            pre = resize_nearest(pre, (h, w))
        b = self.cfg["bande"]
        nb = post.shape[0]

        def band(img, k):
            return img[b[k]].astype(np.float64) if (img is not None and img.shape[0] > b[k]) else None

        def ratio_idx(a, c):
            if a is None or c is None:
                return None
            den = a + c
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(np.abs(den) > EPS, (a - c) / den, np.nan)

        nd_post = nodata_of(post)
        nd_pre = nodata_of(pre) if pre is not None else np.ones((h, w), bool)
        nd_pre_reale = nodata_of(pre) if pre is not None else np.zeros((h, w), bool)
        vboth = ~nd_post & ~nd_pre
        nbr_post = ratio_idx(band(post, "nir"), band(post, "swir2"))
        nbr_pre = ratio_idx(band(pre, "nir"), band(pre, "swir2"))
        ndwi = ratio_idx(band(post, "green"), band(post, "nir"))
        bl_post, bl_pre = band(post, "blue"), band(pre, "blue")
        nir_post, nir_pre = band(post, "nir"), band(pre, "nir")

        maps = {}
        if nbr_post is not None and nbr_pre is not None:
            ok = vboth & np.isfinite(nbr_post) & np.isfinite(nbr_pre)
            maps["dnbr"] = (np.where(ok, nbr_pre - nbr_post, 0.0), ok)
        if bl_post is not None and bl_pre is not None:
            ok = vboth & np.isfinite(bl_post) & np.isfinite(bl_pre)
            maps["blu_post"] = (np.where(ok, bl_post, 0.0), ok)
            maps["blu_pre"] = (np.where(ok, bl_pre, 0.0), ok)
        if nir_post is not None and nir_pre is not None:
            ok = vboth & np.isfinite(nir_post) & np.isfinite(nir_pre)
            maps["nir_post"] = (np.where(ok, nir_post, 0.0), ok)
            maps["nir_pre"] = (np.where(ok, nir_pre, 0.0), ok)
        if ndwi is not None:
            ok = ~nd_post & np.isfinite(ndwi)
            maps["ndwi"] = (np.where(ok, ndwi, 0.0), ok)
        ones = np.ones((h, w), bool)
        maps["nd_pre"] = (nd_pre_reale.astype(np.float64), ones)
        for k, arr, nd_ in (("ndwi_pre", ratio_idx(band(pre, "green"), band(pre, "nir")), nd_pre),
                            ("ndsi_post", ratio_idx(band(post, "green"), band(post, "swir1")), nd_post),
                            ("ndsi_pre", ratio_idx(band(pre, "green"), band(pre, "swir1")), nd_pre)):
            if arr is not None:
                ok = ~nd_ & np.isfinite(arr)
                maps[k] = (np.where(ok, arr, 0.0), ok)
        # pixel "tipo fuoco" nella POST: test di Schroeder senza soglie assolute
        # (SWIR2 > 2.5 NIR, SWIR2 > SWIR1, SWIR2 > 3 x mediana della scena)
        s7, s6, s5 = band(post, "swir2"), band(post, "swir1"), band(post, "nir")
        if s7 is not None and s6 is not None and s5 is not None and (~nd_post).any():
            med7 = float(np.median(s7[~nd_post]))
            with np.errstate(invalid="ignore"):
                fz = ~nd_post & (s5 > 0) & (s7 > 2.5 * s5) & (s7 > s6) & (s7 > 3 * med7)
            maps["fuoco"] = (fz.astype(np.float64), ones)
        opt = [k for k in ("blue", "green", "red", "nir", "swir1", "swir2") if b[k] < nb]

        def stats_from_sums(s: dict) -> dict:
            out = {"frac_nodata": s["nd"] / s["area"] if s["area"] else float("nan")}
            out["dnbr"] = s["dnbr"] / s["n_dnbr"] if s.get("n_dnbr") else float("nan")
            out["rapporto_blu"] = (s["blu_post"] / s["blu_pre"]
                                   if s.get("n_blu_post") and s.get("blu_pre", 0) > 0 else float("nan"))
            out["rapporto_nir"] = (s["nir_post"] / s["nir_pre"]
                                   if s.get("n_nir_post") and s.get("nir_pre", 0) > 0 else float("nan"))
            out["ndwi"] = s["ndwi"] / s["n_ndwi"] if s.get("n_ndwi") else float("nan")
            for k in ("ndwi_pre", "ndsi_post", "ndsi_pre"):
                out[k] = s[k] / s[f"n_{k}"] if s.get(f"n_{k}") else float("nan")
            out["frac_nodata_pre"] = s["nd_pre"] / s["area"] if s["area"] else float("nan")
            out["pixel_tipo_fuoco"] = s.get("fuoco", float("nan"))
            return out

        def sums_over(sel: np.ndarray) -> dict:
            s = {"area": int(sel.sum()), "nd": int((nd_post & sel).sum())}
            for k, (v, ok) in maps.items():
                o = ok & sel
                s[k] = float(v[o].sum()); s[f"n_{k}"] = int(o.sum())
            return s

        d = {"ok": True, "shape": (h, w), "area": h * w, "n_bande": nb, "pre_trovata": pre is not None,
             "frac_nodata_img": float(nd_post.mean())}
        d.update({f"{k}_img": v for k, v in stats_from_sums(sums_over(np.ones((h, w), bool))).items()
                  if k != "frac_nodata"})
        # luminosita' media (bande ottiche) e correlazione NIR tra PRE e POST
        lum = lambda img, v: (float(np.mean([img[b[k]][v].mean() for k in opt]))  # noqa: E731
                              if (img is not None and opt and v.any()) else float("nan"))
        d["lum_post_img"] = lum(post, ~nd_post)
        d["lum_pre_img"] = lum(pre, ~nd_pre) if pre is not None else float("nan")
        d["corr_nir_img"] = float("nan")
        if nir_post is not None and nir_pre is not None and vboth.sum() > 100:
            a_, c_ = nir_post[vboth], nir_pre[vboth]
            if a_.std() > 0 and c_.std() > 0:
                d["corr_nir_img"] = float(np.corrcoef(a_, c_)[0, 1])
        # regione GT (se c'e' la maschera)
        if want_mask:
            m = self.mask(base)
            mi = self.mask_info(base)
            d["mask_px"] = mi["px"] if mi else None
            d["mask_px_gt1"] = mi["px_gt1"] if mi else None
            d["mask_valori"] = mi["valori"] if mi else ""
            if m is not None and m.any():
                if m.shape != (h, w):
                    m = resize_nearest(m, (h, w))
                st = stats_from_sums(sums_over(m))
                d.update({f"{k}_gt": v for k, v in st.items()})
        # aggregati per cella, per ogni griglia
        d["celle"] = {}
        for g in grids:
            cid = cell_ids(h, w, g).ravel()
            agg = {"area": np.bincount(cid, minlength=g * g),
                   "nd": np.bincount(cid, weights=nd_post.ravel(), minlength=g * g)}
            for k, (v, ok) in maps.items():
                agg[k] = np.bincount(cid, weights=v.ravel(), minlength=g * g)
                agg[f"n_{k}"] = np.bincount(cid, weights=ok.ravel(), minlength=g * g)
            d["celle"][g] = {k: a.reshape(g, g) for k, a in agg.items()}
        d["_stats"] = stats_from_sums
        self._desc[base] = d
        return d

    def region(self, base: str, g: int, sel: np.ndarray) -> dict:
        """Descrittori sulle celle sel (g x g bool) della griglia g."""
        d = self._desc.get(base)
        if not d or not d.get("ok") or g not in d["celle"]:
            return {}
        c = d["celle"][g]
        s = {k: float(a[sel].sum()) for k, a in c.items()}
        s["area"] = int(c["area"][sel].sum())
        out = d["_stats"](s)
        out["patch_con_bordo"] = int(((c["nd"] > 0) & sel).sum())
        return out

    def cell_nodata(self, base: str, g: int) -> np.ndarray | None:
        d = self._desc.get(base)
        if not d or not d.get("ok") or g not in d["celle"]:
            return None
        return d["celle"][g]["nd"] > 0

    # -------- miniature per i mosaici (falso colore, stessa scala per PRE e POST)
    def thumbs(self, base: str, max_side: int = 256):
        post = self.load_image(base, "post")
        pre = self.load_image(base, "pre") if self.use_pre else None
        if post is None:
            return None, None
        fc = self.cfg["falso_colore"]
        if post.shape[0] <= max(fc):
            fc = (0, 0, 0) if post.shape[0] < 3 else (2, 1, 0)
        h, w = post.shape[1:]
        if pre is not None and pre.shape[1:] != (h, w):
            pre = resize_nearest(pre, (h, w))
        st = max(1, int(math.ceil(max(h, w) / max_side)))
        imgs = [x[:, ::st, ::st] for x in (pre, post) if x is not None]
        both = np.concatenate([np.stack([x[c] for c in fc], -1).reshape(-1, 3) for x in imgs])
        ok = ~(~np.isfinite(both) | (both <= 0)).all(axis=1)
        ref = both[ok] if ok.any() else both
        lo = np.nanpercentile(ref, 2, axis=0); hi = np.nanpercentile(ref, 98, axis=0)

        def rgb(x):
            if x is None:
                return None
            x = x[:, ::st, ::st]
            a = np.stack([x[c] for c in fc], -1)
            out = np.clip((a - lo) / np.maximum(hi - lo, 1e-8), 0, 1)
            out[nodata_of(x)] = 0
            return np.nan_to_num(out)
        return rgb(pre), rgb(post)


# ---------------------------------------------------------------------------
# lettura dei risultati PatchCore
# ---------------------------------------------------------------------------
def read_patch_grids(pcsv: Path):
    """0.1_patches.csv -> (array (n_img, g, g), {base: riga}, g). Solo le "_post"."""
    cols = list(pd.read_csv(pcsv, nrows=0).columns)

    def pick(c):
        return next((x for x in c if x in cols), None)
    ci, cx, cs = (pick(["image_name", "image", "filename", "name"]),
                  pick(["patch_index", "patch_id", "index", "idx"]),
                  pick(["patch_score", "score", "anomaly_score", "value"]))
    if not (ci and cx and cs):
        raise ValueError(f"colonne non riconosciute in {pcsv}: {cols}")
    df = pd.read_csv(pcsv, usecols=[ci, cx, cs], dtype={ci: str, cx: np.int64, cs: np.float64})
    codes, uniq = pd.factorize(df[ci])
    stems = [stem_of(u) for u in uniq]
    is_post = np.array([s.lower().endswith("_post") for s in stems], dtype=bool)
    n_per = np.bincount(codes, minlength=len(uniq))
    if not is_post.any():
        raise ValueError(f"nessuna immagine _post in {pcsv}")
    n_mode = Counter(n_per[is_post].tolist()).most_common(1)[0][0]
    g = int(round(math.sqrt(n_mode)))
    if g * g != n_mode:
        raise ValueError(f"{pcsv}: {n_mode} patch per immagine, griglia non quadrata")
    ok_u = is_post & (n_per == n_mode)
    if (is_post & ~ok_u).any():
        log(f"[WARN] {pcsv.name}: {int((is_post & ~ok_u).sum())} immagini con numero di patch diverso "
            f"da {n_mode}: escluse dalle analisi per patch.")
    sel = ok_u[codes]
    c2 = codes[sel]; i2 = df[cx].to_numpy()[sel]; s2 = df[cs].to_numpy()[sel]
    order = np.lexsort((i2, c2))
    c2, i2, s2 = c2[order], i2[order], s2[order]
    I = i2.reshape(-1, n_mode)
    if not (I == np.arange(n_mode)[None, :]).all():
        raise ValueError(f"{pcsv}: patch_index non e' 0..{n_mode - 1} per ogni immagine (duplicati?)")
    cb = c2.reshape(-1, n_mode)[:, 0]
    grids = s2.reshape(-1, g, g)
    row_of = {stems[c][:-5]: k for k, c in enumerate(cb)}
    return grids, row_of, g


def read_image_scores(icsv: Path) -> pd.DataFrame:
    df = pd.read_csv(icsv)
    sc = "anomaly_score" if "anomaly_score" in df.columns else ("score" if "score" in df.columns else None)
    if sc is None or "label" not in df.columns or "image_name" not in df.columns:
        raise ValueError(f"{icsv}: servono le colonne image_name, anomaly_score, label ({list(df.columns)})")
    st = df["image_name"].astype(str).map(stem_of)
    keep = st.str.lower().str.endswith("_post")
    out = pd.DataFrame({"base": st[keep].str[:-5].to_numpy(),
                        "score": df.loc[keep, sc].astype(float).to_numpy(),
                        "label": df.loc[keep, "label"].astype(int).to_numpy()})
    if out["base"].duplicated().any():
        log(f"[WARN] {icsv.name}: {int(out['base'].duplicated().sum())} immagini duplicate, tengo la prima.")
        out = out.drop_duplicates("base")
    return out.reset_index(drop=True)


def threshold_like_image_level_metrics(labels: np.ndarray, scores: np.ndarray) -> float:
    """Identico a patchcore/image_level_metrics.py, strategy='f1'."""
    prec, rec, thr = precision_recall_curve(labels, scores)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    return float(thr[min(int(np.argmax(f1s)), len(thr) - 1)])


# ---------------------------------------------------------------------------
# FASE A: un backbone -> esiti a livello immagine
# ---------------------------------------------------------------------------
def load_backbone(name: str, rdir: Path, args, data: Data, soglie: dict) -> dict | None:
    icsv, pcsv = rdir / f"{args.ratio}.csv", rdir / f"{args.ratio}_patches.csv"
    if not icsv.is_file():
        log(f"[SKIP] {name}: manca {icsv}")
        return None
    t0 = time.time()
    df = read_image_scores(icsv)
    grids, row_of, g = None, {}, None
    if pcsv.is_file():
        grids, row_of, g = read_patch_grids(pcsv)
    else:
        log(f"[WARN] {name}: manca {pcsv}: niente analisi per patch (rank, patch calde).")
    n_an, n_no = int((df.label == 1).sum()), int((df.label == 0).sum())
    log(f"[INFO] {name}: {len(df)} POST nel TEST ({n_an} anomale, {n_no} normali), "
        + (f"griglia {g}x{g} ({len(row_of)} immagini con patch)" if g else "senza score delle patch")
        + f" [{time.time() - t0:.0f} s]")
    if n_an == 0 or n_no == 0:
        log(f"[SKIP] {name}: nel TEST mancano le {'anomale' if n_an == 0 else 'normali'}: a livello immagine "
            f"non c'e' niente da confrontare.")
        return None

    # orientamento della griglia (righe/colonne), come gli altri script: confronto con la GT
    orient, a_n, a_t = "normal", float("nan"), float("nan")
    if grids is not None:
        s_n, s_t, yy = [], [], []
        for b in df.base[df.label == 1]:
            k = row_of.get(b)
            c = data.counts(b, g)
            if k is None or c is None:
                continue
            y = (c > 0).ravel()
            if y.all() or not y.any():
                continue
            s_n.append(grids[k].ravel()); s_t.append(grids[k].T.ravel()); yy.append(y)
        if yy:
            y = np.concatenate(yy)
            a_n, a_t = safe_auc(y, np.concatenate(s_n)), safe_auc(y, np.concatenate(s_t))
            want = args.orientamento
            if want == "transpose" or (want == "auto" and np.nan_to_num(a_t) > np.nan_to_num(a_n) + 0.01):
                orient = "transpose"
                grids = np.ascontiguousarray(grids.transpose(0, 2, 1))
        log(f"[INFO] {name}: AUROC patch (immagini anomale) normale={a_n:.4f} trasposta={a_t:.4f} "
            f"-> orientamento {orient}")

    # soglia e esiti
    y, s = df.label.to_numpy(), df.score.to_numpy()
    if name in soglie:
        thr, src = float(soglie[name]), "--soglie-csv"
    else:
        thr, src = threshold_like_image_level_metrics(y, s), "argmax F1 sul TEST (image_level_metrics.py)"
    pred = s > thr
    esito = np.where(y == 1, np.where(pred, "TP", "FN"), np.where(pred, "FP", "TN"))
    df["esito"] = esito
    df["score_su_soglia"] = s / thr if thr else np.nan
    tp, fn = int((esito == "TP").sum()), int((esito == "FN").sum())
    fp, tn = int((esito == "FP").sum()), int((esito == "TN").sum())
    p, r, f1 = prf(tp, fp, fn)

    # per patch: massimo, patch sopra soglia, rank della prima patch con fuoco
    n = len(df)
    df["grid_row"] = [row_of.get(b, -1) for b in df.base]
    hasg = df.grid_row.to_numpy() >= 0
    smax = np.full(n, np.nan); nsop = np.full(n, np.nan)
    if grids is not None and hasg.any():
        G = grids[df.grid_row.to_numpy()[hasg]]
        smax[hasg] = G.max(axis=(1, 2))
        nsop[hasg] = (G > thr).sum(axis=(1, 2))
    df["score_max_patch"] = smax
    df["patch_sopra_soglia"] = nsop
    cols = {k: np.full(n, np.nan) for k in ("pixel_fuoco", "n_aree", "frac_fuoco", "patch_con_fuoco",
                                             "patch_fuoco_sopra_soglia", "rank_prima_patch_fuoco",
                                             "score_max_patch_fuoco")}
    for i in np.flatnonzero(y == 1):
        b = df.base.iat[i]
        mi = data.mask_info(b)
        if mi is None:
            continue
        cols["pixel_fuoco"][i] = mi["px"]; cols["n_aree"][i] = mi["n_comp"]
        cols["frac_fuoco"][i] = mi["px"] / (mi["shape"][0] * mi["shape"][1])
        k = df.grid_row.iat[i]
        c = data.counts(b, g) if g else None
        if k >= 0 and c is not None and (c > 0).any():
            G = grids[k]; fz = c > 0
            mf = float(G[fz].max())
            cols["patch_con_fuoco"][i] = int(fz.sum())
            cols["patch_fuoco_sopra_soglia"][i] = int((G[fz] > thr).sum())
            cols["rank_prima_patch_fuoco"][i] = int(1 + np.sum(G > mf))
            cols["score_max_patch_fuoco"][i] = mf
    for k, v in cols.items():
        df[k] = v
    n_nomask = int(np.isnan(df.pixel_fuoco[df.label == 1]).sum())
    if n_nomask:
        log(f"[WARN] {name}: {n_nomask} anomale (label 1) senza maschera GT leggibile.")
    n_vuote = int((df.pixel_fuoco[df.label == 1] == 0).sum())
    if n_vuote:
        log(f"[WARN] {name}: {n_vuote} anomale (label 1) con maschera GT vuota.")
    res = {"name": name, "rdir": str(rdir), "df": df, "grids": grids, "g": g, "thr": thr, "thr_src": src,
           "orient": orient, "auroc_patch_normale": a_n, "auroc_patch_trasposta": a_t,
           "auroc": safe_auc(y, s),
           "auroc_score_max": safe_auc(y[hasg], smax[hasg]) if hasg.any() else float("nan"),
           "tp": tp, "fn": fn, "fp": fp, "tn": tn, "precision": p, "recall": r, "f1": f1,
           "accuracy": (tp + tn) / max(n, 1), "n_anomale": n_an, "n_normali": n_no}
    log(f"[INFO] {name}: AUROC={res['auroc']:.4f} | soglia={thr:.6g} ({src}) | TP={tp} FN={fn} FP={fp} TN={tn} "
        f"| P={p:.3f} R={r:.3f} F1={f1:.4f}")
    return res


# ---------------------------------------------------------------------------
# FASE C: motivi / categorie
# ---------------------------------------------------------------------------
def is_small(cfg: dict, px, frac) -> bool:
    kind, v = cfg["piccolo"]
    x = px if kind == "px" else frac
    return fin(x) and x < v


def size_class(cfg: dict, px, frac) -> str:
    kind, bins = cfg["bins"]
    x = px if kind == "px" else frac
    if not fin(x) or (kind == "px" and x <= 0):
        return ""
    for lo, hi, lab in bins:
        if lo <= x < hi:
            return lab
    return ""


def fn_reason(row: dict, cfg: dict) -> str:
    if row.get("fn_visto_ma_diluito"):
        return "visto_ma_diluito"
    nd, rb, rn = row.get("frac_nodata_gt"), row.get("rapporto_blu_gt"), row.get("rapporto_nir_gt")
    if (fin(nd) and nd >= FN_NODATA_GT) or (fin(rb) and rb >= RAPPORTO_BLU_NUVOLE
                                             and fin(rn) and rn >= RAPPORTO_NIR_NUVOLE):
        return "nuvole_o_senza_dati_sul_fuoco"
    if fin(row.get("frac_nodata_img")) and row["frac_nodata_img"] >= FN_NODATA_IMG:
        return "immagine_in_parte_senza_dati"
    if fin(row.get("dnbr_gt")) and row["dnbr_gt"] < DNBR_DEBOLE:
        return "segnale_debole"
    return "piccolo_non_visto" if is_small(cfg, row.get("pixel_fuoco"), row.get("frac_fuoco")) else "grande_non_visto"


def image_flags(d: dict, ref: dict) -> dict:
    """Caratteristiche a livello di immagine (True/False, None se non calcolabile) da un dict di
    descrittori di Data.describe. Servono a confrontare i FP con un campione casuale di normali."""
    def g(k):
        v = d.get(k)
        return v if fin(v) else None
    mp, mq = ref.get("lum_pre_mediana"), ref.get("lum_post_mediana")
    lp, lq = g("lum_pre_img"), g("lum_post_img")
    rb = g("rapporto_blu_img")
    nd_pre, nd_post = g("frac_nodata_pre_img"), g("frac_nodata_img")
    ndsi = [x for x in (g("ndsi_post_img"), g("ndsi_pre_img")) if x is not None]
    ndwi = [x for x in (g("ndwi_img"), g("ndwi_pre_img")) if x is not None]
    nf, area = g("pixel_tipo_fuoco_img"), g("area")
    post_ok = lq is not None and fin(mq) and lq >= 0.3 * mq
    out = {
        "bordo_senza_dati": (None if nd_post is None else
                             bool(nd_post >= NODATA_IMG_MIN or (nd_pre is not None and nd_pre >= NODATA_IMG_MIN))),
        "POST_buia": None if (lq is None or not fin(mq)) else bool(lq < PRE_BUIA * mq),
        "PRE_buia": None if (lp is None or not fin(mp)) else bool(lp < PRE_BUIA * mp),
        "nuvole_o_foschia_POST": None if rb is None else bool(rb >= RAPPORTO_BLU_NUVOLE),
        "PRE_nuvolosa_o_ombre_POST": None if rb is None else bool(rb <= 1 / RAPPORTO_BLU_NUVOLE),
        "neve": None if not ndsi else bool(max(ndsi) >= NDSI_NEVE),
        "acqua": None if not ndwi else bool(max(ndwi) >= NDWI_ACQUA),
        "PRE_POST_scorrelate": None if g("corr_nir_img") is None else bool(d["corr_nir_img"] < CORR_MIN),
        "pixel_tipo_fuoco": (None if (nf is None or area is None) else
                             bool(post_ok and FUOCO_MIN_PX <= nf <= FUOCO_MAX_FRAC * area)),
    }
    return out


def flag_rates(flag_list: list[dict]) -> dict:
    out = {}
    for k in FLAGS:
        v = [f[k] for f in flag_list if f.get(k) is not None]
        out[k] = float(np.mean(v)) if v else float("nan")
    return out


def fp_category(row: dict, ref: dict | None = None) -> str:
    """Categoria suggerita di un falso positivo (vale la prima regola vera).
    *_calde = descrittori sulle patch con score sopra la soglia immagine; flag_* = image_flags."""
    if not row.get("descritta"):
        return "non_descritta"
    if fin(row.get("mask_px")) and row["mask_px"] > 0:
        return "GT_non_vuota"
    if row.get("flag_POST_buia"):
        return "POST_buia"
    if row.get("flag_PRE_buia"):
        return "PRE_buia"
    npat = row.get("patch_sopra_soglia")
    if (fin(npat) and npat > 0 and fin(row.get("patch_calde_con_bordo"))
            and row["patch_calde_con_bordo"] / npat >= FP_BORDO_PATCH) or \
            (fin(row.get("frac_nodata_calde")) and row["frac_nodata_calde"] >= FP_BORDO_PIX) or \
            (fin(row.get("frac_nodata_pre_calde")) and row["frac_nodata_pre_calde"] >= FP_BORDO_PIX):
        return "bordo_senza_dati"
    if row.get("flag_pixel_tipo_fuoco"):
        return "possibile_fuoco_non_in_GT"
    if max(np.nan_to_num(row.get("ndsi_post_calde", np.nan), nan=-9),
           np.nan_to_num(row.get("ndsi_pre_calde", np.nan), nan=-9)) >= NDSI_NEVE:
        return "neve"
    rb, rn = row.get("rapporto_blu_calde"), row.get("rapporto_nir_calde")
    if fin(rb) and rb >= RAPPORTO_BLU_NUVOLE:
        return "nuvole_POST" if (fin(rn) and rn >= RAPPORTO_NIR_NUVOLE) else "foschia_o_fumo_POST"
    if fin(rb) and rb <= 1 / RAPPORTO_BLU_NUVOLE:
        return "PRE_nuvolosa_o_ombre_POST"
    if max(np.nan_to_num(row.get("ndwi_calde", np.nan), nan=-9),
           np.nan_to_num(row.get("ndwi_pre_calde", np.nan), nan=-9)) >= NDWI_ACQUA:
        return "acqua"
    if fin(row.get("corr_nir_img")) and row["corr_nir_img"] < CORR_MIN:
        return "coppia_non_corrispondente"
    if fin(row.get("dnbr_calde")) and row["dnbr_calde"] >= DNBR_CAMBIAMENTO:
        return "cambiamento_tipo_bruciato"
    if fin(row.get("frac_patch_sopra_soglia")) and row["frac_patch_sopra_soglia"] >= SCENA_INTERA:
        return "scena_intera_diversa"
    return "altro"


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def draw_gt(ax, mask: np.ndarray | None, shape, stile: str, color="cyan", lw=0.8, ls="-"):
    if mask is None or not mask.any():
        return
    m = resize_nearest(mask, shape) if mask.shape != tuple(shape) else mask
    if stile == "contorno" or m.sum() > 0.02 * m.size:
        ax.contour(m.astype(float), levels=[0.5], colors=color, linewidths=lw, linestyles=ls)
    else:
        lab, n = cc_label(m, structure=STRUCT8)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            r0 = max(shape) / 256.0
            for (cy, cx), sz in zip(center_of_mass(m, lab, range(1, n + 1)), sizes):
                ax.add_patch(Circle((cx, cy), r0 * max(6.0, np.sqrt(sz) + 5), fill=False, ec=color, lw=lw, ls=ls))
    ax.set_xlim(-0.5, shape[1] - 0.5); ax.set_ylim(shape[0] - 0.5, -0.5)


def draw_boxes(ax, hot: np.ndarray | None, shape, color="#ff3030", lw=0.8):
    if hot is None:
        return
    g = hot.shape[0]
    h, w = shape
    for (i, j), v in np.ndenumerate(hot):
        if v:
            y0, y1, x0, x1 = cell_box(i, j, g, h, w)
            ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec=color, lw=lw))


def mosaic_pairs(path: Path, items: list[dict], data: Data, cfg: dict, title: str, ncols: int = 4) -> bool:
    """items: dict(base, titolo, hot (g x g bool) o None). Ogni elemento = PRE | POST."""
    if not items:
        return False
    ncols = max(1, min(ncols, len(items)))
    nrows = int(math.ceil(len(items) / ncols))
    fh = nrows * 1.95 + 1.35
    fig, axs = plt.subplots(nrows, 2 * ncols, figsize=(2 * ncols * 1.55, fh), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, it in enumerate(items):
        r, c = divmod(k, ncols)
        a_pre, a_post = axs[r, 2 * c], axs[r, 2 * c + 1]
        pre, post = data.thumbs(it["base"])
        if post is None:
            a_post.text(0.5, 0.5, "POST\nnon trovata", ha="center", va="center", fontsize=6)
            a_pre.set_title(it["titolo"], fontsize=5.6, loc="left")
            continue
        sh = post.shape[:2]
        m = data.mask(it["base"])
        for ax, im, nm in ((a_pre, pre, "PRE"), (a_post, post, "POST")):
            ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
            if im is None:
                ax.imshow(np.full((*sh, 3), 0.85)); ax.text(sh[1] / 2, sh[0] / 2, "PRE\nnon trovata",
                                                            ha="center", va="center", fontsize=6)
            else:
                ax.imshow(im, interpolation="nearest")
            ax.text(3, 3, nm, color="white", fontsize=5.5, va="top", ha="left",
                    bbox=dict(fc="black", ec="none", pad=0.6, alpha=0.6))
            draw_gt(ax, m, sh, cfg["gt_stile"], lw=0.7 if nm == "POST" else 0.5, ls="-" if nm == "POST" else "--")
            draw_boxes(ax, it.get("hot"), sh, lw=0.7 if nm == "POST" else 0.45)
        a_pre.set_title(it["titolo"], fontsize=5.6, loc="left")
    handles = [Patch(fc="none", ec="cyan", label=f"GT ({cfg['oggetto']})"),
               Patch(fc="none", ec="#ff3030", label="patch con score > soglia immagine")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.suptitle(title + f"\nogni coppia: PRE | POST, falso colore {cfg['falso_colore_nome']}, "
                         f"stessa scala per PRE e POST", fontsize=8.5, y=1 - 0.12 / fh, va="top")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.95 / fh, bottom=0.35 / fh, wspace=0.03, hspace=0.42)
    fig.savefig(path, dpi=115)
    plt.close(fig)
    return True


def fig_image_distribution(path: Path, res: dict, ids: dict):
    df = res["df"]; thr = res["thr"]
    sn, sa = df.score[df.label == 0].to_numpy(), df.score[df.label == 1].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.3))
    rng = np.random.default_rng(0)
    ax.scatter(sn, rng.uniform(-0.25, 0.25, sn.size), s=5, c="0.55", alpha=0.35 if sn.size > 3000 else 0.6,
               label=f"normali ({sn.size})", rasterized=True)
    ax.scatter(sa, 1 + rng.uniform(-0.25, 0.25, sa.size), s=10, c="#e6550d", alpha=0.6 if sa.size > 1000 else 0.9,
               label=f"anomale ({sa.size})", rasterized=True)
    fnd = df[df.esito == "FN"].sort_values("pixel_fuoco", ascending=False).head(12)
    for _, rw in fnd.iterrows():
        ax.annotate(ids.get(rw.base, ""), (rw.score, 1), xytext=(0, 9), textcoords="offset points", fontsize=5.5,
                    ha="center", rotation=90, color="#a63603")
    for _, rw in df[df.esito == "FP"].nlargest(8, "score").iterrows():
        ax.annotate(ids.get(rw.base, ""), (rw.score, 0), xytext=(0, -10), textcoords="offset points",
                    fontsize=5.5, ha="center", va="top", rotation=90, color="0.3")
    ax.axvline(thr, color="k", ls="--", lw=1.2)
    ax.text(thr, 1.45, f" soglia = {thr:.4g}", fontsize=8, va="bottom")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["normali", "anomale"]); ax.set_ylim(-0.9, 1.9)
    ax.set_xlabel("score immagine PatchCore (media delle patch)")
    ax.set_title(f"{res['name']} - livello IMMAGINE (TEST): TP={res['tp']} FN={res['fn']} FP={res['fp']} "
                 f"TN={res['tn']}", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def fig_stacked(path: Path, counts: dict, cats: list[str], colors: dict, title: str, xlabel: str):
    bbs = [b for b in counts if sum(counts[b].values())]
    if not bbs:
        return
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(bbs) + 1.6))
    left = np.zeros(len(bbs))
    for c in cats:
        v = np.array([counts[b].get(c, 0) for b in bbs], float)
        tot = np.array([max(sum(counts[b].values()), 1) for b in bbs], float)
        frac = v / tot
        if v.sum() == 0:
            continue
        ax.barh(range(len(bbs)), frac, left=left, color=colors.get(c, "0.5"), label=c.replace("_", " "),
                ec="white", lw=0.5)
        for k, (fv, nv) in enumerate(zip(frac, v)):
            if fv >= 0.06:
                ax.text(left[k] + fv / 2, k, f"{int(nv)}", ha="center", va="center", fontsize=6.5)
        left += frac
    ax.set_yticks(range(len(bbs)))
    ax.set_yticklabels([f"{b} ({sum(counts[b].values())})" for b in bbs], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_matrix(path: Path, rows: list[dict], backbones: list[str], cfg: dict):
    code = {"TP": 0, "FN": 1, "": 2}
    M = np.array([[code[r.get(f"{bb}_esito", "")] for bb in backbones] for r in rows])
    fig, ax = plt.subplots(figsize=(1.0 * len(backbones) + 4.5, 0.16 * len(rows) + 1.8))
    ax.imshow(M, cmap=ListedColormap(["#2ca02c", "#d62728", "#f0f0f0"]), vmin=-0.5, vmax=2.5, aspect="auto")
    ax.set_yticks(range(len(rows)))
    def lab(r):
        if cfg["bins"][0] == "px":
            return f"{r['id']} ({fmt(r.get('pixel_fuoco'), 0)} px)"
        return f"{r['id']} ({fmt(100 * r['frac_fuoco'], 1)}%)" if fin(r.get("frac_fuoco")) else r["id"]
    ax.set_yticklabels([lab(r) for r in rows], fontsize=5.5)
    ax.set_xticks(range(len(backbones))); ax.set_xticklabels([b.replace("_", "\n") for b in backbones], fontsize=7)
    ax.set_xticks(np.arange(-.5, len(backbones)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=0.5); ax.tick_params(which="minor", length=0)
    ax.legend(handles=[Patch(fc="#2ca02c", label="classificata anomala (TP)"),
                       Patch(fc="#d62728", label="classificata normale (FN)"),
                       Patch(fc="#f0f0f0", ec="0.7", label="assente per quel backbone")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    ax.set_title(f"{cfg['nome']}: immagini anomale del TEST, esito a livello immagine", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def fig_concordi(path: Path, anom_rows: list[dict], norm_rows: list[dict], nb: int, cfg: dict):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    a = np.array([r["n_backbone_TP"] for r in anom_rows])
    axs[0].hist(a, bins=np.arange(nb + 2) - 0.5, color="#e6550d", rwidth=0.85)
    axs[0].set_xlabel("backbone che la classificano anomala"); axs[0].set_ylabel("immagini anomale")
    axs[0].set_title(f"anomale ({len(a)})", fontsize=9)
    b = np.array([r["n_backbone_FP"] for r in norm_rows]) if norm_rows else np.array([])
    axs[1].hist(b, bins=np.arange(1, nb + 2) - 0.5, color="0.45", rwidth=0.85)
    axs[1].set_xlabel("backbone che la classificano anomala"); axs[1].set_ylabel("immagini normali")
    axs[1].set_title(f"normali classificate anomale da almeno un backbone ({len(b)})", fontsize=9)
    for ax in axs:
        ax.set_xticks(range(nb + 1))
    fig.suptitle(f"{cfg['nome']}: quanto sono d'accordo i backbone", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def md_table(rows: list[dict], cols: list[tuple[str, str, int]]) -> str:
    """cols: (chiave, intestazione, cifre decimali; -1 = testo)."""
    if not rows:
        return "_(nessuna)_\n"
    head = "| " + " | ".join(h for _, h, _ in cols) + " |\n"
    sep = "|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for r in rows:
        cells = []
        for k, _, nd in cols:
            v = r.get(k, "")
            if nd >= 0 and fin(v):
                v = 0.0 if abs(v) < 0.5 * 10 ** -nd else v
                cells.append(f"{v:.{nd}f}" if nd else f"{int(round(v))}")
            elif nd >= 0:
                cells.append("")
            else:
                cells.append(str(v).replace("|", "/").replace("_", "\\_"))
        body += "| " + " | ".join(cells) + " |\n"
    return head + sep + body


def nanmed(vals) -> float:
    v = np.asarray([x for x in vals if fin(x)], dtype=float)
    return float(np.median(v)) if v.size else float("nan")


def pct(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--combo-file", default=None,
                    help="default: segmentazione/combinazioni_capitolo3_<dataset>.txt (nome  cartella_random)")
    ap.add_argument("--out-dir", default=None, help="default: segmentazione/Outputs/capitolo3_<dataset>")
    ap.add_argument("--ratio", default="0.1")
    ap.add_argument("--post-dir", default=None); ap.add_argument("--pre-dir", default=None)
    ap.add_argument("--mask-root", default=None, help="solo FLOGA (cartella FLOGA_GT)")
    ap.add_argument("--af-mask-dirs", nargs="+", default=None,
                    help="solo ActiveFire: cartelle con le maschere .tif (default: /data/datasets/ActiveFire/*_masks)")
    ap.add_argument("--soglie-csv", default=None, help="soglia immagine fissa per backbone (colonne backbone,soglia)")
    ap.add_argument("--orientamento", choices=["auto", "normal", "transpose"], default="auto")
    ap.add_argument("--no-pre", dest="use_pre", action="store_false", help="non leggere le PRE")
    ap.add_argument("--dettaglio", nargs="*", default=["auto"],
                    help="backbone con tabelle complete nel capitolo (default auto = i 2 con AUROC piu' alta; "
                         "'tutti' = tutti)")
    ap.add_argument("--n-mosaico", type=int, default=12,
                    help="casi peggiori da visualizzare per mosaico (FN: piu' fuoco mancato; FP: score piu' alto)")
    ap.add_argument("--n-tabella", type=int, default=30,
                    help="righe massime per tabella nel capitolo (se sono di piu': le peggiori; tutte nel CSV)")
    ap.add_argument("--max-descrittori", type=int, default=1500,
                    help="massimo di immagini anomale e di normali per cui leggere PRE/POST (per backbone, "
                         "le FN piu' grandi e le FP con score piu' alto)")
    ap.add_argument("--n-campione-normali", type=int, default=1000,
                    help="normali estratte a caso per i valori di riferimento (es. quota con bordo)")
    ap.add_argument("--fpr-max-confronto", type=float, default=FPR_MAX_CONFRONTO,
                    help="backbone che classificano anomala piu' di questa frazione delle normali = soglia degenere, "
                         "esclusi dal confronto tra backbone (3.4)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    combo_file = Path(args.combo_file or f"segmentazione/combinazioni_capitolo3_{args.dataset}.txt")
    out_root = Path(args.out_dir or f"segmentazione/Outputs/capitolo3_{args.dataset}")
    out_root.mkdir(parents=True, exist_ok=True)
    data = Data(args.dataset, cfg, args.post_dir or cfg["post_dir"], args.pre_dir or cfg["pre_dir"],
                args.mask_root or cfg["mask_root"], use_pre=args.use_pre, af_mask_dirs=args.af_mask_dirs)
    soglie = {}
    if args.soglie_csv:
        sd = pd.read_csv(args.soglie_csv)
        soglie = dict(zip(sd["backbone"].astype(str), sd["soglia"].astype(float)))
    combos = []
    for line in combo_file.read_text(encoding="utf-8").splitlines():
        p = line.replace("\r", "").split()
        if len(p) >= 2 and not p[0].startswith("#"):
            combos.append((p[0], Path(p[1])))
    log(f"[INFO] {cfg['nome']}: {len(combos)} combinazioni da {combo_file}")
    T0 = time.time()

    # ---------------- FASE A: esiti per backbone ----------------
    results = []
    for name, rdir in combos:
        try:
            r = load_backbone(name, rdir, args, data, soglie)
        except Exception as e:  # noqa: BLE001
            log(f"[ERRORE] {name}: {e}")
            r = None
        if r is not None:
            results.append(r)
    if not results:
        raise SystemExit("[ERRORE] nessuna combinazione analizzata.")
    backbones = [r["name"] for r in results]

    # ---------------- id delle immagini (su tutti i backbone) ----------------
    all_lab = {}
    for r in results:
        for b, l in zip(r["df"].base, r["df"].label):
            all_lab.setdefault(b, int(l))
    anom = [b for b, l in all_lab.items() if l == 1]
    norm = sorted(b for b, l in all_lab.items() if l == 0)
    px_of = {b: (data.mask_info(b) or {}).get("px", 0) for b in anom}
    anom.sort(key=lambda b: (-px_of[b], b))
    wa, wn = max(2, len(str(len(anom)))), max(3, len(str(len(norm))))
    ids = {b: f"A{i:0{wa}d}" for i, b in enumerate(anom, 1)}
    ids.update({b: f"N{i:0{wn}d}" for i, b in enumerate(norm, 1)})
    log(f"[INFO] TEST (unione dei backbone): {len(anom)} anomale, {len(norm)} normali")

    # ---------------- FASE B: descrittori PRE/POST ----------------
    grids_needed = sorted({r["g"] for r in results if r["g"]})
    rng = np.random.default_rng(args.seed)
    want_a, want_n = [], []
    for r in results:
        d = r["df"]
        want_a += d[d.esito == "FN"].sort_values("pixel_fuoco", ascending=False).base.head(args.max_descrittori).tolist()
        want_n += d[d.esito == "FP"].sort_values("score", ascending=False).base.head(args.max_descrittori).tolist()
    tp_all = sorted({b for r in results for b in r["df"].base[r["df"].esito == "TP"]})
    camp_tp = rng.choice(tp_all, size=min(500, len(tp_all)), replace=False).tolist() if tp_all else []
    camp_n = rng.choice(norm, size=min(args.n_campione_normali, len(norm)), replace=False).tolist() if norm else []
    todo = list(dict.fromkeys(want_a + camp_tp + want_n + camp_n))
    with_mask = {b for b in todo if all_lab.get(b) == 1} | set(want_n)   # le FP: si controlla se la GT e' vuota
    log(f"[INFO] Leggo PRE/POST di {len(todo)} immagini (FN, FP, campione di {len(camp_tp)} TP e "
        f"{len(camp_n)} normali) con {args.workers} thread, griglie {grids_needed}...")
    t1 = time.time()

    def job(b):
        return data.describe(b, grids_needed, want_mask=b in with_mask)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for _ in ex.map(job, todo):
            done += 1
            if done % 500 == 0 or done == len(todo):
                log(f"  {done}/{len(todo)}  [{time.time() - t1:.0f} s]")
    n_ok = sum(bool(data._desc.get(b, {}).get("ok")) for b in todo)
    n_pre = sum(bool(data._desc.get(b, {}).get("pre_trovata")) for b in todo)
    log(f"[INFO] descritte {n_ok}/{len(todo)} immagini (PRE trovata per {n_pre})")
    if n_ok == 0:
        log("[WARN] nessuna immagine POST letta: controlla --post-dir/--pre-dir. Proseguo senza descrittori.")
    bands_seen = Counter(data._desc[b]["n_bande"] for b in todo if data._desc.get(b, {}).get("ok"))
    if bands_seen:
        log(f"[INFO] numero di bande lette: {dict(bands_seen)} (servono indici {cfg['bande']})")

    # riferimento: campione casuale di normali
    ref = {}
    cn = [data._desc[b] for b in camp_n if data._desc.get(b, {}).get("ok")]
    if cn:
        nd = np.array([d["frac_nodata_img"] for d in cn])
        ref = {"n": len(cn), "frac_con_bordo": float(np.mean(nd >= NODATA_IMG_MIN)),
               "rapporto_blu_img_mediana": nanmed([d.get("rapporto_blu_img") for d in cn]),
               "dnbr_img_mediana": nanmed([d.get("dnbr_img") for d in cn]),
               "lum_pre_mediana": nanmed([d.get("lum_pre_img") for d in cn]),
               "lum_post_mediana": nanmed([d.get("lum_post_img") for d in cn]),
               "corr_nir_mediana": nanmed([d.get("corr_nir_img") for d in cn])}
        cr = np.array([d.get("corr_nir_img", np.nan) for d in cn], float)
        lp = np.array([d.get("lum_pre_img", np.nan) for d in cn], float)
        fz = np.array([d.get("pixel_tipo_fuoco_img", np.nan) for d in cn], float)
        ref["frac_corr_bassa"] = float(np.mean(cr[np.isfinite(cr)] < CORR_MIN)) if np.isfinite(cr).any() else float("nan")
        ref["frac_pre_buia"] = (float(np.mean(lp[np.isfinite(lp)] < PRE_BUIA * ref["lum_pre_mediana"]))
                                if np.isfinite(lp).any() and fin(ref["lum_pre_mediana"]) else float("nan"))
        ref["frac_pixel_tipo_fuoco"] = (float(np.mean(fz[np.isfinite(fz)] >= FUOCO_MIN_PX))
                                        if np.isfinite(fz).any() else float("nan"))
        log(f"[INFO] campione di {len(cn)} normali: {100 * ref['frac_con_bordo']:.1f}% con bordo senza dati "
            f"(>= {100 * NODATA_IMG_MIN:.1f}% dei pixel), {100 * ref['frac_corr_bassa']:.1f}% con PRE e POST "
            f"scorrelate (corr NIR < {CORR_MIN}), {100 * ref['frac_pre_buia']:.1f}% con PRE buia, "
            f"{100 * ref['frac_pixel_tipo_fuoco']:.1f}% con >= {FUOCO_MIN_PX} pixel tipo fuoco nella POST")
    if cn:
        camp_rows = []
        fl_all = []
        for b in camp_n:
            d = data._desc.get(b, {})
            if not d.get("ok"):
                continue
            fl = image_flags(d, ref)
            fl_all.append(fl)
            row = {"id": ids.get(b, ""), "sample_key": b, "scena": scena_breve(b, args.dataset)}
            row.update({k: d.get(k) for k in ("frac_nodata_img", "frac_nodata_pre_img", "lum_pre_img", "lum_post_img",
                                              "rapporto_blu_img", "rapporto_nir_img", "dnbr_img", "ndwi_img",
                                              "ndwi_pre_img", "ndsi_post_img", "ndsi_pre_img", "corr_nir_img",
                                              "pixel_tipo_fuoco_img")})
            row.update({f"flag_{k}": v for k, v in fl.items()})
            camp_rows.append(row)
        write_csv(out_root / "campione_normali.csv", camp_rows)
        ref["flag"] = flag_rates(fl_all)
        log("[INFO] campione di normali, caratteristiche: " +
            ", ".join(f"{k} {100 * v:.1f}%" for k, v in ref["flag"].items() if fin(v)))
    ctp = [data._desc[b] for b in camp_tp if data._desc.get(b, {}).get("ok")]
    if ctp:
        ref["dnbr_gt_tp_mediana"] = nanmed([d.get("dnbr_gt") for d in ctp])
        ref["n_tp"] = len(ctp)

    # ---------------- FASE C: tabelle e figure per backbone ----------------
    per_bb, fn_counts, fp_counts, esito_of, ratio_of = {}, {}, {}, {}, {}
    for r in results:
        name, df, g, thr = r["name"], r["df"], r["g"], r["thr"]
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        esito_of[name] = dict(zip(df.base, df.esito))
        ratio_of[name] = dict(zip(df.base, df.score_su_soglia))
        by_row = dict(zip(df.base, df.grid_row))
        df["id"] = [ids.get(b, "") for b in df.base]
        df["scena"] = [scena_breve(b, args.dataset) for b in df.base]
        df["soglia"] = thr
        df["frac_patch_sopra_soglia"] = df.patch_sopra_soglia / (g * g) if g else np.nan
        dcols = {k: [] for k in ("descritta", "pre_trovata", "frac_nodata_img", "dnbr_img", "rapporto_blu_img",
                                 "ndwi_img", "dnbr_gt", "rapporto_blu_gt", "rapporto_nir_gt", "ndwi_gt", "frac_nodata_gt")}
        for b in df.base:
            d = data._desc.get(b)
            ok = bool(d and d.get("ok"))
            dcols["descritta"].append(ok)
            for k in list(dcols)[1:]:
                dcols[k].append(d.get(k, np.nan) if ok else np.nan)
        for k, v in dcols.items():
            df[k] = v
        df["con_bordo"] = np.where(df.descritta, df.frac_nodata_img.fillna(0) >= NODATA_IMG_MIN, np.nan)

        rows = []   # una riga per anomala e per FP (le TN restano solo in immagini.csv)
        for t in df[(df.label == 1) | (df.esito == "FP")].itertuples(index=False):
            row = {"id": t.id, "sample_key": t.base, "scena": t.scena, "anomala": int(t.label), "esito": t.esito,
                   "score_img": t.score, "soglia": thr, "score_su_soglia": t.score_su_soglia,
                   "score_max_patch": t.score_max_patch, "patch_sopra_soglia": t.patch_sopra_soglia,
                   "frac_patch_sopra_soglia": t.frac_patch_sopra_soglia, "descritta": bool(t.descritta)}
            if t.label == 1:
                row.update({"pixel_fuoco": t.pixel_fuoco, "n_aree": t.n_aree, "frac_fuoco": t.frac_fuoco,
                            "classe_dimensione": size_class(cfg, t.pixel_fuoco, t.frac_fuoco),
                            "patch_con_fuoco": t.patch_con_fuoco, "patch_fuoco_sopra_soglia": t.patch_fuoco_sopra_soglia,
                            "rank_prima_patch_fuoco": t.rank_prima_patch_fuoco,
                            "score_max_patch_fuoco": t.score_max_patch_fuoco,
                            "frac_patch_con_fuoco": (t.patch_con_fuoco / (g * g)) if (g and fin(t.patch_con_fuoco))
                            else np.nan})
            if row["descritta"]:
                d = data._desc[t.base]
                row.update({f"flag_{k}": v for k, v in image_flags(d, ref).items()})
                row.update({"pre_trovata": d["pre_trovata"], "frac_nodata_img": d["frac_nodata_img"],
                            "con_bordo": d["frac_nodata_img"] >= NODATA_IMG_MIN})
                for k in ("dnbr_img", "rapporto_blu_img", "rapporto_nir_img", "ndwi_img", "frac_nodata_pre_img",
                          "pixel_tipo_fuoco_img", "lum_pre_img", "lum_post_img", "corr_nir_img", "ndwi_pre_img",
                          "ndsi_post_img", "ndsi_pre_img"):
                    row[k] = d.get(k, np.nan)
                if t.label == 1:
                    for k in ("dnbr_gt", "rapporto_blu_gt", "rapporto_nir_gt", "ndwi_gt", "frac_nodata_gt"):
                        row[k] = d.get(k, np.nan)
                    row["mask_px_valore_gt1"] = d.get("mask_px_gt1")
                else:
                    row["mask_px"] = d.get("mask_px")
                    row["mask_valori"] = d.get("mask_valori", "")
                if t.esito == "FP" and g and t.grid_row >= 0:
                    G = r["grids"][t.grid_row]
                    hot = G > thr
                    if not hot.any():
                        hot = G == G.max()
                    st = data.region(t.base, g, hot)
                    row.update({"patch_calde_con_bordo": st.get("patch_con_bordo", np.nan),
                                "frac_nodata_calde": st.get("frac_nodata", np.nan),
                                "dnbr_calde": st.get("dnbr", np.nan),
                                "rapporto_blu_calde": st.get("rapporto_blu", np.nan),
                                "rapporto_nir_calde": st.get("rapporto_nir", np.nan),
                                "ndwi_calde": st.get("ndwi", np.nan),
                                "frac_nodata_pre_calde": st.get("frac_nodata_pre", np.nan),
                                "ndwi_pre_calde": st.get("ndwi_pre", np.nan),
                                "ndsi_post_calde": st.get("ndsi_post", np.nan),
                                "ndsi_pre_calde": st.get("ndsi_pre", np.nan)})
            if t.esito == "FN":
                row["fn_visto_ma_diluito"] = bool(fin(row.get("rank_prima_patch_fuoco"))
                                                  and row["rank_prima_patch_fuoco"] == 1
                                                  and fin(row.get("frac_patch_con_fuoco"))
                                                  and row["frac_patch_con_fuoco"] <= FN_DILUITO_MAX)
                row["fn_piccolo"] = is_small(cfg, row.get("pixel_fuoco"), row.get("frac_fuoco"))
                row["motivo_suggerito"] = fn_reason(row, cfg)
                row["categoria"] = ""
            elif t.esito == "FP":
                row["categoria_suggerita"] = fp_category(row, ref)
                row["categoria"] = ""
            rows.append(row)
        by_key = {x["sample_key"]: x for x in rows}
        fn_rows = sorted([x for x in rows if x["esito"] == "FN"],
                         key=lambda x: (-np.nan_to_num(x.get("pixel_fuoco", 0)), x["id"]))
        fp_rows = sorted([x for x in rows if x["esito"] == "FP"], key=lambda x: -x["score_img"])

        # immagini.csv: tutte le POST del TEST
        df["motivo_suggerito"] = [by_key.get(b, {}).get("motivo_suggerito", "") for b in df.base]
        df["categoria_suggerita"] = [by_key.get(b, {}).get("categoria_suggerita", "") for b in df.base]
        df["classe_dimensione"] = [by_key.get(b, {}).get("classe_dimensione", "") for b in df.base]
        full = df.rename(columns={"base": "sample_key", "score": "score_img", "label": "anomala"})
        icols = ["id", "sample_key", "scena", "anomala", "esito", "score_img", "soglia", "score_su_soglia",
                 "score_max_patch", "patch_sopra_soglia", "frac_patch_sopra_soglia", "pixel_fuoco", "n_aree",
                 "frac_fuoco", "classe_dimensione", "patch_con_fuoco", "patch_fuoco_sopra_soglia",
                 "rank_prima_patch_fuoco", "score_max_patch_fuoco", "descritta", "pre_trovata", "frac_nodata_img",
                 "con_bordo", "dnbr_img", "rapporto_blu_img", "ndwi_img", "dnbr_gt", "rapporto_blu_gt",
                 "frac_nodata_gt", "motivo_suggerito", "categoria_suggerita"]
        full.sort_values("id")[icols].to_csv(out / "immagini.csv", index=False, float_format="%.6g")
        base_cols = ["id", "sample_key", "scena", "anomala", "esito", "score_img", "soglia", "score_su_soglia",
                     "score_max_patch", "patch_sopra_soglia", "frac_patch_sopra_soglia"]
        an_cols = ["pixel_fuoco", "n_aree", "frac_fuoco", "classe_dimensione", "patch_con_fuoco",
                   "patch_fuoco_sopra_soglia", "rank_prima_patch_fuoco", "score_max_patch_fuoco"]
        d_cols = ["descritta", "pre_trovata", "frac_nodata_img", "con_bordo", "dnbr_img", "rapporto_blu_img", "ndwi_img"]
        write_csv(out / "falsi_negativi.csv", fn_rows,
                  base_cols + an_cols + ["frac_patch_con_fuoco", "fn_visto_ma_diluito", "fn_piccolo"] + d_cols +
                  ["dnbr_gt", "rapporto_blu_gt", "rapporto_nir_gt", "ndwi_gt", "frac_nodata_gt", "mask_px_valore_gt1",
                   "motivo_suggerito", "categoria"])
        write_csv(out / "falsi_positivi.csv", fp_rows,
                  base_cols + d_cols + ["frac_nodata_pre_img", "corr_nir_img", "lum_pre_img", "lum_post_img",
                                        "pixel_tipo_fuoco_img", "patch_calde_con_bordo", "frac_nodata_calde",
                                        "frac_nodata_pre_calde", "dnbr_calde", "rapporto_blu_calde",
                                        "rapporto_nir_calde", "ndwi_calde", "ndwi_pre_calde", "ndsi_post_calde",
                                        "ndsi_pre_calde", "mask_px", "mask_valori"] + [f"flag_{k}" for k in FLAGS] + [
                                        "categoria_suggerita", "categoria"])
        fn_counts[name] = Counter(x["motivo_suggerito"] for x in fn_rows)
        fp_counts[name] = Counter(x["categoria_suggerita"] for x in fp_rows)
        fig_image_distribution(out / "fig_immagine_distribuzione.png", r, ids)

        def title_fn(x):
            sz = (f"{fmt(x.get('pixel_fuoco'), 0)}px" if cfg["bins"][0] == "px"
                  else f"{fmt(100 * x['frac_fuoco'], 1)}% img" if fin(x.get("frac_fuoco")) else "")
            rk = f" rank {int(x['rank_prima_patch_fuoco'])}" if fin(x.get("rank_prima_patch_fuoco")) else ""
            return f"{x['id']} {sz} s={x['score_img']:.3g}{rk}\n{x['motivo_suggerito'].replace('_', ' ')}"

        def title_fp(x):
            return (f"{x['id']} s={x['score_img']:.3g} ({x['score_su_soglia']:.2f}x soglia)\n"
                    f"{x['categoria_suggerita'].replace('_', ' ')}")

        def hot_of(x):
            k = by_row.get(x["sample_key"], -1)
            return (r["grids"][k] > thr) if (g and k >= 0) else None

        n_m = args.n_mosaico
        mosaic_pairs(out / "mosaico_falsi_negativi.png",
                     [{"base": x["sample_key"], "titolo": title_fn(x), "hot": hot_of(x)} for x in fn_rows[:n_m]],
                     data, cfg, f"{name}: anomale classificate NORMALI (FN) - i {min(n_m, len(fn_rows))} casi peggiori "
                                f"(piu' {cfg['px_nome']} mancati) su {len(fn_rows)} - soglia {thr:.4g}")
        mosaic_pairs(out / "mosaico_falsi_positivi.png",
                     [{"base": x["sample_key"], "titolo": title_fp(x), "hot": hot_of(x)} for x in fp_rows[:n_m]],
                     data, cfg, f"{name}: normali classificate ANOMALE (FP) - i {min(n_m, len(fp_rows))} casi peggiori "
                                f"(score piu' alto) su {len(fp_rows)} - soglia {thr:.4g}")
        # riassunto per backbone
        fp_d = [x for x in fp_rows if x["descritta"]]
        fn_rank = [x for x in fn_rows if fin(x.get("rank_prima_patch_fuoco"))
                   and fin(x.get("frac_patch_con_fuoco")) and x["frac_patch_con_fuoco"] <= FN_DILUITO_MAX]
        summ = {k: r[k] for k in ("name", "g", "thr", "thr_src", "orient", "auroc", "auroc_score_max",
                                  "auroc_patch_normale", "auroc_patch_trasposta", "tp", "fn", "fp", "tn",
                                  "precision", "recall", "f1", "accuracy", "n_anomale", "n_normali")}
        summ.update({"fn_con_rank": len(fn_rank),
                     "fn_patch_fuoco_al_primo_posto": sum(int(x["rank_prima_patch_fuoco"] == 1) for x in fn_rank),
                     "fn_primo_posto_atteso_a_caso": float(np.sum([x["frac_patch_con_fuoco"] for x in fn_rank])),
                     "fpr": r["fp"] / max(r["fp"] + r["tn"], 1),
                     "degenere": r["fp"] / max(r["fp"] + r["tn"], 1) > args.fpr_max_confronto,
                     "fn_piccoli": sum(bool(x["fn_piccolo"]) for x in fn_rows),
                     "fn_motivi": dict(fn_counts[name]), "fp_categorie": dict(fp_counts[name]),
                     "fp_descritti": len(fp_d), "fp_con_bordo": sum(bool(x.get("con_bordo")) for x in fp_d),
                     "fp_mediana_frac_patch_sopra_soglia": nanmed([x["frac_patch_sopra_soglia"] for x in fp_rows]),
                     "fn_dnbr_gt_mediana": nanmed([x.get("dnbr_gt") for x in fn_rows]),
                     "fp_flag": flag_rates([{k: x.get(f"flag_{k}") for k in FLAGS} for x in fp_d])})
        (out / "riepilogo.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
        per_bb[name] = {"res": r, "rows": by_key, "fn": fn_rows, "fp": fp_rows, "summ": summ}
        log(f"[INFO] {name}: FN={len(fn_rows)} {dict(fn_counts[name])} | FP={len(fp_rows)} {dict(fp_counts[name])}")

    # ---------------- tabelle dataset ----------------
    rie = []
    for name in backbones:
        s = per_bb[name]["summ"]
        rie.append({"backbone": name, "griglia": f"{s['g']}x{s['g']}" if s["g"] else "", "orientamento": s["orient"],
                    "auroc": s["auroc"], "auroc_score_max_patch": s["auroc_score_max"], "soglia": s["thr"],
                    "soglia_da": s["thr_src"], "tp": s["tp"], "fn": s["fn"], "fp": s["fp"], "tn": s["tn"],
                    "precision": s["precision"], "recall": s["recall"], "f1": s["f1"], "accuracy": s["accuracy"],
                    "n_anomale": s["n_anomale"], "n_normali": s["n_normali"],
                    "frac_normali_classificate_anomale": s["fpr"], "pct_normali_anomale": 100 * s["fpr"],
                    "soglia_degenere": s["degenere"], "auroc_patch_nelle_anomale": s["auroc_patch_normale"]
                    if s["orient"] == "normal" else s["auroc_patch_trasposta"]})
    write_csv(out_root / "riepilogo_immagine.csv", rie)
    mot = []
    for name in backbones:
        s = per_bb[name]["summ"]
        row = {"backbone": name, "soglia_degenere": s["degenere"], "fn": s["fn"],
               "fn_patch_fuoco_al_primo_posto": s["fn_patch_fuoco_al_primo_posto"],
               "fn_piccoli": s["fn_piccoli"], "fp": s["fp"], "fp_descritti": s["fp_descritti"],
               "fp_con_bordo": s["fp_con_bordo"]}
        row.update({f"fn_{c}": s["fn_motivi"].get(c, 0) for c in FN_CATS})
        row.update({f"fp_{c}": s["fp_categorie"].get(c, 0) for c in FP_CATS})
        mot.append(row)
    write_csv(out_root / "riepilogo_motivi.csv", mot)
    fig_stacked(out_root / "fig_motivi_fn.png", fn_counts, FN_CATS, FN_COL,
                f"{cfg['nome']}: motivo suggerito dei falsi negativi (anomale classificate normali)",
                "frazione dei FN del backbone")
    fig_stacked(out_root / "fig_categorie_fp.png", fp_counts, FP_CATS, FP_COL,
                f"{cfg['nome']}: categoria suggerita dei falsi positivi (normali classificate anomale)",
                "frazione dei FP del backbone")

    # confronto tra backbone: solo quelli con soglia non degenere
    cmp_bbs = [n for n in backbones if not per_bb[n]["summ"]["degenere"]] or list(backbones)
    nb = len(cmp_bbs)
    toll = 1 if nb >= 5 else 0          # "(quasi) tutti": con 5+ backbone se ne puo' scartare uno
    k_min = nb - toll
    log(f"[INFO] confronto tra backbone su {nb} backbone (esclusi per soglia degenere: "
        f"{[n for n in backbones if n not in cmp_bbs] or 'nessuno'})")
    anom_rows = []
    for b in anom:
        x0 = next((per_bb[n]["rows"][b] for n in backbones if b in per_bb[n]["rows"]), {})
        row = {"id": ids[b], "sample_key": b, "scena": scena_breve(b, args.dataset),
               "pixel_fuoco": x0.get("pixel_fuoco"), "n_aree": x0.get("n_aree"), "frac_fuoco": x0.get("frac_fuoco"),
               "classe_dimensione": x0.get("classe_dimensione", ""), "frac_nodata_img": x0.get("frac_nodata_img"),
               "dnbr_gt": x0.get("dnbr_gt"), "rapporto_blu_gt": x0.get("rapporto_blu_gt")}
        for n in backbones:
            x = per_bb[n]["rows"].get(b, {})
            row[f"{n}_esito"] = x.get("esito", "")
            row[f"{n}_score_su_soglia"] = x.get("score_su_soglia")
            row[f"{n}_rank_prima_patch_fuoco"] = x.get("rank_prima_patch_fuoco")
            row[f"{n}_motivo_fn"] = x.get("motivo_suggerito", "")
        row["n_backbone_presenti"] = sum(row[f"{n}_esito"] != "" for n in cmp_bbs)
        row["n_backbone_TP"] = sum(row[f"{n}_esito"] == "TP" for n in cmp_bbs)
        mot_fn = [row[f"{n}_motivo_fn"] for n in cmp_bbs if row[f"{n}_esito"] == "FN"]
        row["motivo_fn_prevalente"] = Counter(mot_fn).most_common(1)[0][0] if mot_fn else ""
        anom_rows.append(row)
    write_csv(out_root / "immagini_anomale.csv", anom_rows)
    norm_rows = []
    fp_any = set()
    for n in cmp_bbs:
        fp_any |= {b for b, e in esito_of[n].items() if e == "FP"}
    for b in sorted(fp_any, key=lambda b: ids.get(b, b)):
        es = {n: esito_of[n].get(b, "") for n in backbones}
        x0 = next((per_bb[n]["rows"][b] for n in cmp_bbs if es[n] == "FP"), {})
        cats = [per_bb[n]["rows"][b].get("categoria_suggerita", "") for n in cmp_bbs if es[n] == "FP"]
        row = {"id": ids[b], "sample_key": b, "scena": scena_breve(b, args.dataset),
               "frac_nodata_img": x0.get("frac_nodata_img"), "con_bordo": x0.get("con_bordo"),
               "dnbr_img": x0.get("dnbr_img"), "rapporto_blu_img": x0.get("rapporto_blu_img"),
               "corr_nir_img": x0.get("corr_nir_img"), "pixel_tipo_fuoco_img": x0.get("pixel_tipo_fuoco_img"),
               "categoria_prevalente": Counter(cats).most_common(1)[0][0] if cats else ""}
        for n in backbones:
            row[f"{n}_esito"] = es[n]
            row[f"{n}_score_su_soglia"] = ratio_of[n].get(b)
            row[f"{n}_categoria"] = per_bb[n]["rows"].get(b, {}).get("categoria_suggerita", "")
        row["n_backbone_presenti"] = sum(es[n] != "" for n in cmp_bbs)
        row["n_backbone_FP"] = sum(es[n] == "FP" for n in cmp_bbs)
        vv = [row[f"{n}_score_su_soglia"] for n in cmp_bbs if es[n] != "" and fin(row[f"{n}_score_su_soglia"])]
        row["score_su_soglia_medio"] = float(np.mean(vv)) if vv else float("nan")
        norm_rows.append(row)
    norm_rows.sort(key=lambda x: (-x["n_backbone_FP"], -np.nan_to_num(x["score_su_soglia_medio"]), x["id"]))
    write_csv(out_root / "immagini_normali_falsi_allarmi.csv", norm_rows)
    if len(anom_rows) <= 200:
        fig_matrix(out_root / "fig_matrice_anomale.png", anom_rows, cmp_bbs, cfg)
        fig_cmp = "fig_matrice_anomale.png"
    else:
        fig_concordi(out_root / "fig_backbone_concordi.png", anom_rows, norm_rows, nb, cfg)
        fig_cmp = "fig_backbone_concordi.png"
    missed = [x for x in anom_rows if x["n_backbone_presenti"] >= 2 and x["n_backbone_TP"] <= toll]
    found = [x for x in anom_rows if x["n_backbone_presenti"] >= 2 and x["n_backbone_TP"] >= x["n_backbone_presenti"] - toll]
    recur = [x for x in norm_rows if x["n_backbone_presenti"] >= 2
             and x["n_backbone_FP"] >= x["n_backbone_presenti"] - toll]

    def n_aree_txt(na):
        return f"{int(na)} {cfg['area1'] if na == 1 else cfg['aree']}" if fin(na) else ""
    mosaic_pairs(out_root / "mosaico_anomale_mancate_da_tutti.png",
                 [{"base": x["sample_key"], "hot": None,
                   "titolo": f"{x['id']} trovata da {x['n_backbone_TP']}/{x['n_backbone_presenti']}\n"
                             f"{fmt(x['pixel_fuoco'], 0)} px, {n_aree_txt(x['n_aree'])}"}
                  for x in missed[:args.n_mosaico]], data, cfg,
                 f"{cfg['nome']}: anomale classificate NORMALI da almeno {k_min} backbone su {nb} "
                 f"({len(missed)}, le {min(len(missed), args.n_mosaico)} piu' grandi)")
    mosaic_pairs(out_root / "mosaico_normali_fp_ricorrenti.png",
                 [{"base": x["sample_key"], "hot": None,
                   "titolo": f"{x['id']} FP per {x['n_backbone_FP']}/{x['n_backbone_presenti']}\n"
                             f"{x['categoria_prevalente'].replace('_', ' ')}"}
                  for x in recur[:args.n_mosaico]], data, cfg,
                 f"{cfg['nome']}: normali classificate ANOMALE da almeno {k_min} backbone su {nb} "
                 f"({len(recur)}, le {min(len(recur), args.n_mosaico)} con score piu' alto)")

    # ---------------- capitolo 3 (markdown) ----------------
    det = args.dettaglio or ["auto"]
    if det == ["tutti"]:
        det = backbones
    elif det == ["auto"]:
        det = [s["backbone"] for s in sorted([x for x in rie if not x["soglia_degenere"]] or rie,
                                             key=lambda s: -np.nan_to_num(s["auroc"]))[:2]]
    det = [d for d in det if d in per_bb]
    O, A = cfg["oggetto"], cfg["aree"]
    L = [f"# 3. Livello immagine - {cfg['nome']}\n",
         f"Score immagine = media degli score delle patch (`random/{args.ratio}.csv` di PatchCore). Soglia = "
         f"argmax F1 sul TEST, come `patchcore/image_level_metrics.py` (sono i numeri a livello immagine gia' in "
         f"tesi); un'immagine e' anomala se score > soglia. ID: anomale A.. ordinate per {cfg['px_nome']} (dalla "
         f"piu' grande), normali N.. in ordine alfabetico. Le figure mostrano la coppia PRE | POST in falso colore "
         f"{cfg['falso_colore_nome']} con la stessa scala, il contorno azzurro e' la GT, i riquadri rossi sono le "
         f"patch con score sopra la soglia immagine.\n",
         "## 3.1 Risultati per backbone\n",
         md_table(rie, [("backbone", "Backbone", -1), ("griglia", "Griglia", -1), ("auroc", "AUROC", 4),
                        ("soglia", "Soglia", 4), ("tp", "TP", 0), ("fn", "FN", 0), ("fp", "FP", 0), ("tn", "TN", 0),
                        ("precision", "Precision", 3), ("recall", "Recall", 3), ("f1", "F1", 3),
                        ("pct_normali_anomale", "% normali anomale", 1),
                        ("auroc_patch_nelle_anomale", "AUROC patch nelle anomale", 3)])]
    degen = [x["backbone"] for x in rie if x["soglia_degenere"]]
    if degen:
        L.append(f"\n**Soglia degenere** (classifica anomala piu' del {100 * args.fpr_max_confronto:.0f}% delle "
                 f"normali, cioe' in pratica 'tutto anomalo'): {', '.join(degen)}. Per questi backbone l'argmax F1 "
                 f"sul TEST premia il classificatore banale e gli elenchi di FP sono quasi tutte le normali: sono "
                 f"esclusi dal confronto del paragrafo 3.4.\n")
    L.append("\n'AUROC patch nelle anomale' = AUROC tra le patch con e senza " + cfg["oggetto"] + " dentro le sole "
             "immagini anomale: misura se il modello mette lo score piu' alto proprio dove c'e' " + cfg["oggetto"] +
             " (0.5 = a caso).\n")
    best = max(rie, key=lambda s: s["f1"])
    L.append(f"\nA questa soglia il migliore e' **{best['backbone']}** (F1 {best['f1']:.3f}): trova "
             f"{best['tp']} anomale su {best['tp'] + best['fn']} con {best['fp']} falsi allarmi su "
             f"{best['fp'] + best['tn']} normali.\n")
    if any(s["orient"] == "transpose" for s in [per_bb[n]["summ"] for n in backbones]):
        L.append("Griglia trasposta (orientamento scelto confrontando con la GT) per: " +
                 ", ".join(n for n in backbones if per_bb[n]["summ"]["orient"] == "transpose") + ".\n")
    L.append("\n## 3.2 Anomale classificate normali (falsi negativi)\n")
    size_col = ("pixel_fuoco", "Pixel", 0) if cfg["bins"][0] == "px" else ("frac_fuoco_pct", "% img bruciata", 1)
    for name in det:
        P = per_bb[name]; s = P["summ"]
        fr = P["fn"]
        for x in fr:
            x["frac_fuoco_pct"] = 100 * x["frac_fuoco"] if fin(x.get("frac_fuoco")) else np.nan
            x["motivo"] = x["motivo_suggerito"].replace("_", " ")
        txt = f"**{name}: {s['fn']} anomale classificate normali.**"
        if s["fn_con_rank"]:
            txt += (f" Tra le {s['fn_con_rank']} con {O} su meno di meta' delle patch, in "
                    f"**{s['fn_patch_fuoco_al_primo_posto']}** la patch con lo score piu' alto dell'immagine contiene "
                    f"{O} (a caso se ne aspetterebbero {s['fn_primo_posto_atteso_a_caso']:.0f}): il modello lo vede, "
                    f"ma lo score immagine e' la media di {s['g'] * s['g']} patch e il {O} pesa poco.")
        txt += f" {s['fn_piccoli']} su {s['fn']} hanno {cfg['piccolo_txt']}."
        if fin(s["fn_dnbr_gt_mediana"]):
            txt += (f" dNBR mediano sul GT: {s['fn_dnbr_gt_mediana']:.3f} nei FN"
                    + (f" contro {ref['dnbr_gt_tp_mediana']:.3f} in un campione di {ref['n_tp']} TP."
                       if fin(ref.get("dnbr_gt_tp_mediana")) else "."))
        mt = ", ".join(f"{c.replace('_', ' ')} {v}" for c, v in Counter(x["motivo_suggerito"] for x in fr).most_common())
        L.append(txt + (f" Motivi suggeriti: {mt}.\n" if mt else "\n"))
        L.append(md_table(fr[:args.n_tabella], [("id", "ID", -1), ("scena", "Scena", -1), size_col,
                                                ("n_aree", A.capitalize(), 0), ("score_img", "Score immagine", 3),
                                                ("rank_prima_patch_fuoco", "Posizione 1a patch con " + O, 0),
                                                ("dnbr_gt", "dNBR GT", 3), ("motivo", "Motivo suggerito", -1)]))
        if len(fr) > args.n_tabella:
            L.append(f"\n_(le {args.n_tabella} peggiori di {len(fr)}, cioe' con piu' {cfg['px_nome']}: elenco "
                     f"completo in `{name}/falsi_negativi.csv`)_\n")
        L.append(f"\n![{name}: anomale classificate normali]({name}/mosaico_falsi_negativi.png)\n\n"
                 f"*{name}: anomale classificate normali, i {min(args.n_mosaico, len(fr))} casi peggiori "
                 f"(piu' {cfg['px_nome']} mancati), PRE | POST.*\n")
    L.append("\n## 3.3 Normali classificate anomale (falsi positivi)\n")
    for name in det:
        P = per_bb[name]; s = P["summ"]
        fr = P["fp"]
        for x in fr:
            x["frac_nodata_pct"] = 100 * x["frac_nodata_img"] if fin(x.get("frac_nodata_img")) else np.nan
            x["cat"] = x["categoria_suggerita"].replace("_", " ")
        txt = f"**{name}: {s['fp']} normali classificate anomale"
        if s["fp_descritti"]:
            txt += f", di cui {s['fp_con_bordo']} ({pct(s['fp_con_bordo'], s['fp_descritti'])}) con bordo senza dati.**"
            if ref.get("n"):
                txt += (f" In un campione casuale di {ref['n']} normali del TEST la quota con bordo e' "
                        f"{100 * ref['frac_con_bordo']:.1f}%.")
        else:
            txt += ".**"
        if fin(s["fp_mediana_frac_patch_sopra_soglia"]):
            txt += (f" Nella FP mediana il {100 * s['fp_mediana_frac_patch_sopra_soglia']:.0f}% delle patch supera "
                    f"la soglia immagine.")
        ct = ", ".join(f"{c.replace('_', ' ')} {v}" for c, v in Counter(x["categoria_suggerita"] for x in fr).most_common())
        L.append(txt + (f" Categorie suggerite: {ct}.\n" if ct else "\n"))
        rf = ref.get("flag", {})
        if s["fp_descritti"] and rf:
            er = []
            for k in FLAGS:
                a_, b_ = s["fp_flag"].get(k), rf.get(k)
                er.append({"car": FLAG_TXT[k], "fp": 100 * a_ if fin(a_) else np.nan,
                           "rif": 100 * b_ if fin(b_) else np.nan,
                           "rap": (a_ / b_) if (fin(a_) and fin(b_) and b_ > 0) else np.nan})
            L.append(f"\nQuanto e' frequente ogni caratteristica tra i {s['fp_descritti']} FP descritti e in un "
                     f"campione casuale di {ref['n']} normali del TEST (rapporto > 1 = sovra-rappresentata tra i "
                     f"falsi allarmi):\n\n")
            L.append(md_table(er, [("car", "Caratteristica", -1), ("fp", f"% tra i FP di {name}", 1),
                                   ("rif", "% normali a caso", 1), ("rap", "Rapporto", 1)]))
            L.append("\n")
        L.append(md_table(fr[:args.n_tabella], [("id", "ID", -1), ("scena", "Scena", -1), ("score_img", "Score immagine", 3),
                                                ("frac_nodata_pct", "% pixel senza dati", 1),
                                                ("patch_sopra_soglia", "Patch sopra soglia", 0),
                                                ("patch_calde_con_bordo", "di cui sul bordo", 0),
                                                ("rapporto_blu_calde", "Blu POST/PRE", 2),
                                                ("dnbr_calde", "dNBR", 3), ("cat", "Categoria suggerita", -1)]))
        if len(fr) > args.n_tabella:
            L.append(f"\n_(le {args.n_tabella} peggiori di {len(fr)}, cioe' con score piu' alto: elenco completo "
                     f"in `{name}/falsi_positivi.csv`)_\n")
        L.append(f"\n![{name}: normali classificate anomale]({name}/mosaico_falsi_positivi.png)\n\n"
                 f"*{name}: normali classificate anomale, i {min(args.n_mosaico, len(fr))} casi peggiori "
                 f"(score piu' alto), PRE | POST.*\n")
    L.append("\n## 3.4 Confronto tra tutti i backbone: le immagini sempre difficili\n")

    def lst(rows_, k, n_=10):
        out_ = []
        for x in rows_[:n_]:
            sz = (f"{fmt(x['pixel_fuoco'], 0)} px" if cfg["bins"][0] == "px"
                  else f"{fmt(100 * x['frac_fuoco'], 1)}% dell'immagine" if fin(x.get("frac_fuoco")) else "")
            na = x.get("n_aree")
            na_txt = f"{int(na)} {cfg['area1'] if na == 1 else A}" if fin(na) else f"? {A}"
            out_.append(f"{x['id']} ({sz}, {na_txt}, {k} da {x['n_backbone_TP']}/{x['n_backbone_presenti']})")
        return "; ".join(out_)
    escl = [n for n in backbones if n not in cmp_bbs]
    L.append(f"Confronto su {nb} backbone ({', '.join(cmp_bbs)})"
             + (f"; esclusi per soglia degenere: {', '.join(escl)}" if escl else "") + ".\n")
    L.append(f"- **Anomale classificate normali da almeno {k_min} backbone su {nb}** ({len(missed)}): "
             f"{lst(missed, 'trovata') or 'nessuna'}.\n")
    if missed:
        mm = Counter(x["motivo_fn_prevalente"] for x in missed).most_common()
        L.append("  Motivo prevalente: " + ", ".join(f"{c.replace('_', ' ')} {v}" for c, v in mm) + ".\n")
    L.append(f"- **Anomale trovate da almeno {k_min} backbone su {nb}** ({len(found)}): "
             f"{lst(found, 'trovata') or 'nessuna'}.\n")
    L.append(f"- **Normali classificate anomale da almeno {k_min} backbone su {nb}**: {len(recur)} immagini"
             + (f", di cui {sum(bool(x.get('con_bordo')) for x in recur)} con bordo senza dati.\n" if recur else ".\n"))
    if recur:
        cc = Counter(x["categoria_prevalente"] for x in recur).most_common()
        L.append("  Categoria prevalente: " + ", ".join(f"{c.replace('_', ' ')} {v}" for c, v in cc) + ".\n")
    for x in recur:
        x["frac_nodata_pct"] = 100 * x["frac_nodata_img"] if fin(x.get("frac_nodata_img")) else np.nan
        x["fp_su"] = f"{x['n_backbone_FP']}/{x['n_backbone_presenti']}"
        x["cat"] = x["categoria_prevalente"].replace("_", " ")
    if recur:
        L.append("\n" + md_table(recur[:args.n_tabella], [("id", "ID", -1), ("scena", "Scena", -1),
                                                          ("frac_nodata_pct", "% pixel senza dati", 1),
                                                          ("fp_su", "Backbone che la classificano anomala", -1),
                                                          ("score_su_soglia_medio", "Score / soglia (media)", 2),
                                                          ("cat", "Categoria prevalente", -1)]))
    bord = [f"{n} {per_bb[n]['summ']['fp_con_bordo']}/{per_bb[n]['summ']['fp_descritti']}" for n in cmp_bbs
            if per_bb[n]["summ"]["fp_descritti"]]
    if bord:
        L.append(f"\nNormali classificate anomale con bordo senza dati / FP descritti: {', '.join(bord)}"
                 + (f", contro il {100 * ref['frac_con_bordo']:.1f}% atteso se il bordo non contasse (campione "
                    f"di {ref['n']} normali).\n" if ref.get("n") else ".\n"))
    L.append("\n**Motivi e categorie per backbone** (`riepilogo_motivi.csv`):\n\n")
    mot_cmp = [x for x in mot if x["backbone"] in cmp_bbs]
    L.append("Falsi negativi, motivo suggerito:\n\n")
    L.append(md_table(mot_cmp, [("backbone", "Backbone", -1), ("fn", "FN", 0),
                                ("fn_visto_ma_diluito", "visto ma diluito", 0),
                                ("fn_nuvole_o_senza_dati_sul_fuoco", "nuvole/senza dati sul fuoco", 0),
                                ("fn_immagine_in_parte_senza_dati", "immagine in parte senza dati", 0),
                                ("fn_segnale_debole", "segnale debole", 0), ("fn_piccolo_non_visto", "piccolo", 0),
                                ("fn_grande_non_visto", "grande", 0)]))
    L.append("\nFalsi positivi, categoria suggerita:\n\n")
    L.append(md_table(mot_cmp, [("backbone", "Backbone", -1), ("fp", "FP", 0),
                                ("fp_GT_non_vuota", "GT non vuota", 0),
                                ("fp_POST_buia", "POST buia", 0),
                                ("fp_possibile_fuoco_non_in_GT", "fuoco non in GT?", 0),
                                ("fp_bordo_senza_dati", "bordo", 0), ("fp_PRE_buia", "PRE buia", 0),
                                ("fp_acqua", "acqua", 0), ("fp_neve", "neve", 0),
                                ("fp_nuvole_POST", "nuvole POST", 0), ("fp_foschia_o_fumo_POST", "foschia/fumo", 0),
                                ("fp_PRE_nuvolosa_o_ombre_POST", "PRE nuvolosa/ombre", 0),
                                ("fp_coppia_non_corrispondente", "PRE e POST scorrelate", 0),
                                ("fp_cambiamento_tipo_bruciato", "cambiamento", 0),
                                ("fp_scena_intera_diversa", "scena intera", 0), ("fp_altro", "altro", 0),
                                ("fp_non_descritta", "non descritte", 0)]))
    if ref.get("flag"):
        L.append(f"\nCaratteristiche delle normali classificate anomale (% dei FP descritti) a confronto con un "
                 f"campione casuale di {ref['n']} normali del TEST:\n\n")
        tr = []
        for n in cmp_bbs:
            ss = per_bb[n]["summ"]
            if not ss["fp_descritti"]:
                continue
            row = {"bb": n, "nfp": ss["fp_descritti"]}
            row.update({k: 100 * v if fin(v) else np.nan for k, v in ss["fp_flag"].items()})
            tr.append(row)
        row = {"bb": "normali a caso", "nfp": ref["n"]}
        row.update({k: 100 * v if fin(v) else np.nan for k, v in ref["flag"].items()})
        tr.append(row)
        L.append(md_table(tr, [("bb", "Backbone", -1), ("nfp", "Immagini", 0)] +
                          [(k, FLAG_SHORT[k], 1) for k in FLAGS]))
    L.append(f"\n![confronto]({fig_cmp})\n\n![motivi FN](fig_motivi_fn.png)\n\n![categorie FP](fig_categorie_fp.png)\n\n"
             "![anomale mancate da tutti](mosaico_anomale_mancate_da_tutti.png)\n\n"
             "![normali FP ricorrenti](mosaico_normali_fp_ricorrenti.png)\n")
    L.append("\n_Categorie e motivi sono suggerimenti automatici (regole in testa a "
             "`segmentazione/report_immagine_floga_activefire.py`): vanno controllati sulle figure; la colonna "
             "`categoria` dei CSV e' da compilare a mano._\n")
    md = out_root / f"capitolo3_{args.dataset}.md"
    md.write_text("\n".join(L), encoding="utf-8")
    (out_root / "riferimento_campioni.json").write_text(json.dumps(ref, indent=2, default=float), encoding="utf-8")
    log(f"[OK] {cfg['nome']}: output in {out_root} (capitolo: {md.name}) in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()

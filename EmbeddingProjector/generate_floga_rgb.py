"""
Genera immagini RGB (.png) dai tensori raw FLOGA (.pt) e aggiorna la colonna
`image_path` in TUTTI i CSV della UMAP (uno per backbone).

Fix applicati:
  - ONLY_ANOMALIES = False  -> genera RGB per TUTTI i campioni
  - valid_mask             -> ignora pixel nodata (tutti zero) nel percentile
                              cosi' le immagini parziali non escono nere
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

CSV_PATHS = [
    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/anysat/embedding_metadata_floga_finetuned.csv",
    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/hyperfree/embedding_metadata_floga_finetuned.csv",
    "/data/datasets/ndepalma/EmbeddingProjector/streamlit_data/copernicus/embedding_metadata_floga_finetuned.csv",
]

RGB_OUT_DIR = "/data/datasets/ndepalma/EmbeddingProjector/RGB_floga"

FLOGA_DIRS = {
    "pre":  "/data/datasets/FLOGA/FLOGA_PRE",
    "post": "/data/datasets/FLOGA/FLOGA_POST",
}
FLOGA_ROOT = "/data/datasets/FLOGA"

# ✅ FIX 1: genera per TUTTI (anomali + normali)
ONLY_ANOMALIES = False

RGB_BANDS = [2, 1, 0]   # R=B4, G=B3, B=B2
P_LOW, P_HIGH = 2, 98

os.makedirs(RGB_OUT_DIR, exist_ok=True)
_recursive_index = None


def candidate_names(label: str):
    names = [label]
    for suf in ("_pre", "_post"):
        if label.endswith(suf):
            names.append(label[: -len(suf)])
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def build_recursive_index():
    global _recursive_index
    if _recursive_index is not None or not FLOGA_ROOT:
        return
    _recursive_index = {}
    for p in glob.iglob(os.path.join(FLOGA_ROOT, "**", "*.pt"), recursive=True):
        _recursive_index[os.path.splitext(os.path.basename(p))[0]] = p


def find_pt_path(label: str, tried: list):
    if label.endswith("_pre"):
        dirs = [FLOGA_DIRS["pre"]]
    elif label.endswith("_post"):
        dirs = [FLOGA_DIRS["post"]]
    else:
        dirs = list(FLOGA_DIRS.values())

    for d in dirs:
        for name in candidate_names(label):
            p = os.path.join(d, name + ".pt")
            tried.append(p)
            if os.path.exists(p):
                return p

    build_recursive_index()
    if _recursive_index:
        for name in candidate_names(label):
            if name in _recursive_index:
                return _recursive_index[name]
    return None


def load_chw(pt_path: str) -> torch.Tensor:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)

    if isinstance(obj, dict):
        for k in ("image", "img", "data", "S2", "s2", "x", "input"):
            if k in obj and torch.is_tensor(obj[k]):
                obj = obj[k]
                break
        else:
            tensors = [v for v in obj.values() if torch.is_tensor(v)]
            if not tensors:
                raise ValueError("dict senza tensori")
            obj = tensors[0]

    t = obj if torch.is_tensor(obj) else torch.as_tensor(obj)
    t = t.float().squeeze()

    if t.ndim == 4:
        t = t[0]
    if t.ndim != 3:
        raise ValueError(f"shape inattesa {tuple(t.shape)}")

    if t.shape[-1] in (3, 4, 9, 10, 12, 13) and t.shape[0] not in (3, 4, 9, 10, 12, 13):
        t = t.permute(2, 0, 1)
    return t


def tensor_to_rgb_png(t: torch.Tensor, out_path: str):
    arr = t.numpy().astype(np.float32)           # [C,H,W]
    if arr.shape[0] <= max(RGB_BANDS):
        raise ValueError(f"solo {arr.shape[0]} canali, servono indici {RGB_BANDS}")

    rgb = arr[RGB_BANDS, :, :]                   # [3,H,W]
    rgb = np.transpose(rgb, (1, 2, 0))           # [H,W,3]

    # ✅ FIX 2: maschera pixel nodata (tutti i canali a zero = fuori scena)
    valid_mask = (rgb.sum(axis=2) != 0)

    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        ch = rgb[:, :, c]
        valid_vals = ch[valid_mask]
        if len(valid_vals) == 0:
            continue
        # percentile calcolato SOLO sui pixel validi
        lo, hi = np.percentile(valid_vals, [P_LOW, P_HIGH])
        if hi <= lo:
            hi = lo + 1.0
        out[:, :, c] = np.clip((ch - lo) / (hi - lo), 0, 1)

    out[~valid_mask] = 0   # mantieni nodata a nero

    Image.fromarray((out * 255).astype(np.uint8), mode="RGB").save(out_path)


# ============================================================
# 1) Raccogli label
# ============================================================
existing_csvs = [p for p in CSV_PATHS if os.path.exists(p)]
if not existing_csvs:
    raise SystemExit("Nessun CSV trovato. Controlla CSV_PATHS.")

labels_to_do = set()
for csv in existing_csvs:
    d = pd.read_csv(csv)
    sel = d[d["anomaly_label"].astype(str).str.strip().isin(["1", "1.0"])] if ONLY_ANOMALIES else d
    labels_to_do.update(sel["label"].astype(str).tolist())

print(f"Label da processare: {len(labels_to_do)} "
      f"({'solo anomali' if ONLY_ANOMALIES else 'tutti (anomali + normali)'})")

# ============================================================
# 2) Genera PNG
# ============================================================
new_paths = {}
missing = 0
tried_examples = []

for label in tqdm(sorted(labels_to_do), desc="RGB"):
    out_png = os.path.join(RGB_OUT_DIR, label + ".png")
    if os.path.exists(out_png):
        new_paths[label] = os.path.abspath(out_png)
        continue

    tried = []
    pt_path = find_pt_path(label, tried)
    if pt_path is None:
        missing += 1
        if len(tried_examples) < 5:
            tried_examples.append((label, tried))
        continue
    try:
        tensor_to_rgb_png(load_chw(pt_path), out_png)
        new_paths[label] = os.path.abspath(out_png)
    except Exception as e:
        missing += 1
        if len(tried_examples) < 5:
            tried_examples.append((label, [f"{pt_path}  ->  ERRORE: {e}"]))

print(f"\nRGB disponibili: {len(new_paths)} | mancanti/falliti: {missing}")

if len(new_paths) == 0 or missing > 0:
    print("\n--- DIAGNOSTICA (primi casi non risolti) ---")
    for label, tried in tried_examples:
        print(f"\nlabel: {label}")
        for t in tried:
            print(f"   provato: {t}")
    print("\nDove stanno i .pt raw:")
    for ev, d in FLOGA_DIRS.items():
        ex = sorted(glob.glob(os.path.join(d, "*.pt")))[:3] if os.path.isdir(d) else []
        print(f"   [{ev}] {d}  ->  {'esempi: ' + str([os.path.basename(x) for x in ex]) if ex else 'CARTELLA VUOTA/INESISTENTE'}")

# ============================================================
# 3) Aggiorna image_path in tutti i CSV
# ============================================================
for csv in existing_csvs:
    d = pd.read_csv(csv)
    d["image_path"] = d["label"].astype(str).map(lambda lb: new_paths.get(lb, ""))
    d.to_csv(csv, index=False)
    n_ok = d["image_path"].astype(bool).sum()
    print(f"Aggiornato {csv}  ->  {n_ok}/{len(d)} con RGB")

print(f"\nFatto. PNG in: {RGB_OUT_DIR}")
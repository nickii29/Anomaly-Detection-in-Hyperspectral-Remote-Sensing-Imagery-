"""
Adattatore: converte UN tile (FLOGA, Active Fire o Active Fire baby) nel formato
che il codice UFFICIALE di Shield si aspetta, dentro la cartella del repo clonato:

    <repo>/dataset/<name>/im1.tif    immagine PRE  (bande x H x W, uint16, GTiff)
    <repo>/dataset/<name>/im2.tif    immagine POST
    <repo>/dataset/<name>/im1.png    RGB del PRE (serve al CRF come guida)
    <repo>/dataset/<name>/GT.png     ground truth (255 = cambiamento, 0 = no)

Poi si lancia il LORO main.py:  python main.py configs/<dataset>.yaml
(con 'dataset: <name>' nel config).

Uso (sul server, in un env con osgeo/gdal + Pillow + numpy + tifffile):
    # FLOGA: primo tile con incendio
    python prepare_tiles.py --dataset floga --repo /home/ndepalma/Shield_repo --only-change
    # Active Fire: un tile specifico
    python prepare_tiles.py --dataset activefire --repo /home/ndepalma/Shield_repo --only-change
    # Active Fire baby: idem
    python prepare_tiles.py --dataset activefire_baby --repo /home/ndepalma/Shield_repo --only-change
    # [MOD-3B] Active Fire GRANDE a 3 bande (B7,B6,B5, da build_activefire_3bands.py): idem
    python prepare_tiles.py --dataset activefire_3b --repo /home/ndepalma/Shield_repo --only-change
    # oppure scegli la chiave:
    python prepare_tiles.py --dataset floga --repo ... --key <base_del_tile>
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image

# ---- percorsi dei dataset (adatta se necessario) --------------------------
FLOGA = dict(pre="/data/datasets/FLOGA/FLOGA_PRE", post="/data/datasets/FLOGA/FLOGA_POST",
             gt="/data/datasets/FLOGA/FLOGA_GT", n_bands=9, rgb=(2, 1, 0),
             csv="/data/datasets/ndepalma/new_split/images_test_semisupervised.csv")
ACTIVEFIRE = dict(root="/data/datasets/ndepalma/new_split_activefire",
                  csv="/data/datasets/ndepalma/new_split_activefire/images_test_semisupervised.csv",
                  masks="/data/datasets/ActiveFire/*_masks", n_bands=8, rgb=(3, 2, 1),
                  gt_method="intersection")
# [MOD-3B] Active Fire GRANDE ridotto a 3 bande (build_activefire_3bands.py):
# stessi tile, stesso test CSV (copia identica) e stesse maschere di ACTIVEFIRE,
# ma i .tif hanno solo [B7, B6, B5] = [SWIR2, SWIR1, NIR], cioe' le bande di
# Active Fire baby nello stesso ordine (B12, B11, B8A in nomi S2). Valori in DN
# come ACTIVEFIRE, senza riscalatura: main.py di Shield standardizza ogni banda
# con media/std del pre, quindi la scala non conta. rgb=(0,1,2) = falso colore
# SWIR2/SWIR1/NIR come baby: con 3 bande l'RGB non c'e' (conta solo se
# patch_size > 1, perche' solo allora main.py applica il CRF guidato da im1.png).
# disk_bands=3: load_tif si ferma se un .tif non ha 3 bande (con root puntato
# per sbaglio alla versione a 10 bande prenderebbe B1, B2, B3).
ACTIVEFIRE_3B = dict(root="/data/datasets/ndepalma/new_split_activefire_3b",
                     csv="/data/datasets/ndepalma/new_split_activefire_3b/images_test_semisupervised.csv",
                     masks=ACTIVEFIRE["masks"], n_bands=3, disk_bands=3, rgb=(0, 1, 2),
                     gt_method=ACTIVEFIRE["gt_method"])
# Active Fire "baby" (B12, B11, B8A -- 3 bande, scene Landsat "LC08_..." nonostante
# la nomenclatura delle bande): letto DIRETTAMENTE da manifest.csv (root sotto),
# che ha gia' per ogni sample_key sia le immagini (.bin float32 [3,256,256],
# riflettanza ~0-1) sia la maschera pixel-level (.bin float32 [256,256]) sia
# l'etichetta whole-image (has_burnt) -- niente bisogno della cartella convertita
# "FLOGA-style" (new_split_activefire_baby), che infatti NON portava le maschere.
# Non tutti i sample hanno il pre (colonna has_pre): si usano solo quelli che ce
# l'hanno. rgb=(0,1,2) = falso colore SWIR2/SWIR1/NIR (B12,B11,B8A), usato solo
# come guida spaziale per il CRF, non e' un vero RGB (idem per ACTIVEFIRE sopra).
ACTIVEFIRE_BABY = dict(root="/data/datasets/ActiveFire_baby",
                        manifest="/data/datasets/ActiveFire_baby/manifest.csv",
                        n_bands=3, rgb=(0, 1, 2), h=256, w=256, split="test",
                        reflectance_scale=10000.0)  # riflettanza (~0-1) -> DN-like, stesso ordine
                                                     # di grandezza di FLOGA/Active Fire (altrimenti
                                                     # write_tif la arrotonderebbe tutta a 0 in uint16)


# ---- lettura ---------------------------------------------------------------
def load_pt(p):
    import torch
    t = torch.load(p, map_location="cpu")
    return t.float().numpy() if hasattr(t, "numpy") else np.asarray(t, dtype=np.float32)


def load_tif(p, n_bands, expect=None):
    import tifffile
    a = np.asarray(tifffile.imread(p)).astype(np.float32)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[0] > a.shape[-1]:
        a = np.moveaxis(a, -1, 0)
    # [MOD-3B] expect = bande attese SU DISCO (None = nessun controllo, come prima)
    if expect is not None and a.shape[0] != expect:
        raise ValueError(f"{p}: {a.shape[0]} bande su disco, attese {expect}")
    return a[:n_bands]


def load_gt(p):
    if str(p).endswith(".pt"):
        m = load_pt(p)
    else:
        import tifffile
        m = np.asarray(tifffile.imread(p))
    m = np.squeeze(m)
    if m.ndim == 3:
        m = m[0] if m.shape[0] <= m.shape[-1] else m[..., 0]
    return (m > 0).astype(np.uint8)


# ---- scrittura nel formato del repo ---------------------------------------
def write_tif(img, path):
    """img [C,H,W] -> TIFF multibanda uint16 (letto dall'imread patchato con tifffile)."""
    import tifffile
    arr = np.clip(img, 0, 65535).astype(np.uint16)   # [C,H,W]
    tifffile.imwrite(str(path), arr)


def write_rgb(img, path, rgb_idx):
    r, g, b = rgb_idx
    st = np.stack([img[r], img[g], img[b]], axis=-1).astype(np.float32)
    lo, hi = np.percentile(st, 2), np.percentile(st, 98)
    st = np.clip((st - lo) / (hi - lo + 1e-6), 0, 1) * 255
    Image.fromarray(st.astype(np.uint8)).save(path)


def write_gt(gt01, path):
    Image.fromarray((gt01 * 255).astype(np.uint8)).save(path)   # grayscale 0/255


# ---- selezione del tile ----------------------------------------------------
def pick_floga(key, only_change):
    d = FLOGA
    pres = {Path(f).name[:-len("_pre.pt")]: f for f in glob.glob(d["pre"] + "/*_pre.pt")}
    keys = [key] if key else sorted(pres)
    for k in keys:
        pp, qp = pres.get(k), os.path.join(d["post"], k + "_post.pt")
        gp = os.path.join(d["gt"], k + "_mask.pt")
        if not (pp and os.path.exists(qp) and os.path.exists(gp)):
            continue
        gt = load_gt(gp)
        if only_change and not gt.any():
            continue
        return k, load_pt(pp)[:d["n_bands"]], load_pt(qp)[:d["n_bands"]], gt, d["rgb"]
    raise SystemExit("Nessun tile FLOGA adatto trovato")


def pick_activefire(key, only_change, method, d=None):
    # [MOD-3B] d = ACTIVEFIRE (default, come prima) oppure ACTIVEFIRE_3B
    d = ACTIVEFIRE if d is None else d
    rows = list(csv.DictReader(open(d["csv"])))
    bykey = {}
    for r in rows:
        base = r["sample_name"].replace("_pre", "").replace("_post", "")
        tag = "pre" if r["folder"].endswith("PRE") else "post"
        bykey.setdefault(base, {})[tag] = (r["sample_name"], r["folder"], str(r.get("label")))
    keys = [key] if key else sorted(bykey)
    for k in keys:
        v = bykey.get(k, {})
        if "pre" not in v or "post" not in v:
            continue
        pp = os.path.join(d["root"], v["pre"][1], v["pre"][0] + ".tif")
        qp = os.path.join(d["root"], v["post"][1], v["post"][0] + ".tif")
        if not (os.path.exists(pp) and os.path.exists(qp)):
            continue
        patch = k.split("_")[-1]; scene = "_".join(k.split("_")[:-1])
        cand = glob.glob(f"{d['masks']}/{scene}_{method}_{patch}.tif")
        gt = load_gt(cand[0]) if cand else None
        if only_change and (gt is None or not gt.any()):
            continue
        if gt is None:
            gt = np.zeros((256, 256), np.uint8)
        ex = d.get("disk_bands")  # [MOD-3B] None per ACTIVEFIRE
        return k, load_tif(pp, d["n_bands"], ex), load_tif(qp, d["n_bands"], ex), gt, d["rgb"]
    raise SystemExit("Nessun tile Active Fire adatto trovato")


def pick_activefire_3b(key, only_change, method):
    """[MOD-3B] Come pick_activefire, ma dai .tif a 3 bande (B7, B6, B5)."""
    return pick_activefire(key, only_change, method, d=ACTIVEFIRE_3B)


def check_activefire_3b():
    """[MOD-3B] Controllo veloce prima di un batch: il CSV c'e' e il primo tile
    ha davvero 3 bande. Si ferma subito invece di far fallire tile per tile."""
    d = ACTIVEFIRE_3B
    if not os.path.isfile(d["csv"]):
        raise SystemExit(f"[ERRORE] manca {d['csv']}: crea prima il dataset con "
                         f"build_activefire_3bands.py (--splits test basta per Shield)")
    for r in csv.DictReader(open(d["csv"])):
        p = os.path.join(d["root"], r["folder"], r["sample_name"] + ".tif")
        if os.path.exists(p):
            try:
                load_tif(p, d["n_bands"], expect=d["disk_bands"])
            except ValueError as e:
                raise SystemExit(f"[ERRORE] {e}") from None
            print(f"[OK] activefire_3b: {p} ha {d['disk_bands']} bande")
            return
    raise SystemExit(f"[ERRORE] nessun .tif del CSV trovato sotto {d['root']}")


def _read_bin(path, shape):
    """Legge un .bin raw float32 (stesso formato di build_activefire_baby_split.py)
    e lo rimodella nella shape attesa."""
    a = np.fromfile(path, dtype=np.float32)
    n = 1
    for s in shape:
        n *= s
    if a.size != n:
        raise ValueError(f"{path}: {a.size} float32, attesi {shape}")
    return a.reshape(shape)


_BABY_MANIFEST_CACHE = None


def _load_baby_manifest():
    """Legge manifest.csv una volta sola, filtrato allo split richiesto
    (ACTIVEFIRE_BABY['split'], default 'test') e ai soli sample con il pre
    disponibile (has_pre==1) -- non tutti i sample ce l'hanno, e senza pre non
    si puo' fare change/anomaly detection (serve sia pre che post)."""
    global _BABY_MANIFEST_CACHE
    if _BABY_MANIFEST_CACHE is None:
        d = ACTIVEFIRE_BABY
        rows = list(csv.DictReader(open(d["manifest"])))
        rows = [r for r in rows if r["split"] == d["split"] and r.get("has_pre") == "1"]
        _BABY_MANIFEST_CACHE = {r["sample_key"]: r for r in rows}
    return _BABY_MANIFEST_CACHE


def pick_activefire_baby(key, only_change):
    """Active Fire 'baby' (B12,B11,B8A, 3 bande, scene Landsat): a differenza di
    quanto pensavo inizialmente, HA la maschera pixel-level (colonna mask_path
    del manifest, .bin float32 [256,256], binarizzata qui con >0 come load_gt
    per floga/activefire -- eventuali pixel "ignore" (vedi colonna has_ignore
    del manifest) finiscono trattati come cambiamento, stessa semplificazione
    gia' usata per gli altri due dataset). Le immagini sono riflettanza ~0-1:
    vengono riscalate (*reflectance_scale) prima di tornare, cosi' write_tif
    (che si aspetta valori DN-like per il cast a uint16) non le azzera tutte."""
    d = ACTIVEFIRE_BABY
    bykey = _load_baby_manifest()
    keys = [key] if key else sorted(bykey)
    for k in keys:
        row = bykey.get(k)
        if row is None:
            continue
        pp = os.path.join(d["root"], row["pre_image_path"])
        qp = os.path.join(d["root"], row["image_path"])
        mp = os.path.join(d["root"], row["mask_path"])
        if not (os.path.exists(pp) and os.path.exists(qp) and os.path.exists(mp)):
            continue
        label = row.get("has_burnt", "0")
        if only_change and label != "1":
            continue
        shape = (d["n_bands"], d["h"], d["w"])
        pre = _read_bin(pp, shape) * d["reflectance_scale"]
        post = _read_bin(qp, shape) * d["reflectance_scale"]
        mraw = _read_bin(mp, (d["h"], d["w"]))
        gt = (mraw > 0).astype(np.uint8)
        return k, pre, post, gt, d["rgb"]
    raise SystemExit("Nessun tile Active Fire baby adatto trovato (con pre disponibile)")


def _keys_from_csv(csv_path, n_change, n_normal, seed=0):
    """Legge un test-split CSV (sample_name, folder, label) e ritorna chiavi
    (base senza _pre/_post) bilanciate: n_change con label post=1, n_normal con 0."""
    import random
    rows = list(csv.DictReader(open(csv_path)))
    bykey = {}
    for r in rows:
        base = r["sample_name"].replace("_pre", "").replace("_post", "")
        tag = "pre" if r["folder"].upper().endswith("PRE") else "post"
        bykey.setdefault(base, {})[tag] = str(r.get("label"))
    keys = [k for k, v in bykey.items() if "pre" in v and "post" in v]
    random.Random(seed).shuffle(keys)
    chg, nrm = [], []
    for k in keys:
        if len(chg) >= n_change and len(nrm) >= n_normal:
            break
        label = bykey[k]["post"]
        if label == "1" and len(chg) < n_change:
            chg.append(k)
        elif label == "0" and len(nrm) < n_normal:
            nrm.append(k)
    return chg + nrm, len(chg), len(nrm)


def list_floga_keys(n_change, n_normal, seed=0):
    # usa lo STESSO test split dei backbone, per un confronto coerente
    return _keys_from_csv(FLOGA["csv"], n_change, n_normal, seed)


def list_activefire_keys(n_change, n_normal, method, seed=0):
    # stesso test split usato per i backbone
    return _keys_from_csv(ACTIVEFIRE["csv"], n_change, n_normal, seed)


def list_activefire_3b_keys(n_change, n_normal, method, seed=0):
    # [MOD-3B] CSV identico a quello di ACTIVEFIRE -> STESSE tile di
    # list_activefire_keys a parita' di n_change / n_normal / seed
    return _keys_from_csv(ACTIVEFIRE_3B["csv"], n_change, n_normal, seed)


def list_activefire_baby_keys(n_change, n_normal, seed=0):
    """Chiavi bilanciate (n_change con has_burnt=1, n_normal con 0) dallo split
    'test' del manifest, tra i soli sample con il pre disponibile (stesso filtro
    di _load_baby_manifest/pick_activefire_baby)."""
    import random
    bykey = _load_baby_manifest()
    keys = sorted(bykey)
    random.Random(seed).shuffle(keys)
    chg, nrm = [], []
    for k in keys:
        if len(chg) >= n_change and len(nrm) >= n_normal:
            break
        label = bykey[k].get("has_burnt", "0")
        if label == "1" and len(chg) < n_change:
            chg.append(k)
        elif label == "0" and len(nrm) < n_normal:
            nrm.append(k)
    return chg + nrm, len(chg), len(nrm)


_LABEL_CACHE = {}


def get_label(dataset, key):
    """Ritorna l'etichetta whole-image (0/1) dal CSV di split per una chiave
    -- la STESSA colonna 'label' che leggono anche image_level_metrics.py
    (PatchCore) e image_level_metrics_subspace.py (SubspaceAD), cosi' un
    eventuale AUROC a livello immagine per Shield usa esattamente la stessa
    definizione di 'anomalo' degli altri due metodi. None se la chiave non
    e' nel CSV (non dovrebbe succedere: le chiavi vengono sempre pescate da
    li'). Il CSV/manifest viene letto una volta sola per dataset e tenuto in
    cache (per activefire_baby riusa la cache del manifest, _load_baby_manifest)."""
    if dataset == "activefire_baby":
        row = _load_baby_manifest().get(key)
        if row is None:
            return None
        lbl = row.get("has_burnt")
        return int(lbl) if lbl not in (None, "", "None") else None

    csv_path = {"floga": FLOGA["csv"], "activefire": ACTIVEFIRE["csv"],
                "activefire_3b": ACTIVEFIRE_3B["csv"]}[dataset]  # [MOD-3B]
    if csv_path not in _LABEL_CACHE:
        rows = list(csv.DictReader(open(csv_path)))
        bykey = {}
        for r in rows:
            base = r["sample_name"].replace("_pre", "").replace("_post", "")
            tag = "pre" if r["folder"].upper().endswith("PRE") else "post"
            bykey.setdefault(base, {})[tag] = str(r.get("label"))
        _LABEL_CACHE[csv_path] = bykey
    v = _LABEL_CACHE[csv_path].get(key, {})
    lbl = v.get("post")
    return int(lbl) if lbl not in (None, "", "None") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["floga", "activefire", "activefire_baby",
                                          "activefire_3b"], required=True)  # [MOD-3B]
    ap.add_argument("--repo", required=True, help="cartella del repo Shield clonato")
    ap.add_argument("--name", default=None, help="nome cartella dataset (default: <dataset>_run)")
    ap.add_argument("--key", default=None, help="chiave del tile (default: primo con incendio)")
    ap.add_argument("--only-change", action="store_true")
    ap.add_argument("--gt-method", default=ACTIVEFIRE["gt_method"])
    args = ap.parse_args()

    name = args.name or f"{args.dataset}_run"
    out = Path(args.repo) / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "floga":
        key, pre, post, gt, rgb = pick_floga(args.key, args.only_change)
    elif args.dataset == "activefire":
        key, pre, post, gt, rgb = pick_activefire(args.key, args.only_change, args.gt_method)
    elif args.dataset == "activefire_3b":  # [MOD-3B]
        key, pre, post, gt, rgb = pick_activefire_3b(args.key, args.only_change, args.gt_method)
    else:
        key, pre, post, gt, rgb = pick_activefire_baby(args.key, args.only_change)

    write_tif(pre, out / "im1.tif")
    write_tif(post, out / "im2.tif")
    write_rgb(pre, out / "im1.png", rgb)
    write_gt(gt, out / "GT.png")

    print(f"[OK] tile '{key}' scritto in {out}")
    print(f"     im1.tif/im2.tif: {pre.shape[0]} bande {pre.shape[1]}x{pre.shape[2]}")
    print(f"     pixel di cambiamento nella GT: {int(gt.sum())}")
    print(f"\nOra lancia il LORO codice:  cd {args.repo} && python main.py configs/{args.dataset}.yaml")


if __name__ == "__main__":
    main()

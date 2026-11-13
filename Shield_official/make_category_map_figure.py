"""
Genera in automatico la figura di confronto "Foto | Category map (K-means
grezza) | Category map (rifinita CRF) | Ground truth | Predizione Shield"
per FLOGA e Active Fire, scegliendo da sola tile "sane" per ciascun dataset
(scarta tile con troppi dati mancanti o quasi completamente uniformi, come
tile ai bordi del sensore o sopra acqua/nuvola piatta -- non buoni esempi
per mostrare le categorie, anche se Shield le processerebbe comunque senza
errori).

Le colonne 2-3 (category map) mostrano il TIPO DI TERRENO di ogni punto,
calcolato SOLO sull'immagine pre-disastro (land-cover, non anomalia: non
c'e' quindi motivo che una categoria fissa coincida con la zona colpita).
Le colonne 4-5 mostrano invece il confronto che conta per capire se Shield
"funziona": la ground truth (bianco = pixel di cambiamento) contro la sua
predizione finale, colorata come in Fig. 8/10 del paper e in
make_qualitative_figure.py (bianco=TP, nero=TN, rosso=FP, verde=FN),
insieme all'F1 pixel-level di quella tile.

Non tocca il metodo Shield: riusa solo prepare_tiles.py e le funzioni di
lettura output di run_shield_batch.py (stesso repo), e lancia main.py
ufficiale, invariato, come sottoprocesso -- esattamente come
run_shield_batch.py e make_qualitative_figure.py.

Uso (dentro il repo clonato, env shield attivo):
    python make_category_map_figure.py --pool 15
    python make_category_map_figure.py --pool 15 --cpu   # per non contendere la
                                                            # GPU con un batch
                                                            # run_shield_batch.py
                                                            # gia' in corso

Output: category_map_figure.png nella cartella corrente.
"""
from __future__ import annotations
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import prepare_tiles as P
from run_shield_batch import resize_nn, read_pred_and_anom


def is_degenerate(pre, nodata_max=0.05, std_min=0.0):
    """Scarta tile con troppi pixel a zero (dati mancanti, convenzione
    standard per il nodata nei GeoTIFF) o troppo uniformi (deviazione
    standard sotto std_min, disattivato di default: 0.0 = nessun controllo,
    utile solo se incontri tile piatte-ma-non-zero, es. acqua/nuvola)."""
    arr = np.asarray(pre, dtype=np.float32)
    nodata_frac = float(np.mean(np.all(arr == 0, axis=0))) if arr.ndim == 3 else float(np.mean(arr == 0))
    std = float(np.std(arr))
    return (nodata_frac > nodata_max) or (std < std_min)


def tp_tn_fp_fn_image(pred, gt):
    """Bianco=TP, nero=TN, rosso=FP, verde=FN -- stessa legenda di Fig. 8/10
    del paper e di make_qualitative_figure.py."""
    h, w = gt.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    tp = pred & gt; tn = (~pred) & (~gt); fp = pred & (~gt); fn = (~pred) & gt
    img[tp] = [255, 255, 255]
    img[tn] = [0, 0, 0]
    img[fp] = [220, 0, 0]
    img[fn] = [0, 180, 0]
    return img


def na_placeholder(shape, text="N/A"):
    """Placeholder grigio con scritta, usato quando Shield non ha prodotto
    una mappa binaria finale per la tile (raro: es. soglia degenere). Non usa
    'anchor' di ImageDraw (non disponibile su Pillow piu' vecchie), calcola
    la posizione a mano con textbbox/textsize."""
    h, w = shape
    img = Image.new("RGB", (w, h), (210, 210, 210))
    d = ImageDraw.Draw(img)
    try:
        l, t, r, b = d.textbbox((0, 0), text)
        tw, th = r - l, b - t
    except AttributeError:
        tw, th = d.textsize(text)
    d.text(((w - tw) / 2, (h - th) / 2), text, fill=(80, 80, 80))
    return np.asarray(img)


def run_one_tile(dataset, repo, cfg_path, key, gt_method, env, timeout, force_device, nodata_max, std_min,
                  collect_dir, tile_idx):
    """Prepara + lancia Shield UFFICIALE su UNA tile. Ritorna un dict con i
    percorsi di foto/category-map, oppure None se la tile e' degenere
    (controllo fatto PRIMA di lanciare Shield, per non sprecare tempo di
    calcolo) o se Shield fallisce/va in timeout.

    IMPORTANTE: la cartella di lavoro (dataset/<name>/ e experiments/.../visual/)
    e' condivisa/riusata da TUTTE le tile dello stesso dataset (una alla volta,
    non in parallelo come i worker di run_shield_batch.py). Quindi appena Shield
    ha finito, i file vanno copiati SUBITO in una posizione stabile e unica
    (collect_dir), altrimenti la tile successiva li sovrascrive prima che la
    figura finale venga costruita."""
    cfg = yaml.safe_load(open(cfg_path))
    name, ps, nc, epoch = cfg["dataset"], cfg["patch_size"], cfg["n_clusters"], cfg["epoch"]
    out = Path(repo) / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)
    visual = Path(repo) / "experiments" / f"experiments_{name}_p{ps}_c{nc}" / "visual"

    try:
        if dataset == "floga":
            k, pre, post, gt, rgb = P.pick_floga(key, only_change=False)
        else:
            k, pre, post, gt, rgb = P.pick_activefire(key, only_change=False, method=gt_method)
    except SystemExit:
        return None

    if is_degenerate(pre, nodata_max=nodata_max, std_min=std_min):
        return None

    run_cfg_path = cfg_path
    if force_device:
        cfg = dict(cfg)
        cfg["device"] = force_device
        run_cfg_path = str(Path(cfg_path).with_name(f"{Path(cfg_path).stem}_{force_device}.yaml"))
        with open(run_cfg_path, "w") as f:
            yaml.safe_dump(cfg, f)

    P.write_tif(pre, out / "im1.tif"); P.write_tif(post, out / "im2.tif")
    P.write_rgb(pre, out / "im1.png", rgb); P.write_gt(gt, out / "GT.png")

    for f in glob.glob(str(out / "im1_*")) + glob.glob(str(out / "im2_*")):
        os.remove(f)
    if visual.exists():
        for f in glob.glob(str(visual / "*")):
            os.remove(f)

    try:
        subprocess.run([sys.executable, "main.py", "--config", run_cfg_path],
                       cwd=repo, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None

    raws = sorted(glob.glob(str(visual / "pre_epoch_*_RGB.png")),
                  key=lambda p: int(Path(p).stem.split("_")[2]))
    if not raws:
        return None
    raw_path = raws[-1]
    refine_path = raw_path.replace(".png", "_refine.png")
    if not os.path.exists(refine_path):
        refine_path = raw_path

    # Predizione finale di Shield (mappa binaria a scala pixel, dopo soglia +
    # rifinitura CRF) confrontata con la GT -- e' il confronto che dice se il
    # metodo "funziona", a differenza della category map (che e' solo il tipo
    # di terreno pre-disastro, vedi docstring del modulo).
    gtb = gt.astype(bool)
    pred, _anom = read_pred_and_anom(visual, epoch)
    f1 = None
    if pred is not None:
        pred_r = resize_nn(pred, gtb.shape).astype(bool)
        tp = int(np.sum(pred_r & gtb)); fp = int(np.sum(pred_r & ~gtb)); fn = int(np.sum(~pred_r & gtb))
        prec = 100 * tp / (tp + fp) if (tp + fp) else 0.0
        rec = 100 * tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        pred_img = tp_tn_fp_fn_image(pred_r, gtb)
    else:
        pred_img = na_placeholder(gtb.shape)

    # Copia SUBITO i file in una cartella dedicata e con nome unico (indice +
    # key sanitizzata), cosi' la prossima tile dello stesso dataset puo'
    # sovrascrivere in tranquillita' la cartella di lavoro condivisa senza
    # perdere quello che abbiamo appena trovato. Include anche la GT (scritta
    # da prepare_tiles.py in out/GT.png, PRIMA di lanciare Shield) e la
    # predizione finale, calcolata sopra e salvata subito qui (non esiste
    # come file del repo, la costruiamo noi da pred+gt).
    safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(k))
    stable_photo = collect_dir / f"{dataset}_{tile_idx:02d}_{safe_key}_photo.png"
    stable_raw = collect_dir / f"{dataset}_{tile_idx:02d}_{safe_key}_raw.png"
    stable_refine = collect_dir / f"{dataset}_{tile_idx:02d}_{safe_key}_refine.png"
    stable_gt = collect_dir / f"{dataset}_{tile_idx:02d}_{safe_key}_gt.png"
    stable_pred = collect_dir / f"{dataset}_{tile_idx:02d}_{safe_key}_pred.png"
    shutil.copy2(out / "im1.png", stable_photo)
    shutil.copy2(raw_path, stable_raw)
    shutil.copy2(refine_path, stable_refine)
    shutil.copy2(out / "GT.png", stable_gt)
    Image.fromarray(pred_img).save(stable_pred)

    gt_pixels = int(np.count_nonzero(np.asarray(Image.open(stable_gt))))
    return {"key": k, "photo": str(stable_photo), "raw": str(stable_raw), "refine": str(stable_refine),
            "gt": str(stable_gt), "gt_pixels": gt_pixels, "pred": str(stable_pred), "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--pool", type=int, default=15,
                     help="quante tile provare per dataset finche' non ne trova una sana (default 15)")
    ap.add_argument("--gt-method", default="intersection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile-timeout", type=int, default=180)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--cpu", action="store_true",
                     help="usa la CPU invece della GPU, per non contendere risorse con un "
                          "batch run_shield_batch.py gia' in corso sulla stessa scheda")
    ap.add_argument("--nodata-max", type=float, default=0.05,
                     help="scarta la tile se piu' di questa frazione di pixel e' esattamente "
                          "zero su tutte le bande (dati mancanti). Default 0.05 (5%%).")
    ap.add_argument("--std-min", type=float, default=0.0,
                     help="scarta la tile se la deviazione standard dei valori e' sotto questa "
                          "soglia (tile troppo uniforme). Default 0.0 = disattivato.")
    ap.add_argument("--n-examples", type=int, default=3,
                     help="quante tile sane raccogliere PER DATASET (default 3, quindi fino a 6 "
                          "righe totali nella figura). Continua a provare tile del pool finche' "
                          "non ne trova abbastanza o il pool finisce.")
    args = ap.parse_args()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"GPU selezionata: CUDA_VISIBLE_DEVICES={args.gpu}" + (" (ignorata: --cpu attivo)" if args.cpu else ""))
    env.setdefault("TMPDIR", "/data/datasets/ndepalma/tmp")
    env.setdefault("MPLCONFIGDIR", "/data/datasets/ndepalma/mplconfig")
    os.makedirs(env["TMPDIR"], exist_ok=True); os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)

    # Cartella dedicata dove ogni tile valida viene copiata SUBITO con nome
    # unico (vedi run_one_tile): evita che la tile N+1 di uno stesso dataset
    # sovrascriva l'output della tile N prima che la figura sia costruita.
    collect_dir = Path(args.repo) / "category_map_examples"
    if collect_dir.exists():
        shutil.rmtree(collect_dir)
    collect_dir.mkdir(parents=True, exist_ok=True)

    groups = []  # lista di (label_dataset, [risultati])
    for dataset, label in [("floga", "FLOGA"), ("activefire", "Active Fire")]:
        cfg_path = os.path.join(args.repo, "configs", f"{dataset}.yaml")
        if dataset == "floga":
            keys, nchg, nnrm = P.list_floga_keys(args.pool, 0, seed=args.seed)
        else:
            keys, nchg, nnrm = P.list_activefire_keys(args.pool, 0, args.gt_method, seed=args.seed)

        print(f"\n=== {label}: provo fino a {len(keys)} tile per trovarne {args.n_examples} sane ===")
        found = []
        for i, key in enumerate(keys, 1):
            if len(found) >= args.n_examples:
                break
            r = run_one_tile(dataset, args.repo, cfg_path, key, args.gt_method, env,
                              args.tile_timeout, "cpu" if args.cpu else None,
                              args.nodata_max, args.std_min,
                              collect_dir, len(found) + 1)
            if r is not None:
                print(f"  [{i}/{len(keys)}] {r['key']}: OK ({len(found) + 1}/{args.n_examples})")
                found.append(r)
            else:
                print(f"  [{i}/{len(keys)}] {key}: scartata (degenere o fallita)")
        if len(found) < args.n_examples:
            print(f"  ATTENZIONE: trovate solo {len(found)}/{args.n_examples} tile sane per {label} "
                  f"in {len(keys)} tentativi -- riprova con --pool piu' alto")
        groups.append((label, found))

    groups = [(label, res_list) for label, res_list in groups if res_list]
    if not groups:
        raise SystemExit("Nessuna tile valida trovata per nessun dataset: alza --pool e riprova.")

    # costruisce la lista di righe, con una riga vuota (separatore) tra un dataset e l'altro
    rows = []  # ciascun elemento: None (separatore) oppure (label, res)
    for gi, (label, res_list) in enumerate(groups):
        if gi > 0:
            rows.append(None)
        for res in res_list:
            rows.append((label, res))

    col_titles = ["Foto vera (im1.png)\npre-disastro", "Category map\n(K-means grezza)",
                  "Category map\n(rifinita con CRF)", "Ground truth\n(maschera cambiamento)",
                  "Predizione Shield\n(TP/TN/FP/FN)"]
    n_cols = len(col_titles)
    gt_col, pred_col = n_cols - 2, n_cols - 1
    row_heights = [0.25 if r is None else 4.4 for r in rows]
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(12.5 * n_cols / 3, sum(row_heights)),
                              gridspec_kw={"height_ratios": row_heights})
    if len(rows) == 1:
        axes = axes[None, :]

    title_done = False
    for r, entry in enumerate(rows):
        if entry is None:
            for ax in axes[r]:
                ax.axis("off")
            continue
        label, res = entry
        imgs = [Image.open(res["photo"]), Image.open(res["raw"]), Image.open(res["refine"]),
                Image.open(res["gt"]), Image.open(res["pred"])]
        for c, (ax, img) in enumerate(zip(axes[r], imgs)):
            # la GT e' una maschera binaria in scala di grigi (255 = cambiamento,
            # 0 = normale) -- stessa convenzione di make_qualitative_figure.py.
            # La predizione (ultima colonna) e' gia' un'immagine RGB colorata
            # (tp_tn_fp_fn_image/na_placeholder), niente cmap.
            ax.imshow(img, cmap="gray" if c == gt_col else None)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if not title_done:
                ax.set_title(col_titles[c], fontsize=13)
        title_done = True
        axes[r][0].set_ylabel(f"{label}\n{res['key']}", fontsize=10, fontweight="bold", rotation=90, labelpad=8)
        # percentuale di pixel "anomali" nella GT di questa tile, utile per
        # capire a colpo d'occhio quanto e' rilevante l'evento nella tile
        gt_frac = 100.0 * res["gt_pixels"] / max(1, np.asarray(Image.open(res["gt"])).size)
        axes[r][gt_col].set_xlabel(f"{gt_frac:.1f}% pixel", fontsize=9)
        f1_txt = f"F1={res['f1']:.1f}" if res["f1"] is not None else "N/A"
        axes[r][pred_col].set_xlabel(f1_txt, fontsize=9)

    colors = {"Categoria 0": "#FAE6A0", "Categoria 1": "#009A00", "Categoria 2": "#DC0000", "Categoria 3": "#FFAA00"}
    cat_handles = [mpatches.Patch(facecolor=c, edgecolor="black", label=l) for l, c in colors.items()]
    pred_handles = [mpatches.Patch(facecolor=[1, 1, 1], edgecolor="black", label="True Positive"),
                     mpatches.Patch(facecolor="black", label="True Negative"),
                     mpatches.Patch(facecolor=[220 / 255, 0, 0], label="False Positive"),
                     mpatches.Patch(facecolor=[0, 180 / 255, 0], label="False Negative")]
    fig.legend(handles=cat_handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.012),
               fontsize=11, frameon=False, title="Category map (K-means)", title_fontsize=11)
    fig.legend(handles=pred_handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.025),
               fontsize=11, frameon=False, title="Predizione Shield", title_fontsize=11)
    fig.suptitle("Category map + confronto predizione/GT (n_clusters=4): FLOGA vs Active Fire",
                  fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.02, 0.06, 1, 0.97])
    out_path = "category_map_figure.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSalvata: {out_path} ({len(rows)} righe, {sum(1 for r in rows if r is not None)} tile)")


if __name__ == "__main__":
    main()

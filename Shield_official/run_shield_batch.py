"""
Driver batch: esegue il metodo Shield UFFICIALE su un campione di tile (con
incendio + normali), per FLOGA e/o Active Fire, e calcola le metriche:
  - Precision / Recall / F1  GLOBALI a livello di pixel (come nel codice
    ufficiale, classe "change"), aggregando TP/FP/FN su tutte le tile del batch
  - AUROC medio sulle tile con incendio (metrica senza soglia)

Le tile possono essere processate in parallelo (--workers N > 1): ogni worker
usa una propria cartella dataset/ ed experiments/ isolata (stesso nome del
config, con suffisso _wK), cosi' piu' istanze di main.py girano nello stesso
momento sulla stessa GPU senza sovrascriversi i file a vicenda. Il metodo
Shield (main.py/utils.py/model/) resta identico, invariato: cambia solo
quante istanze indipendenti ne lanciamo in contemporanea. Con --workers 1
(default) il comportamento e' identico alla versione sequenziale originale.

Ogni risultato di tile viene scritto SUBITO su disco in checkpoint_<dataset>.csv
(append, non solo a fine batch). Se il run si interrompe (disconnessione,
crash, riavvio del server), rilanciando lo STESSO comando le tile gia' presenti
nel checkpoint vengono saltate e si riparte da dove ci si era fermati: utile
per run lunghi (giorni) sull'intero test set. --no-resume ignora il checkpoint
esistente senza cancellarlo; --fresh lo cancella e riparte da zero.

Uso (dentro il repo clonato, env shield attivo):
    cd /home/ndepalma/Shield_repo
    python run_shield_batch.py --dataset both --n-change 100 --n-normal 100
    python run_shield_batch.py --dataset both --n-change 500 --n-normal 500 --workers 4

    # solo un dataset / prova rapida:
    python run_shield_batch.py --dataset floga --n-change 20 --n-normal 20

    # se un run si interrompe, stesso comando per riprendere da dove era rimasto:
    python run_shield_batch.py --dataset floga --n-change 130 --n-normal 27530 --workers 4
"""
from __future__ import annotations
import argparse
import copy
import csv
import glob
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import logging
import numpy as np
import yaml
from PIL import Image
import tifffile
from tqdm import tqdm

import prepare_tiles as P

# tifffile stampa un warning non fatale ("parsing GDAL_NODATA tag raised
# ValueError...") quando legge alcuni GeoTIFF di Active Fire con un tag
# GDAL_NODATA scritto in un formato che non riesce a interpretare. Non e'
# un errore (la lettura prosegue comunque, tifffile ignora solo quel tag),
# ma stampato di continuo da 4 worker in parallelo rompe il rendering delle
# barre di tqdm. Lo silenziamo qui (solo il logger di tifffile, non tocca
# nulla del metodo Shield ne' i veri errori/timeout, quelli restano visibili).
logging.getLogger("tifffile").setLevel(logging.ERROR)


# ---------------- metriche ----------------
def resize_nn(a, hw):
    a = np.asarray(a)
    H, W = a.shape
    OH, OW = hw
    ys = (np.arange(OH) * H / OH).astype(int).clip(0, H - 1)
    xs = (np.arange(OW) * W / OW).astype(int).clip(0, W - 1)
    return a[np.ix_(ys, xs)]


def auroc(scores, labels):
    pos = int(labels.sum()); neg = labels.size - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    s = scores[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


# ---------------- lettura output del repo ----------------
def read_pred_and_anom(visual_dir, epoch):
    """Ritorna (pred_binaria[H,W] bool, anomaly[H,W] float) o (None,None)."""
    bmaps = glob.glob(str(visual_dir / "*_binary_map_norm_std_pixel_scale.png"))
    amaps = glob.glob(str(visual_dir / "norm_anomaly_map_epoch_*.tif"))
    if not bmaps:
        return None, None
    b = np.asarray(Image.open(sorted(bmaps)[-1]))
    if b.ndim == 3:
        b = b[..., 0]
    pred = b > 127
    anom = None
    if amaps:
        anom = np.asarray(tifffile.imread(sorted(amaps)[-1])).astype(np.float32)
        anom = np.squeeze(anom)
    return pred, anom


# ---------------- config isolato per-worker ----------------
def make_worker_config(base_cfg_path, worker_id, repo, force_device=None):
    """Scrive un config temporaneo identico al base, con 'dataset' rinominato
    <originale>_w<worker_id>: cosi' ogni worker ha la propria cartella
    dataset/ ed experiments/, senza toccare quella degli altri worker.
    force_device (opzionale, es. 'cpu') sovrascrive il campo 'device' del
    config -- e' un parametro letto da main.py stesso (torch.device(args.device)),
    quindi cambiarlo qui e' una modifica di CONFIGURAZIONE, non dell'algoritmo:
    main.py/utils.py/model/ restano invariati."""
    cfg = yaml.safe_load(open(base_cfg_path))
    cfg = copy.deepcopy(cfg)
    cfg["dataset"] = f"{cfg['dataset']}_w{worker_id}"
    if force_device:
        cfg["device"] = force_device
    tmp_path = Path(repo) / "configs" / f"{Path(base_cfg_path).stem}_w{worker_id}.yaml"
    with open(tmp_path, "w") as f:
        yaml.safe_dump(cfg, f)
    return str(tmp_path), cfg


# ---------------- lavoro su UNA tile (eseguito da un worker) ----------------
def process_one_tile(dataset, repo, worker_cfg_path, worker_cfg, key, gt_method, env, tile_timeout):
    """Prepara + lancia Shield su una tile, dentro la cartella isolata del worker.
    Ritorna un dict con l'esito: status 'ok'/'timeout'/'fail', e se 'ok' anche
    tp/fp/fn/auroc."""
    name = worker_cfg["dataset"]; ps = worker_cfg["patch_size"]
    nc = worker_cfg["n_clusters"]; epoch = worker_cfg["epoch"]
    out = Path(repo) / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)
    visual = Path(repo) / "experiments" / f"experiments_{name}_p{ps}_c{nc}" / "visual"

    try:
        if dataset == "floga":
            k, pre, post, gt, rgb = P.pick_floga(key, only_change=False)
        else:
            k, pre, post, gt, rgb = P.pick_activefire(key, only_change=False, method=gt_method)
    except SystemExit:
        return {"key": key, "status": "fail"}

    P.write_tif(pre, out / "im1.tif"); P.write_tif(post, out / "im2.tif")
    P.write_rgb(pre, out / "im1.png", rgb); P.write_gt(gt, out / "GT.png")
    for f in glob.glob(str(out / "im1_*")) + glob.glob(str(out / "im2_*")):
        os.remove(f)
    if visual.exists():
        for f in glob.glob(str(visual / "*")):
            os.remove(f)

    try:
        subprocess.run([sys.executable, "main.py", "--config", worker_cfg_path],
                       cwd=repo, env=env, capture_output=True, text=True, timeout=tile_timeout)
    except subprocess.TimeoutExpired:
        return {"key": key, "status": "timeout"}

    pred, anom = read_pred_and_anom(visual, epoch)
    if pred is None:
        return {"key": key, "status": "fail"}

    gtb = gt.astype(bool)
    pred_r = resize_nn(pred, gtb.shape).astype(bool)
    tp = int(np.sum(pred_r & gtb)); fp = int(np.sum(pred_r & ~gtb)); fn = int(np.sum(~pred_r & gtb))

    au = None
    if gtb.any() and anom is not None:
        a = resize_nn(anom, gtb.shape).ravel().astype(np.float64)
        a = np.nan_to_num(a, nan=np.nanmin(a[np.isfinite(a)]) if np.isfinite(a).any() else 0.0)
        au = auroc(a, gtb.ravel())

    return {"key": key, "status": "ok", "tp": tp, "fp": fp, "fn": fn, "auroc": au}


CKPT_FIELDS = ["key", "status", "tp", "fp", "fn", "auroc"]


def load_checkpoint(ckpt_path):
    """Legge le tile gia' completate in un run precedente (se il file esiste).
    Ritorna un dict key -> risultato, nello stesso formato di process_one_tile."""
    done = {}
    if not ckpt_path.exists():
        return done
    with open(ckpt_path, newline="") as f:
        for row in csv.DictReader(f):
            r = {"key": row["key"], "status": row["status"]}
            if row["status"] == "ok":
                r["tp"] = int(row["tp"]); r["fp"] = int(row["fp"]); r["fn"] = int(row["fn"])
                r["auroc"] = float(row["auroc"]) if row.get("auroc") not in ("", None) else None
            done[row["key"]] = r
    return done


def append_checkpoint(ckpt_path, lock, r):
    """Scrive SUBITO il risultato di una tile su disco (append), cosi' un run
    interrotto (disconnessione, crash, riavvio del server) puo' essere ripreso
    da dove si era fermato invece di ripartire da zero con --resume (default)."""
    row = {k: r.get(k, "") for k in CKPT_FIELDS}
    if row.get("auroc") is None:
        row["auroc"] = ""
    with lock:
        new_file = not ckpt_path.exists()
        with open(ckpt_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CKPT_FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
            f.flush()
            os.fsync(f.fileno())


def worker_loop(worker_id, chunk_keys, dataset, repo, worker_cfg_path, worker_cfg, gt_method, env, tile_timeout,
                 ckpt_path, ckpt_lock):
    """Ciclo sequenziale di UN worker sul proprio sottoinsieme di tile (i worker
    girano in thread separati, quindi piu' worker_loop sono attivi insieme).
    Ogni risultato viene scritto subito nel checkpoint (append_checkpoint)."""
    results = []
    pbar = tqdm(chunk_keys, desc=f"{dataset} w{worker_id}", unit="tile",
                position=worker_id, dynamic_ncols=True, leave=True)
    for key in pbar:
        r = process_one_tile(dataset, repo, worker_cfg_path, worker_cfg, key, gt_method, env, tile_timeout)
        results.append(r)
        append_checkpoint(ckpt_path, ckpt_lock, r)
        ok = sum(1 for x in results if x["status"] == "ok")
        fail = len(results) - ok
        if r["status"] == "timeout":
            tqdm.write(f"  [w{worker_id}][timeout] {key}: main.py non ha risposto entro {tile_timeout}s, salto la tile")
        elif r["status"] == "fail":
            tqdm.write(f"  [w{worker_id}][skip] {key}: nessun output")
        pbar.set_postfix(ok=ok, falliti=fail)
    pbar.close()
    return results


# ---------------- run di un dataset ----------------
def run_dataset(dataset, repo, cfg_path, n_change, n_normal, gt_method, env, tile_timeout=180, n_workers=1,
                 resume=True, fresh=False, force_device=None):
    if dataset == "floga":
        keys, nchg, nnrm = P.list_floga_keys(n_change, n_normal)
    else:
        keys, nchg, nnrm = P.list_activefire_keys(n_change, n_normal, gt_method)

    ckpt_path = Path(repo) / f"checkpoint_{dataset}.csv"
    if fresh and ckpt_path.exists():
        os.remove(ckpt_path)

    keys_set = set(keys)
    # solo le tile completate con successo (status "ok") vengono saltate: le
    # tile segnate "timeout"/"fail" nel checkpoint vengono SEMPRE ritentate ad
    # ogni resume, anche se gia' presenti nel file. Questo e' importante se fai
    # girare due dataset insieme sulla stessa GPU (es. Active Fire mentre FLOGA
    # e' ancora in corso): eventuali fallimenti dovuti solo a contesa di
    # memoria GPU in quel momento non restano segnati come falliti per sempre,
    # vengono ritentati automaticamente al run successivo.
    done_map = {k: v for k, v in load_checkpoint(ckpt_path).items()
                if k in keys_set and v.get("status") == "ok"} if resume else {}
    todo_keys = [k for k in keys if k not in done_map]

    n_workers = max(1, min(n_workers, len(todo_keys) or 1))
    print(f"\n===== {dataset}: {len(keys)} tile richieste ({nchg} con incendio, {nnrm} normali) — "
          f"{len(done_map)} gia' completate (checkpoint: {ckpt_path.name}), "
          f"{len(todo_keys)} da fare, {n_workers} worker paralleli =====")

    all_results = list(done_map.values())
    ckpt_lock = threading.Lock()

    if todo_keys:
        # divide le tile tra i worker "a pettine" (interleaved), cosi' ogni worker
        # ha un mix simile di tile con incendio/normali e un carico bilanciato
        chunks = [todo_keys[i::n_workers] for i in range(n_workers)]

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = []
            for w, chunk in enumerate(chunks):
                if not chunk:
                    continue
                worker_cfg_path, worker_cfg = make_worker_config(cfg_path, w, repo, force_device=force_device)
                futures.append(ex.submit(worker_loop, w, chunk, dataset, repo, worker_cfg_path, worker_cfg,
                                          gt_method, env, tile_timeout, ckpt_path, ckpt_lock))
            for fut in as_completed(futures):
                all_results.extend(fut.result())
    else:
        print("(tutte le tile richieste risultano gia' nel checkpoint: nessun lavoro da fare)")

    print()  # spazio dopo le barre parallele

    TP = FP = FN = 0
    aurocs = []
    done = fail = 0
    for r in all_results:
        if r["status"] != "ok":
            fail += 1
            continue
        TP += r["tp"]; FP += r["fp"]; FN += r["fn"]
        if r["auroc"] is not None:
            aurocs.append(r["auroc"])
        done += 1

    P_ = 100 * TP / (TP + FP) if (TP + FP) else 0.0
    R_ = 100 * TP / (TP + FN) if (TP + FN) else 0.0
    F1 = 2 * P_ * R_ / (P_ + R_) if (P_ + R_) else 0.0
    AU = float(np.mean(aurocs)) if aurocs else float("nan")
    return {"dataset": dataset, "tiles": done, "falliti": fail,
            "precision": round(P_, 2), "recall": round(R_, 2), "F1": round(F1, 2),
            "AUROC": round(AU, 3), "n_auroc": len(aurocs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["floga", "activefire", "both"], default="both")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--n-change", type=int, default=100)
    ap.add_argument("--n-normal", type=int, default=100)
    ap.add_argument("--gt-method", default="intersection")
    ap.add_argument("--tile-timeout", type=int, default=180,
                     help="secondi max per una singola tile prima di considerarla bloccata (default 180)")
    ap.add_argument("--workers", type=int, default=1,
                     help="tile in parallelo sulla stessa GPU (default 1 = sequenziale, come la versione originale)")
    ap.add_argument("--no-resume", action="store_true",
                     help="ignora il checkpoint esistente e ricalcola tutte le tile richieste (il file "
                          "checkpoint_<dataset>.csv non viene pero' cancellato, solo non letto)")
    ap.add_argument("--fresh", action="store_true",
                     help="cancella il checkpoint_<dataset>.csv prima di partire e riparte da zero "
                          "(usalo solo se vuoi buttare via i progressi salvati finora)")
    ap.add_argument("--gpu", default="1",
                     help="indice GPU da usare (CUDA_VISIBLE_DEVICES), default '1'. "
                          "Impostato qui dentro cosi' non serve piu' fare 'export' a mano prima del "
                          "comando -- se lasci il default lo script forza comunque CUDA_VISIBLE_DEVICES=1, "
                          "sovrascrivendo un eventuale export diverso gia' fatto nella shell.")
    ap.add_argument("--cpu", action="store_true",
                     help="forza device: cpu nel config (sovrascrive 'cuda' del file base) invece di "
                          "usare la GPU. Utile per far girare due dataset in contemporanea senza "
                          "contendersi la stessa scheda: uno su GPU, l'altro con --cpu. E' una modifica "
                          "al config YAML passato a main.py, non al codice di Shield -- main.py legge "
                          "gia' il device da li' (torch.device(args.device)).")
    args = ap.parse_args()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"GPU selezionata: CUDA_VISIBLE_DEVICES={args.gpu}" + (" (ignorata: --cpu attivo)" if args.cpu else ""))
    env.setdefault("TMPDIR", "/data/datasets/ndepalma/tmp")
    env.setdefault("MPLCONFIGDIR", "/data/datasets/ndepalma/mplconfig")
    os.makedirs(env["TMPDIR"], exist_ok=True); os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)

    datasets = ["floga", "activefire"] if args.dataset == "both" else [args.dataset]
    results = []
    for ds in datasets:
        cfg = os.path.join(args.repo, "configs", f"{ds}.yaml")
        results.append(run_dataset(ds, args.repo, cfg, args.n_change, args.n_normal, args.gt_method, env,
                                    tile_timeout=args.tile_timeout, n_workers=args.workers,
                                    resume=not args.no_resume, fresh=args.fresh,
                                    force_device="cpu" if args.cpu else None))

    print("\n================ RIEPILOGO ================")
    print(f"{'dataset':>12} {'tile':>6} {'P':>7} {'R':>7} {'F1':>7} {'AUROC':>7}")
    for r in results:
        print(f"{r['dataset']:>12} {r['tiles']:>6} {r['precision']:>7} {r['recall']:>7} "
              f"{r['F1']:>7} {r['AUROC']:>7}")
    outcsv = Path(args.repo) / "shield_batch_results.csv"
    with open(outcsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
    print(f"\nTabella salvata in: {outcsv}")


if __name__ == "__main__":
    main()

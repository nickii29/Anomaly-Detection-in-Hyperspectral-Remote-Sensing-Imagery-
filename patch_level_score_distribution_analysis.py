import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend headless (nessun display su server via SSH)
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import roc_curve, roc_auc_score  # NEW

# NUOVO (20/10): scritte piu' grandi e leggibili in TUTTI i grafici (prima
# c'erano i default di matplotlib: numeri degli assi a 10 pt). Per ingrandire
# o rimpicciolire ancora basta cambiare i numeri qui.
plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 17,
})


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def subsample(arr: np.ndarray, max_samples: int, rng: np.random.Generator):
    """Randomly subsample arr to at most max_samples, without replacement."""
    n = arr.shape[0]
    if n <= max_samples:
        return arr
    idx = rng.choice(n, size=max_samples, replace=False)
    return arr[idx]


# NUOVO (19/10): nome "pulito" per i titoli dei grafici. Prima il titolo era il
# nome interno della cartella (es. "patchcore activefire baby finetuned
# copernicus"), che non va bene in un documento da consegnare. Ora il titolo e'
# "<Backbone> <frozen|finetuned> (<Metodo>)", es. "Copernicus-FM finetuned
# (PatchCore)". Se una voce di DATASETS ha {"label": "..."} nel terzo
# elemento, si usa quella al posto di "<Backbone> <frozen|finetuned>".
# (Seconda modifica 19/10: in coda al titolo c'e' anche il nome del dataset,
# e i nomi dei file usano il nome nuovo: vedi _DATASET_NAMES. Dal 20/10 il
# nome e' "ActiveFire geomatched"; per FLOGA il titolo finisce con ", FLOGA".)
_BACKBONE_NAMES = (("hyperfree", "HyperFree"), ("copernicus", "Copernicus-FM"),
                   ("universat", "UniverSat"), ("anysat", "AnySat"))
_METHOD_NAMES = {"patchcore": "PatchCore", "subspacead": "SubspaceAD"}

# NUOVO (19/10, seconda modifica): nome del dataset da mostrare. Per ogni voce:
# (pezzo del nome interno, nome nei TITOLI, nome nei NOMI DEI FILE).
# "activefire_baby" non compare piu' ne' nei titoli ne' nei file .png.
# Per usare un altro nome (es. "ActiveFire-3B") basta cambiarlo QUI.
# _DATASET_NAMES = (("activefire_baby", "ActiveFire reduced", "activefire_reduced"),)  # 19/10
# _DATASET_NAMES = (("activefire_baby", "ActiveFire geomatched", "activefire_geomatched"),)  # 20/10
# NUOVO (10/11): + ActiveFire geomatched a 8 bande (cartelle activefire_geo8b_*):
# nei titoli "ActiveFire geomatched (8 bands)", nei nomi dei file "activefire_geomatched_8b".
# Le voci a 3 bande (activefire_baby) restano identiche a prima.
_DATASET_NAMES = (("activefire_baby", "ActiveFire geomatched", "activefire_geomatched"),
                  ("activefire_geo8b", "ActiveFire geomatched (8 bands)", "activefire_geomatched_8b"))


def _file_name(dataset):
    """NUOVO (19/10): nome interno -> nome usato nei file .png (es.
    activefire_baby_finetuned_copernicus -> activefire_reduced_finetuned_copernicus)."""
    for key, _title, fname in _DATASET_NAMES:
        dataset = dataset.replace(key, fname)
    return dataset


# def _display_name(method, dataset, overrides=None):  # 19/10
def _display_name(method, dataset, overrides=None, default_dataset=None):
    """default_dataset (NUOVO 20/10): nome del dataset da usare quando il nome
    interno non lo contiene (es. le cartelle FLOGA si chiamano solo
    'hyperfree_frozen', ...): con --set floga vale 'FLOGA'."""
    meth = _METHOD_NAMES.get(method, method)
    d = dataset.lower()
    # NUOVO (19/10, seconda modifica): ", <nome dataset>" in coda al titolo
    # ds_label = next((title for key, title, _f in _DATASET_NAMES if key in d), None)  # 19/10
    ds_label = next((title for key, title, _f in _DATASET_NAMES if key in d), default_dataset)  # 20/10
    suffix = f", {ds_label}" if ds_label else ""
    if overrides and overrides.get("label"):
        # return f"{overrides['label']} ({meth})"  # prima versione 19/10, senza nome del dataset
        return f"{overrides['label']} ({meth}){suffix}"
    bb = next((nice for key, nice in _BACKBONE_NAMES if key in d), None)
    if bb is None:  # nome senza backbone riconoscibile: come prima, senza "_"
        # return f"{dataset.replace('_', ' ')} ({meth})"  # prima versione 19/10
        return f"{_file_name(dataset).replace('_', ' ')} ({meth})"
    state = "finetuned" if ("finetun" in d or "_ft_" in d) else ("frozen" if "frozen" in d else "")
    # return f"{bb} {state} ({meth})".replace("  ", " ")  # prima versione 19/10, senza nome del dataset
    return f"{bb} {state} ({meth}){suffix}".replace("  ", " ")


def _hist_xlim_adattivo(norm_scores, anom_scores, frac=0.01, bins=400):
    """NUOVO (15/10): limite destro dell'asse X degli istogrammi lineari.
    Un percentile fisso non va bene per tutti: col 95 Copernicus finetuned
    veniva tagliato, col 99 gli altri restavano schiacciati. Qui, per OGNI
    classe, l'asse arriva fin dove la sua distribuzione (lisciata) scende
    sotto l'1% (frac) del proprio picco, cercando fino al 99.9 percentile di
    quella classe; si prende il massimo tra Normal e Anomalous. Cosi' la coda
    arriva visivamente a zero prima del bordo (niente taglio), ma gli outlier
    estremi non stirano l'asse.
    Prima versione (stesso giorno): frac=0.05 su bin comuni fino al 99.9
    percentile dei dati combinati -> le anomale erano ancora visibili al
    bordo (Copernicus frozen, UniverSat frozen).
    frac piu' alto = piu' zoom ma coda tagliata; piu' basso = piu' coda."""
    best = 0.0
    for arr in (norm_scores, anom_scores):
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        hi = float(np.percentile(arr, 99.9))
        if hi <= 0:
            continue
        edges = np.linspace(0.0, hi, bins + 1)
        h, _ = np.histogram(arr, bins=edges)
        h = np.convolve(h, np.ones(9) / 9, mode="same")  # liscia i bin rumorosi
        idx = np.nonzero(h >= frac * h.max())[0]
        if idx.size:
            best = max(best, float(edges[min(idx[-1] + 1, bins)]))
    return best * 1.05 if best > 0 else None


# --------------------------------------------------------------------------
# Plotting utilities
# --------------------------------------------------------------------------

def plot_hist_two(norm_scores, anom_scores, name, outpath, bins=100, x_limit=None):
    print(f"[INFO] Plotting histogram → {outpath}")
    plt.figure(figsize=(10, 6))
    d_min = 0.0 if x_limit is not None else min(np.min(norm_scores), np.min(anom_scores))
    d_max = x_limit if x_limit is not None else max(np.max(norm_scores), np.max(anom_scores))
    common_bins = np.linspace(d_min, d_max, bins)
    # plt.hist(norm_scores, bins=common_bins, density=True, alpha=0.5, label="Normal", color='tab:blue')     # ORIGINALE
    # plt.hist(anom_scores, bins=common_bins, density=True, alpha=0.5, label="Anomalous", color='tab:orange') # ORIGINALE
    # NUOVO (19/10): FREQUENZA RELATIVA invece di density=True. Ogni barra =
    # frazione delle patch di quella classe che cade nel bin (barre di una
    # classe sommano a 1). La density divide anche per la larghezza del bin,
    # quindi dipende dalla scala dell'asse X: Copernicus (score ~20-100,
    # bin larghi ~1) dava valori ~0.1, UniverSat (score ~1-5, bin larghi
    # ~0.05) valori ~1, anche a parita' di forma. Numero di bin uguale per
    # tutti (bins=100), cosi' le altezze sono confrontabili tra backbone.
    # Nota: la coda oltre x_limit non e' disegnata, quindi le barre visibili
    # possono sommare a poco meno di 1.
    for arr, label, color in ((norm_scores, "Normal", "tab:blue"),
                              (anom_scores, "Anomalous", "tab:orange")):
        arr = np.asarray(arr, dtype=float)
        plt.hist(arr, bins=common_bins, weights=np.full(arr.shape, 1.0 / max(len(arr), 1)),
                 alpha=0.5, label=label, color=color)
    if x_limit is not None:
        plt.xlim(0, x_limit)
    plt.xlabel("Patch anomaly score")
    # plt.ylabel("Density")  # ORIGINALE
    plt.ylabel("Relative frequency")
    # plt.title(f"Histogram (Normal vs Anomalous) — {name}")  # 19/10
    plt.title(f"Histogram (Normal vs Anomalous)\n{name}")      # NUOVO (20/10): su 2 righe, con le scritte piu' grandi non ci stava
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def _log_bins(*arrays, bins=80):
    """NUOVO: bin log-spaziati per score con coda lunga. Gli score <= 0 (o
    sotto lo 0.1 percentile) vengono portati al limite inferiore, cosi' non
    spariscono dal grafico in scala log."""
    pos = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    pos = pos[np.isfinite(pos) & (pos > 0)]
    if pos.size == 0:
        return None, None
    lo = float(np.percentile(pos, 0.1))
    hi = float(np.max(pos))
    if hi <= lo:
        hi = lo * 10.0
    return np.logspace(np.log10(lo), np.log10(hi), bins), lo


def _hist_log_on_ax(ax, norm_scores, anom_scores, edges, lo, title):
    """NUOVO: istogramma Normal vs Anomalous su asse X logaritmico.
    Asse Y = frazione delle patch di quella classe (non 'density': con bin
    log di larghezza diversa la density falserebbe le altezze)."""
    for arr, label, color in ((norm_scores, "Normal", "tab:blue"),
                              (anom_scores, "Anomalous", "tab:orange")):
        a = np.clip(np.asarray(arr, dtype=float), lo, None)
        ax.hist(a, bins=edges, weights=np.full(a.shape, 1.0 / max(len(a), 1)),
                alpha=0.5, label=label, color=color)
    ax.set_xscale("log")
    # ax.set_xlabel("Patch anomaly score (scala log)")  # ORIGINALE
    ax.set_xlabel("Patch anomaly score (log scale)")    # NUOVO (20/10): tutto in inglese come il resto del grafico
    # ax.set_ylabel("Frazione di patch")  # ORIGINALE (stessa grandezza, era gia' frequenza relativa)
    ax.set_ylabel("Relative frequency")   # NUOVO (19/10): stessa etichetta dell'istogramma lineare
    ax.set_title(title)
    ax.legend()


def plot_hist_log_two(norm_scores, anom_scores, name, outpath, bins=80):
    """NUOVO: versione in scala log di plot_hist_two (la versione lineare
    resta e viene comunque salvata in *_hist.png)."""
    edges, lo = _log_bins(norm_scores, anom_scores, bins=bins)
    if edges is None:
        print(f"[INFO] Skip log-hist {name}: nessuno score > 0")
        return
    print(f"[INFO] Plotting log-histogram → {outpath}")
    fig, ax = plt.subplots(figsize=(10, 6))
    # _hist_log_on_ax(ax, norm_scores, anom_scores, edges, lo,
    #                 f"Histogram log-x (Normal vs Anomalous) — {name}")  # 19/10
    _hist_log_on_ax(ax, norm_scores, anom_scores, edges, lo,
                    f"Histogram log-x (Normal vs Anomalous)\n{name}")      # NUOVO (20/10): su 2 righe
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_hist_pair_frozen_ft(frozen, finetuned, name, outpath, bins=80):
    """NUOVO: frozen | finetuned affiancati, STESSI bin e stesso asse X, cosi'
    lo spostamento delle distribuzioni dopo il fine-tuning si legge a colpo
    d'occhio. frozen/finetuned = (norm_scores, anom_scores)."""
    edges, lo = _log_bins(*frozen, *finetuned, bins=bins)
    if edges is None:
        return
    print(f"[INFO] Plotting frozen vs finetuned → {outpath}")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True)
    _hist_log_on_ax(axes[0], frozen[0], frozen[1], edges, lo, "Frozen")
    _hist_log_on_ax(axes[1], finetuned[0], finetuned[1], edges, lo, "Finetuned")
    fig.suptitle(f"Patch score: frozen vs finetuned — {name}")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_boxplot_two(norm_scores, anom_scores, name, outpath):
    print(f"[INFO] Plotting boxplot → {outpath}")
    plt.figure(figsize=(10, 6))
    plt.boxplot([norm_scores, anom_scores], labels=["Normal", "Anomalous"], showfliers=False)
    plt.ylabel("Patch anomaly score")
    # plt.title(f"Boxplot (Normal vs Anomalous) — {name}")  # 19/10
    plt.title(f"Boxplot (Normal vs Anomalous)\n{name}")      # NUOVO (20/10): su 2 righe
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_cdf_two(norm_scores, anom_scores, name, outpath):
    print(f"[INFO] Plotting CDF → {outpath}")
    plt.figure(figsize=(10, 6))
    s1 = np.sort(norm_scores)
    c1 = np.arange(1, len(s1) + 1) / len(s1)
    s2 = np.sort(anom_scores)
    c2 = np.arange(1, len(s2) + 1) / len(s2)
    plt.plot(s1, c1, label="Normal")
    plt.plot(s2, c2, label="Anomalous")
    plt.xlabel("Patch anomaly score")
    plt.ylabel("CDF")
    # plt.title(f"CDF (Normal vs Anomalous) — {name}")  # 19/10
    plt.title(f"CDF (Normal vs Anomalous)\n{name}")      # NUOVO (20/10): su 2 righe
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_roc_curve_patch(y_true, y_scores, name, outpath):
    """ROC curve and AUROC for patch-level scores."""
    print(f"[INFO] Plotting ROC → {outpath}")
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUROC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    # plt.title(f"Patch-level ROC — {name}")  # 19/10
    plt.title(f"Patch-level ROC\n{name}")      # NUOVO (20/10): su 2 righe
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    return auc


# --------------------------------------------------------------------------
# Dataset da analizzare (UniverSat frozen + finetuned su ActiveFire).
# Il secondo valore e' il tau usato dal SubspaceAD (ignorato da PatchCore).
# I nomi devono combaciare con i --dataset-name usati in PatchCore/SubspaceAD.
# --------------------------------------------------------------------------
DATASETS = [
    # NUOVO: confronto HyperFree vs Copernicus-FM, frozen vs finetuned, su
    # ActiveFire_baby (3 bande, B12/B11/B8A, GSD nativo Landsat-8 30m).
    # Nomi verificati con `find` sui risultati reali su Urania (sia
    # patchcore/results che subspaceAD/results). tau=0.99, rho=0.05
    # (default pipeline, confermato dai nomi file *_patches.csv reali:
    # tau_0.99_rho_0.05_patches.csv). PatchCore: coreset=random,
    # sampling-ratio=0.1 (confermato da random/0.1_patches.csv).
    # NUOVO (01/10, dati .bin corretti layout HWC): HyperFree + Copernicus-FM,
    # frozen vs finetuned (griglia 4x4). Riattivati: i risultati in
    # patchcore/results e subspaceAD/results con questi nomi devono essere
    # quelli rigenerati DOPO il fix dei .bin.
    # ("activefire_baby_frozen_hyperfree", 0.99),    # ORIGINALE: puntava ai
    # ("activefire_baby_frozen_copernicus", 0.99),   # risultati VECCHI (23/09)
    #
    # NUOVO: terzo elemento opzionale = cartella del dataset SCRITTA PER
    # ESTESO per ciascun metodo (quella che contiene random/ o subspacead/).
    # Serve perche' i frozen _hwc sono stati salvati con un'altra
    # --results-root (cartelle annidate). Se manca, si usa come prima
    # <results-dir>/<nome>.  Il nome (primo elemento) resta l'etichetta dei
    # grafici e serve per abbinare frozen <-> finetuned.
    # --- HyperFree / Copernicus-FM baby (dati corretti): GIA' GENERATI il
    # 01/10 -> commentati, non cancellati (scommenta per rigenerarli) ---
    # 21/10: HyperFree (le due voci qui sotto) e' RIATTIVATO nel blocco
    # "NUOVO (21/10)" piu' in basso, Copernicus-FM lo e' gia' dal 19/10:
    # quindi NON scommentarle qui (verrebbero analizzate due volte).
    # ("activefire_baby_frozen_hyperfree", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc",
    # }),
    # ("activefire_baby_finetuned_hyperfree", 0.99),     # risultati di oggi 15:36 (margine 1.3)
    # ("activefire_baby_frozen_copernicus", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc",
    # }),
    # ("activefire_baby_finetuned_copernicus", 0.99),    # risultati di oggi 17:33 (margine 180)

    # NUOVO (02/10): UniverSat frozen vs finetuned su ActiveFire_baby, dati
    # .bin corretti (griglia 8x8). Frozen salvato con un'altra --results-root
    # (cartelle annidate) -> percorsi scritti per esteso; finetuned salvato
    # con --dataset-name activefire_baby_finetuned_universat_hwc.
    # --- UniverSat baby (dati corretti): GIA' GENERATO il 02/10 ->
    # commentato, non cancellato (scommenta per rigenerarlo) ---
    # ("activefire_baby_frozen_universat", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc",
    # }),
    # ("activefire_baby_finetuned_universat", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_universat_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/activefire_baby_finetuned_universat_hwc",
    # }),

    # NUOVO (03/10): AnySat frozen vs finetuned su ActiveFire_baby, dati .bin
    # corretti, preset activefire_baby_l8 (resize fixed 256 px, patch 320 m,
    # griglia 8x8). Frozen salvato con un'altra --results-root (cartelle
    # annidate); finetuned con --dataset-name
    # activefire_baby_finetuned_anysat_l8_256_hwc (margine 5.1).
    # --- AnySat baby (03/10): commentato il 15/10, non cancellato (scommenta per rigenerarlo) ---
    # 21/10: RIATTIVATO nel blocco "NUOVO (21/10)" piu' in basso, quindi NON
    # scommentarlo qui (verrebbe analizzato due volte).
    # ("activefire_baby_frozen_anysat", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc",
    # }),
    # ("activefire_baby_finetuned_anysat", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_anysat_l8_256_hwc",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/activefire_baby_finetuned_anysat_l8_256_hwc",
    # }),

    # NUOVO (15/10): SubspaceAD su FLOGA, 4 backbone frozen/finetuned (Figura 4.5
    # della tesi). Nomi = cartelle in /data/datasets/ndepalma/subspaceAD/results,
    # gli stessi dei titoli dei grafici gia' in tesi. Lanciare con:
    #   --subspacead-dir /data/datasets/ndepalma/subspaceAD/results
    # --- FLOGA (15/10): commentati il 19/10, non cancellati ---
    # 20/10: SPOSTATI nella lista DATASETS_FLOGA qui sotto (si scelgono con
    # --set floga), quindi NON scommentarli qui.
    # ("hyperfree_frozen", 0.99),
    # ("hyperfree_finetuned_nuova_proposta", 0.99),
    # ("copernicus_frozen", 0.99),
    # ("copernicus_finetuned_margin100", 0.99),
    # ("floga_baseline", 0.99),          # AnySat frozen (come in tesi)
    # ("anysat_finetuned", 0.99),
    # ("universat_frozen", 0.99),
    # ("universat_finetuned", 0.99),

    # NUOVO (19/10): Copernicus-FM e UniverSat, frozen + finetuned, sul dataset
    # da 3 bande (dati .bin corretti) = STESSI risultati dei grafici del report
    # rev2, rigenerati con frequenza relativa e titoli senza nome del dataset.
    # Copernicus-FM: griglia 4x4, finetuned con margine 180.
    # UniverSat: griglia 8x8 nativa, finetuned = run 1.0/0.1/2.0 margine 4.
    ("activefire_baby_frozen_copernicus", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc",
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_copernicus_baby_frozen_hwc/activefire_baby_copernicus_frozen_hwc",
    }),
    ("activefire_baby_finetuned_copernicus", 0.99),
    ("activefire_baby_frozen_universat", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc",
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_universat_baby_frozen_hwc/activefire_baby_universat_frozen_hwc",
    }),
    ("activefire_baby_finetuned_universat", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_universat_hwc",
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/activefire_baby_finetuned_universat_hwc",
    }),

    # NUOVO (21/10): anche HyperFree e AnySat, frozen + finetuned, sullo stesso
    # dataset da 3 bande (dati .bin corretti), cosi' i grafici "ActiveFire
    # geomatched" ci sono per tutte e 4 le backbone, con lo stesso stile e gli
    # stessi titoli di Copernicus-FM e UniverSat qui sopra.
    # Cartelle = quelle delle voci del 01/10 (HyperFree) e del 03/10 (AnySat)
    # piu' in alto, le stesse di EmbeddingProjector/umap_explorer_complete.py.
    # HyperFree: griglia 4x4, finetuned = run del 01/10 (margine 1.3), nella
    #   cartella <results-dir>/activefire_baby_finetuned_hyperfree (entrambi i metodi).
    # AnySat: preset activefire_baby_l8 (resize fixed 256 px, patch 320 m),
    #   griglia 8x8, finetuned con margine 5.1.
    # Controllo: "PC ..." a fianco di ogni voce = AUROC immagine PatchCore del
    # report analisi qualitativa (06/10, tabella 3.1); deve coincidere con la
    # riga "AUROC immagine" stampata nel log. Stessa tabella per confronto:
    # Copernicus-FM 0.5947 / 0.9137, UniverSat 0.6819 / 0.9055 (frozen / finetuned).
    # Verificato su Urania il 21/10: i 4 "PC" coincidono col report, tutti sul
    # TEST 569/57; "SAD" = AUROC immagine SubspaceAD letti lo stesso giorno.
    ("activefire_baby_frozen_hyperfree", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc",       # PC 0.5246
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_hyperfree_baby_frozen_hwc/activefire_baby_hyperfree_frozen_hwc",  # SAD 0.4642
    }),
    ("activefire_baby_finetuned_hyperfree", 0.99),     # PC 0.8558, SAD 0.8340
    ("activefire_baby_frozen_anysat", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc",             # PC 0.5355
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/subspacead_anysat_baby_frozen_hwc/activefire_baby_anysat_frozen_hwc",        # SAD 0.4865
    }),
    ("activefire_baby_finetuned_anysat", 0.99, {
        "patchcore":  "/data/datasets/ndepalma/patchcore/results/activefire_baby_finetuned_anysat_l8_256_hwc",                          # PC 0.6296
        "subspacead": "/data/datasets/ndepalma/subspaceAD/results/activefire_baby_finetuned_anysat_l8_256_hwc",                          # SAD 0.6099
    }),

    # --- PRONTI, da scommentare quando servono (19/10) ---
    # UniverSat finetuned NUOVO run (lambda 0.5/0.3/3.0, margine 5.12), griglia
    # 8x8: per usarlo al posto del vecchio, commenta la voce
    # "activefire_baby_finetuned_universat" qui sopra e scommenta questa.
    # ("activefire_baby_finetuned_universat", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/grid_ablation/activefire_baby_finetuned_universat_hwc_lam05_03_3_m5.12",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/grid_ablation/activefire_baby_finetuned_universat_hwc_lam05_03_3_m5.12",
    # }),
    # UniverSat a griglia comune 4x4 (pooling 2x2), frozen + finetuned NUOVO run:
    # ("activefire_baby_frozen_universat_4x4", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/grid_ablation/activefire_baby_frozen_universat_hwc_pool4x4",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/grid_ablation/activefire_baby_frozen_universat_hwc_pool4x4",
    #     "label": "UniverSat frozen, 4x4",
    # }),
    # ("activefire_baby_finetuned_universat_4x4", 0.99, {
    #     "patchcore":  "/data/datasets/ndepalma/patchcore/results/grid_ablation/activefire_baby_finetuned_universat_hwc_lam05_03_3_m5.12_pool4x4",
    #     "subspacead": "/data/datasets/ndepalma/subspaceAD/results/grid_ablation/activefire_baby_finetuned_universat_hwc_lam05_03_3_m5.12_pool4x4",
    #     "label": "UniverSat finetuned, 4x4",
    # }),

    # --- UniverSat (dati PRIMA del fix dei .bin) -> commentati, non
    # cancellati (scommenta per rigenerarli) ---
    # ("activefire_baby_universat_frozen", 0.99),
    # ("activefire_baby_universat_finetuned", 0.99),

    # --- run precedenti (UniverSat) - commentati, non cancellati ---
    # ("activefire_frozen_universat_sep11", 0.99),
    # ("activefire_ft_margin10_10ep", 0.99),

    # --- gia' generati / da fare (scommenta all'occorrenza) ---
    # ("activefire_frozen_anysat", 0.99),
    # ("activefire_finetuned_anysat", 0.99),
    # ("activefire_frozen", 0.99),
    # ("activefire_finetuned", 0.99),
    # ("activefire_frozen_copernicus", 0.99),
    # ("activefire_finetuned_copernicus", 0.99),
]


# --------------------------------------------------------------------------
# NUOVO (20/10): FLOGA in una lista separata, scelta con --set floga (la lista
# DATASETS qui sopra si usa con --set geomatched, che e' il default).
# Stesse voci del 15/10 (Figura 4.5 della tesi, SOLO SubspaceAD: i nomi sono
# cartelle di /data/datasets/ndepalma/subspaceAD/results). Nel titolo compare
# ", FLOGA". "pair" = con quale finetuned affiancare il frozen nel grafico
# frozen vs finetuned (servono perche' i nomi non sono simmetrici);
# "label" = nome nel titolo quando il nome della cartella non contiene la backbone.
# --------------------------------------------------------------------------
# DATASETS_FLOGA = [   # versione 20/10 mattina: solo SubspaceAD
#     ("hyperfree_frozen", 0.99, {"pair": "hyperfree_finetuned_nuova_proposta"}),
#     ("hyperfree_finetuned_nuova_proposta", 0.99),
#     ("copernicus_frozen", 0.99, {"pair": "copernicus_finetuned_margin100"}),
#     ("copernicus_finetuned_margin100", 0.99),
#     ("floga_baseline", 0.99, {"label": "AnySat frozen", "pair": "anysat_finetuned"}),  # AnySat frozen (come in tesi)
#     ("anysat_finetuned", 0.99),
#     ("universat_frozen", 0.99),
#     ("universat_finetuned", 0.99),
# ]
# NUOVO (20/10 pomeriggio): anche PatchCore. Le cartelle PatchCore di FLOGA hanno
# nomi DIVERSI da quelle SubspaceAD, quindi sono scritte per esteso ("patchcore").
# Trovate su Urania controllando che contengano le immagini del test FLOGA
# (new_split/images_test_semisupervised.csv, 27660 immagini):
#   HyperFree frozen     -> hyperfree/baseline_hyperfree_floga     (02/05, AUROC 0.5414)
#   Copernicus frozen    -> copernicusfm/baseline_copernicus_floga (30/04, AUROC 0.4253)
#   Copernicus finetuned -> finetuned_copernicus_margin100         (09/05, AUROC 0.7066)
#   UniverSat frozen     -> universat_frozen                       (03/08, AUROC 0.7998)
#   UniverSat finetuned  -> universat_finetuned                    (03/08, AUROC 0.8851)
# NON trovate in patchcore/results: HyperFree finetuned "nuova proposta" e AnySat
# (frozen e finetuned) -> per loro solo SubspaceAD (PatchCore saltato con un
# messaggio, mai cartelle "indovinate").
_PC_ROOT = "/data/datasets/ndepalma/patchcore/results"
# DATASETS_FLOGA = [   # versione 20/10 pomeriggio (prima ricerca: 5 PatchCore su 8)
#     ("hyperfree_frozen", 0.99, {"pair": "hyperfree_finetuned_nuova_proposta",
#                                 "patchcore": f"{_PC_ROOT}/hyperfree/baseline_hyperfree_floga"}),
#     ("hyperfree_finetuned_nuova_proposta", 0.99),
#     ("copernicus_frozen", 0.99, {"pair": "copernicus_finetuned_margin100",
#                                  "patchcore": f"{_PC_ROOT}/copernicusfm/baseline_copernicus_floga"}),
#     ("copernicus_finetuned_margin100", 0.99, {"patchcore": f"{_PC_ROOT}/finetuned_copernicus_margin100"}),
#     ("floga_baseline", 0.99, {"label": "AnySat frozen", "pair": "anysat_finetuned"}),  # AnySat frozen (come in tesi)
#     ("anysat_finetuned", 0.99),
#     ("universat_frozen", 0.99, {"patchcore": f"{_PC_ROOT}/universat_frozen"}),
#     ("universat_finetuned", 0.99, {"patchcore": f"{_PC_ROOT}/universat_finetuned"}),
# ]
# NUOVO (20/10 sera): cartelle verificate una per una con gli AUROC della
# tabella FLOGA della tesi (tutti e 16 coincidono al terzo decimale).
# Cambiano rispetto a prima:
#  - SubspaceAD HyperFree frozen: hyperfree_baseline_tau0.99 (0.448 come in
#    tabella). La cartella "hyperfree_frozen" usata prima da' 0.647: non e'
#    quella della tabella.
#  - SubspaceAD AnySat frozen: anysat_frozen_tau0.99 (0.681, 27660 immagini).
#    "floga_baseline" usata prima ha solo 24136 immagini (0.682).
#  - PatchCore HyperFree finetuned: hyperfree/PatchCore/results/floga_semisupervised_hyperfree (0.711)
#  - PatchCore AnySat frozen/finetuned: /home/ndepalma/anysat_results/... (0.755 / 0.800)
_SAD_ROOT = "/data/datasets/ndepalma/subspaceAD/results"
DATASETS_FLOGA = [
    ("hyperfree_frozen", 0.99, {"pair": "hyperfree_finetuned_nuova_proposta",
                                "patchcore":  f"{_PC_ROOT}/hyperfree/baseline_hyperfree_floga",          # PC 0.541
                                "subspacead": f"{_SAD_ROOT}/hyperfree_baseline_tau0.99"}),              # SAD 0.448
    ("hyperfree_finetuned_nuova_proposta", 0.99, {
                                "patchcore":  "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree",  # PC 0.711
                                "subspacead": f"{_SAD_ROOT}/hyperfree_finetuned_nuova_proposta"}),      # SAD 0.630
    ("copernicus_frozen", 0.99, {"pair": "copernicus_finetuned_margin100",
                                 "patchcore":  f"{_PC_ROOT}/copernicusfm/baseline_copernicus_floga",    # PC 0.425
                                 "subspacead": f"{_SAD_ROOT}/copernicus_frozen"}),                      # SAD 0.644
    ("copernicus_finetuned_margin100", 0.99, {
                                 "patchcore":  f"{_PC_ROOT}/finetuned_copernicus_margin100",            # PC 0.707
                                 "subspacead": f"{_SAD_ROOT}/copernicus_finetuned_margin100"}),         # SAD 0.682
    # ("floga_baseline", 0.99, {...}),  # 20/10: sostituita da anysat_frozen qui sotto (vedi nota sopra)
    ("anysat_frozen", 0.99, {"patchcore":  "/home/ndepalma/anysat_results/flogatest_anysat_baseline",   # PC 0.755
                             "subspacead": f"{_SAD_ROOT}/anysat_frozen_tau0.99"}),                      # SAD 0.681
    ("anysat_finetuned", 0.99, {"patchcore":  "/home/ndepalma/anysat_results/flogatest_anysat_finetuning",  # PC 0.800
                                "subspacead": f"{_SAD_ROOT}/anysat_finetuned"}),                        # SAD 0.669
    ("universat_frozen", 0.99, {"patchcore":  f"{_PC_ROOT}/universat_frozen",                           # PC 0.800
                                "subspacead": f"{_SAD_ROOT}/universat_frozen"}),                        # SAD 0.725
    ("universat_finetuned", 0.99, {"patchcore":  f"{_PC_ROOT}/universat_finetuned",                     # PC 0.885
                                   "subspacead": f"{_SAD_ROOT}/universat_finetuned"}),                  # SAD 0.831
]


# --------------------------------------------------------------------------
# NUOVO (10/11): ActiveFire geomatched a 8 bande (new_split_activefire_geomatched_8b,
# build_activefire_geomatched_8bands.py), scelto con --set geomatched8b.
# Stessi sample, split ed etichette del geomatched a 3 bande: cambiano solo le
# bande. AnySat + Copernicus-FM, frozen e finetuned (AnySat margine 5.1,
# Copernicus-FM margine 100). PatchCore e SubspaceAD di questi run sono salvati
# nella STESSA cartella patchcore/results/<nome> (sottocartelle random/ e
# subspacead/), quindi le cartelle sono scritte per esteso per entrambi i metodi.
# "PC"/"SAD" = AUROC immagine sul TEST (569 normali / 57 anomale): devono
# coincidere con la riga "AUROC immagine" stampata nel log.
# --------------------------------------------------------------------------
_GEO8B = "/data/datasets/ndepalma/patchcore/results"
DATASETS_GEO8B = [
    ("activefire_geo8b_frozen_anysat", 0.99, {
        "patchcore":  f"{_GEO8B}/activefire_geo8b_frozen_anysat",          # PC 0.5446
        "subspacead": f"{_GEO8B}/activefire_geo8b_frozen_anysat"}),        # SAD 0.5613
    ("activefire_geo8b_finetuned_anysat", 0.99, {
        "patchcore":  f"{_GEO8B}/activefire_geo8b_finetuned_anysat",       # PC 0.6007
        "subspacead": f"{_GEO8B}/activefire_geo8b_finetuned_anysat"}),     # SAD 0.5580
    ("activefire_geo8b_frozen_copernicus", 0.99, {
        "patchcore":  f"{_GEO8B}/activefire_geo8b_frozen_copernicus",      # PC 0.6800
        "subspacead": f"{_GEO8B}/activefire_geo8b_frozen_copernicus"}),    # SAD 0.6871
    ("activefire_geo8b_finetuned_copernicus", 0.99, {
        "patchcore":  f"{_GEO8B}/activefire_geo8b_finetuned_copernicus",   # PC 0.8964
        "subspacead": f"{_GEO8B}/activefire_geo8b_finetuned_copernicus"}), # SAD 0.8775
]


# --------------------------------------------------------------------------
# Analisi per UN metodo (subspacead o patchcore) su una results-dir.
# I file salvati sono prefissati col metodo -> tutto in un'unica output-dir.
# --------------------------------------------------------------------------
# def process_method(method, results_dir, output_dir, datasets,
#                    max_samples, seed, coreset, sampling_ratio):  # 19/10
# def process_method(method, results_dir, output_dir, datasets,
#                    max_samples, seed, coreset, sampling_ratio, dataset_label=None):  # 20/10 mattina
def process_method(method, results_dir, output_dir, datasets,
                   max_samples, seed, coreset, sampling_ratio, dataset_label=None,
                   require_override=()):
    # dataset_label (NUOVO 20/10): nome del dataset nel titolo quando il nome
    # della cartella non lo contiene (con --set floga vale "FLOGA").
    # require_override (NUOVO 20/10 pomeriggio): metodi per cui la cartella va
    # scritta per esteso nella voce di DATASETS; se manca, la voce si salta per
    # quel metodo (con --set floga vale {"patchcore"}).
    rng = np.random.default_rng(seed)
    summary_rows = []
    scores_by_dataset = {}  # NUOVO: dataset -> (norm_sub, anom_sub), per il confronto frozen|finetuned
    overrides_by_dataset = {}  # NUOVO (19/10): dataset -> overrides, per il titolo del confronto frozen|finetuned

    print("\n==============================")
    print(f" Patch Score Analysis — method={method}  |  results={results_dir}")
    print("==============================\n")

    # for dataset, tau_value in datasets:   # ORIGINALE (solo coppie nome, tau)
    for entry in datasets:
        # NUOVO: (nome, tau) oppure (nome, tau, {metodo: cartella_dataset})
        dataset, tau_value = entry[0], entry[1]
        overrides = entry[2] if len(entry) > 2 else {}
        if method in require_override and method not in overrides:  # NUOVO (20/10 pomeriggio)
            print(f"\n[INFO] {dataset}: nessuna cartella {method} indicata per questo dataset -> salto {method}.")
            continue
        dataset_dir = overrides.get(method, os.path.join(results_dir, dataset))
        # tag = f"{method}_{dataset}"   # ORIGINALE: prefisso col metodo -> niente sovrascritture
        tag = f"{method}_{_file_name(dataset)}"  # NUOVO (19/10): nomi file con "activefire_reduced" invece di "activefire_baby"
        # name = _display_name(method, dataset, overrides)  # 19/10
        name = _display_name(method, dataset, overrides, dataset_label)  # NUOVO (20/10): + nome dataset di default (FLOGA)
        overrides_by_dataset[dataset] = overrides          # NUOVO (19/10)
        print(f"\n[INFO] Processing: {dataset}  (method={method})  -> titolo: '{name}'")

        if method == "patchcore":
            # patches_csv = os.path.join(results_dir, dataset, coreset, f"{sampling_ratio}_patches.csv")  # ORIGINALE
            # imglevel_csv = os.path.join(results_dir, dataset, coreset, f"{sampling_ratio}.csv")         # ORIGINALE
            patches_csv = os.path.join(dataset_dir, coreset, f"{sampling_ratio}_patches.csv")
            imglevel_csv = os.path.join(dataset_dir, coreset, f"{sampling_ratio}.csv")
        else:  # subspacead
            tau_str = str(float(tau_value)) if tau_value is not None else "0.99"
            rho_str = "0.05"
            # patches_csv = os.path.join(results_dir, dataset, "subspacead", f"tau_{tau_str}_rho_{rho_str}_patches.csv")  # ORIGINALE
            # imglevel_csv = os.path.join(results_dir, dataset, "subspacead", f"tau_{tau_str}_rho_{rho_str}.csv")         # ORIGINALE
            patches_csv = os.path.join(dataset_dir, "subspacead", f"tau_{tau_str}_rho_{rho_str}_patches.csv")
            imglevel_csv = os.path.join(dataset_dir, "subspacead", f"tau_{tau_str}_rho_{rho_str}.csv")

        if not os.path.exists(patches_csv) or not os.path.exists(imglevel_csv):
            print(f"[WARNING] File mancanti per {dataset} ({method}), salto.\n"
                  f"          {imglevel_csv}\n          {patches_csv}")
            continue

        print(f"[INFO]   letto da: {patches_csv}")  # NUOVO: per verificare quale run viene usato
        df_img = pd.read_csv(imglevel_csv)
        df_p = pd.read_csv(patches_csv)
        # NUOVO (20/10 sera): AUROC immagine stampato, per controllarlo con le tabelle della tesi
        try:
            auroc_img = float(roc_auc_score(df_img["label"].astype(int), df_img["anomaly_score"].astype(float)))
        except Exception:
            auroc_img = float("nan")
        print(f"[INFO]   AUROC immagine = {auroc_img:.4f}  (deve coincidere con la tabella)")

        normal_images = set(df_img[df_img["label"] == 0]["image_name"].tolist())
        anomalous_images = set(df_img[df_img["label"] == 1]["image_name"].tolist())

        df_norm = df_p[df_p["image_name"].isin(normal_images)]
        df_anom = df_p[df_p["image_name"].isin(anomalous_images)]

        if len(df_norm) == 0 or len(df_anom) == 0:
            print(f"[WARNING] {dataset}: patch normali o anomali vuoti — salto.")
            continue

        norm_scores = df_norm["patch_score"].astype(float).to_numpy()
        anom_scores = df_anom["patch_score"].astype(float).to_numpy()

        # AUROC on patch scores
        y_true = np.concatenate([np.zeros(len(norm_scores), dtype=int), np.ones(len(anom_scores), dtype=int)])
        y_scores = np.concatenate([norm_scores, anom_scores])
        roc_outpath = os.path.join(output_dir, f"{tag}_roc.png")
        # auroc_val = plot_roc_curve_patch(y_true, y_scores, tag.replace("_", " "), roc_outpath)  # ORIGINALE
        auroc_val = plot_roc_curve_patch(y_true, y_scores, name, roc_outpath)  # NUOVO (19/10): titolo pulito

        summary_rows.append({
            "dataset": dataset,
            "method": method,
            "tau": (float(tau_value) if tau_value is not None else 0.99),
            "num_norm_patches": len(norm_scores),
            "num_anom_patches": len(anom_scores),
            "mean_norm": float(np.mean(norm_scores)),
            "mean_anom": float(np.mean(anom_scores)),
            "std_norm": float(np.std(norm_scores)),
            "std_anom": float(np.std(anom_scores)),
            "p95_norm": float(np.percentile(norm_scores, 95)),
            "p95_anom": float(np.percentile(anom_scores, 95)),
            "auroc_patches": float(auroc_val),
            "auroc_image": auroc_img,  # NUOVO (20/10 sera)
        })

        norm_sub = subsample(norm_scores, max_samples, rng)
        anom_sub = subsample(anom_scores, max_samples, rng)
        # name = tag.replace("_", " ")  # ORIGINALE: titolo = nome interno della cartella (19/10: calcolato sopra con _display_name)

        # Gli score hanno una coda lunga (pochi patch con score altissimo) che
        # stira l'asse X e schiaccia tutto sullo 0. Invece di fissare il limite
        # a mano (fragile: dipende dal dataset), lo rendo ADATTIVO ai dati:
        # taglio l'asse al 99.5 percentile degli score, cosi' la zona informativa
        # riempie il grafico e la coda estrema non lo appiattisce.
        combined = np.concatenate([norm_sub, anom_sub])
        # hist_xlim = float(np.percentile(combined, 99.5))  # ORIGINALE: con la
        # coda lunga il 99.5 percentile arriva ~7 e schiaccia tutto vicino a 0.
        # hist_xlim = float(np.percentile(combined, 99))  # NUOVO: taglio piu' stretto
        # NUOVO (15/10): anche col 99 percentile i finetuned restano schiacciati
        # (picco delle normali vicino a 0 + coda lunga delle anomale): col 95
        # la zona con i dati riempie il grafico e le barre si allargano.
        # hist_xlim = float(np.percentile(combined, 95))  # 15/10: tagliava Copernicus finetuned
        hist_xlim = _hist_xlim_adattivo(norm_sub, anom_sub)  # NUOVO (15/10): limite adattivo
        if hist_xlim is None or not np.isfinite(hist_xlim) or hist_xlim <= 0:  # 15/10: anche None
            hist_xlim = float(np.max(combined)) or None
        plot_hist_two(norm_sub, anom_sub, name, os.path.join(output_dir, f"{tag}_hist.png"), x_limit=hist_xlim)
        # NUOVO: stessa distribuzione con asse X logaritmico (niente schiacciamento)
        plot_hist_log_two(norm_sub, anom_sub, name, os.path.join(output_dir, f"{tag}_hist_log.png"))
        scores_by_dataset[dataset] = (norm_sub, anom_sub)  # NUOVO
        plot_boxplot_two(norm_sub, anom_sub, name, os.path.join(output_dir, f"{tag}_boxplot.png"))
        plot_cdf_two(norm_sub, anom_sub, name, os.path.join(output_dir, f"{tag}_cdf.png"))

        # Per-image stats
        means_norm = df_norm.groupby("image_name")["patch_score"].mean().to_numpy()
        stds_norm = df_norm.groupby("image_name")["patch_score"].std().to_numpy()
        means_anom = df_anom.groupby("image_name")["patch_score"].mean().to_numpy()
        stds_anom = df_anom.groupby("image_name")["patch_score"].std().to_numpy()

        def _hist_safe(arr, title, fname):
            # 768vec: 1 patch per immagine -> std per-immagine = NaN -> salta il grafico
            arr = np.asarray(arr, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                print(f"[INFO] Skip '{title}': nessun valore finito (es. 1 patch/immagine).")
                return
            plt.figure(figsize=(10, 6))
            plt.hist(arr, bins=50, alpha=0.7)
            plt.title(title)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, fname))
            plt.close()

        # _hist_safe(means_norm, f"Normal per-image mean ({tag})", f"{tag}_norm_means.png")       # ORIGINALE
        # _hist_safe(stds_norm,  f"Normal per-image std ({tag})",  f"{tag}_norm_stds.png")         # ORIGINALE
        # _hist_safe(means_anom, f"Anomalous per-image mean ({tag})", f"{tag}_anom_means.png")     # ORIGINALE
        # _hist_safe(stds_anom,  f"Anomalous per-image std ({tag})",  f"{tag}_anom_stds.png")      # ORIGINALE
        # NUOVO (19/10): stessi grafici, titolo pulito (nomi file invariati)
        _hist_safe(means_norm, f"Normal per-image mean — {name}", f"{tag}_norm_means.png")
        _hist_safe(stds_norm,  f"Normal per-image std — {name}",  f"{tag}_norm_stds.png")
        _hist_safe(means_anom, f"Anomalous per-image mean — {name}", f"{tag}_anom_means.png")
        _hist_safe(stds_anom,  f"Anomalous per-image std — {name}",  f"{tag}_anom_stds.png")

    # NUOVO: per ogni coppia <...frozen...> / <...finetuned...> presente,
    # grafico affiancato con gli stessi bin.
    for ds_name in list(scores_by_dataset):
        ov = overrides_by_dataset.get(ds_name) or {}  # NUOVO (20/10)
        # if "frozen" not in ds_name:  # 19/10
        if "frozen" not in ds_name and "pair" not in ov:  # NUOVO (20/10): anche le voci con "pair" esplicito
            continue
        # ft_name = ds_name.replace("frozen", "finetuned")  # 19/10
        ft_name = ov.get("pair", ds_name.replace("frozen", "finetuned"))  # NUOVO (20/10)
        if ft_name in scores_by_dataset:
            # pair_tag = f"{method}_{ds_name.replace('frozen', 'frozen_vs_finetuned')}"  # ORIGINALE
            # pair_tag = f"{method}_{_file_name(ds_name).replace('frozen', 'frozen_vs_finetuned')}"  # 19/10
            # NUOVO (20/10): se il nome non contiene "frozen" (es. floga_baseline) aggiungo
            # "_vs_finetuned", altrimenti il file sovrascriverebbe il *_hist_log.png singolo
            if "frozen" in ds_name:
                pair_tag = f"{method}_{_file_name(ds_name).replace('frozen', 'frozen_vs_finetuned')}"
            else:
                pair_tag = f"{method}_{_file_name(ds_name)}_vs_finetuned"
            # NUOVO (19/10): titolo pulito, es. "Copernicus-FM (PatchCore), ActiveFire geomatched"
            # pair_name = _display_name(method, ds_name, overrides_by_dataset.get(ds_name)).replace(" frozen", "")  # 19/10
            pair_name = _display_name(method, ds_name, ov, dataset_label).replace(" frozen", "")  # NUOVO (20/10)
            plot_hist_pair_frozen_ft(
                scores_by_dataset[ds_name], scores_by_dataset[ft_name],
                # pair_tag.replace("_", " "),  # ORIGINALE: nome interno della cartella nel titolo
                pair_name,
                os.path.join(output_dir, f"{pair_tag}_hist_log.png"),
            )
        else:
            print(f"[INFO] Nessun finetuned trovato per {ds_name} ({method}): niente grafico affiancato.")

    return summary_rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Patch score distribution analysis — UniverSat frozen vs finetuned, "
                    "PatchCore e SubspaceAD in un colpo solo (grafici in un'unica cartella)."
    )
    # Due cartelle risultati (i due metodi salvano in posti diversi).
    parser.add_argument("--patchcore-dir", default=None,
                        help="Root risultati PatchCore (es. /data/datasets/ndepalma/patchcore/results)")
    parser.add_argument("--subspacead-dir", default=None,
                        help="Root risultati SubspaceAD (es. /data/datasets/ndepalma/subspaceAD/results)")
    # Retro-compatibile: modalita' singola.
    parser.add_argument("--results-dir", default=None, help="(vecchio) Root results per un solo metodo")
    parser.add_argument("--method", choices=["subspacead", "patchcore"], default="subspacead",
                        help="Metodo per la modalita' singola (--results-dir)")

    parser.add_argument("--output-dir", default="patchscore_analysis_anysat",
                        help="Cartella UNICA dove finiscono tutti i grafici (nomi prefissati col metodo)")
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coreset", default="random")
    parser.add_argument("--sampling-ratio", default="0.1")
    # NUOVO (20/10): quale gruppo di dataset analizzare.
    #   geomatched -> lista DATASETS (ActiveFire geomatched), default = come prima
    #   floga      -> lista DATASETS_FLOGA (titolo ", FLOGA"; dal 20/10 pomeriggio
    #                 anche PatchCore, dalle cartelle scritte per esteso)
    #   geomatched8b -> lista DATASETS_GEO8B (NUOVO 10/11: geomatched a 8 bande)
    # parser.add_argument("--set", dest="dataset_set", choices=["geomatched", "floga"], default="geomatched",
    #                     help="geomatched = lista DATASETS (default); floga = lista DATASETS_FLOGA (PatchCore + SubspaceAD)")  # 20/10
    parser.add_argument("--set", dest="dataset_set", choices=["geomatched", "floga", "geomatched8b"], default="geomatched",
                        help="geomatched = lista DATASETS (default); floga = lista DATASETS_FLOGA (PatchCore + SubspaceAD); "
                             "geomatched8b = lista DATASETS_GEO8B (ActiveFire geomatched a 8 bande)")
    args = parser.parse_args()

    # Costruisci la lista dei run (metodo, results_dir).
    runs = []
    if args.subspacead_dir:
        runs.append(("subspacead", args.subspacead_dir))
    if args.patchcore_dir:
        runs.append(("patchcore", args.patchcore_dir))
    if not runs:
        if not args.results_dir:
            parser.error("Passa --patchcore-dir e/o --subspacead-dir (oppure --results-dir + --method).")
        runs.append((args.method, args.results_dir))

    # NUOVO (20/10): scelta della lista. FLOGA = solo SubspaceAD: i nomi di
    # DATASETS_FLOGA sono cartelle di subspaceAD/results; in patchcore/results
    # cartelle con lo stesso nome potrebbero essere altri esperimenti.
    if args.dataset_set == "floga":
        datasets, dataset_label = DATASETS_FLOGA, "FLOGA"
        # if any(m == "patchcore" for m, _ in runs):   # 20/10 mattina: FLOGA solo SubspaceAD
        #     print("[INFO] --set floga: salto PatchCore (le voci FLOGA sono solo risultati SubspaceAD).")
        #     runs = [(m, d) for m, d in runs if m != "patchcore"]
        # if not runs:
        #     parser.error("--set floga richiede --subspacead-dir.")
        # NUOVO (20/10 pomeriggio): PatchCore SI', ma solo dalle cartelle scritte
        # per esteso in DATASETS_FLOGA (mai per nome uguale a quello SubspaceAD).
        # require_override = {"patchcore"}  # 20/10 pomeriggio
        require_override = {"patchcore", "subspacead"}  # NUOVO (20/10 sera): ora tutte le cartelle FLOGA sono scritte per esteso
    elif args.dataset_set == "geomatched8b":  # NUOVO (10/11): geomatched a 8 bande
        datasets, dataset_label = DATASETS_GEO8B, None
        require_override = {"patchcore", "subspacead"}  # cartelle scritte per esteso in DATASETS_GEO8B
    else:
        datasets, dataset_label = DATASETS, None
        require_override = set()  # NUOVO (20/10 pomeriggio): geomatched come prima
    print(f"[INFO] Gruppo di dataset: {args.dataset_set} ({len(datasets)} voci)")

    ensure_dir(args.output_dir)
    all_summary = []
    for method, results_dir in runs:
        rows = process_method(
            method=method, results_dir=results_dir, output_dir=args.output_dir,
            # datasets=DATASETS, max_samples=args.max_samples, seed=args.seed,  # 19/10
            datasets=datasets, max_samples=args.max_samples, seed=args.seed,    # NUOVO (20/10)
            coreset=args.coreset, sampling_ratio=args.sampling_ratio,
            dataset_label=dataset_label,                                        # NUOVO (20/10)
            require_override=require_override,                                  # NUOVO (20/10 pomeriggio)
        )
        all_summary.extend(rows)

    # Summary combinato (tutti i metodi insieme) nella stessa cartella.
    # NUOVO: nome generico (non solo UniverSat, ora confrontiamo anche
    # HyperFree vs Copernicus-FM) - vecchio nome commentato, non cancellato.
    # combined = os.path.join(args.output_dir, "summary_all_universat.csv")
    combined = os.path.join(args.output_dir, "summary_all.csv")
    pd.DataFrame(all_summary).to_csv(combined, index=False)
    print(f"\n[INFO] Summary combinato -> {combined}")
    print("[INFO] DONE.")


if __name__ == "__main__":
    main()

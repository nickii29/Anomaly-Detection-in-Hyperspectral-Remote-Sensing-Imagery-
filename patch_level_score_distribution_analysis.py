import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend headless (nessun display su server via SSH)
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import roc_curve, roc_auc_score  # NEW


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


# --------------------------------------------------------------------------
# Plotting utilities
# --------------------------------------------------------------------------

def plot_hist_two(norm_scores, anom_scores, name, outpath, bins=100, x_limit=None):
    print(f"[INFO] Plotting histogram → {outpath}")
    plt.figure(figsize=(10, 6))
    d_min = 0.0 if x_limit is not None else min(np.min(norm_scores), np.min(anom_scores))
    d_max = x_limit if x_limit is not None else max(np.max(norm_scores), np.max(anom_scores))
    common_bins = np.linspace(d_min, d_max, bins)
    plt.hist(norm_scores, bins=common_bins, density=True, alpha=0.5, label="Normal", color='tab:blue')
    plt.hist(anom_scores, bins=common_bins, density=True, alpha=0.5, label="Anomalous", color='tab:orange')
    if x_limit is not None:
        plt.xlim(0, x_limit)
    plt.xlabel("Patch anomaly score")
    plt.ylabel("Density")
    plt.title(f"Histogram (Normal vs Anomalous) — {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_boxplot_two(norm_scores, anom_scores, name, outpath):
    print(f"[INFO] Plotting boxplot → {outpath}")
    plt.figure(figsize=(10, 6))
    plt.boxplot([norm_scores, anom_scores], labels=["Normal", "Anomalous"], showfliers=False)
    plt.ylabel("Patch anomaly score")
    plt.title(f"Boxplot (Normal vs Anomalous) — {name}")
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
    plt.title(f"CDF (Normal vs Anomalous) — {name}")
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
    plt.title(f"Patch-level ROC — {name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    return auc


# --------------------------------------------------------------------------
# Dataset da analizzare (HyperFree frozen + finetuned su ActiveFire).
# Il secondo valore e' il tau usato dal SubspaceAD (ignorato da PatchCore).
# I nomi devono combaciare con i --dataset-name usati in PatchCore/SubspaceAD.
# --------------------------------------------------------------------------
DATASETS = [
    ("activefire_frozen_anysat", 0.99),
    ("activefire_finetuned_anysat", 0.99),

    # --- gia' generati / da fare (scommenta all'occorrenza) ---
    # ("activefire_frozen", 0.99),
    # ("activefire_finetuned", 0.99),
    # ("activefire_frozen_copernicus", 0.99),
    # ("activefire_finetuned_copernicus", 0.99),
    # ("activefire_frozen_universat", 0.99),
    # ("activefire_finetuned_universat", 0.99),
]


# --------------------------------------------------------------------------
# Analisi per UN metodo (subspacead o patchcore) su una results-dir.
# I file salvati sono prefissati col metodo -> tutto in un'unica output-dir.
# --------------------------------------------------------------------------
def process_method(method, results_dir, output_dir, datasets,
                   max_samples, seed, coreset, sampling_ratio):
    rng = np.random.default_rng(seed)
    summary_rows = []

    print("\n==============================")
    print(f" Patch Score Analysis — method={method}  |  results={results_dir}")
    print("==============================\n")

    for dataset, tau_value in datasets:
        tag = f"{method}_{dataset}"   # prefisso col metodo -> niente sovrascritture
        print(f"\n[INFO] Processing: {dataset}  (method={method})")

        if method == "patchcore":
            patches_csv = os.path.join(results_dir, dataset, coreset, f"{sampling_ratio}_patches.csv")
            imglevel_csv = os.path.join(results_dir, dataset, coreset, f"{sampling_ratio}.csv")
        else:  # subspacead
            tau_str = str(float(tau_value)) if tau_value is not None else "0.99"
            rho_str = "0.05"
            patches_csv = os.path.join(results_dir, dataset, "subspacead", f"tau_{tau_str}_rho_{rho_str}_patches.csv")
            imglevel_csv = os.path.join(results_dir, dataset, "subspacead", f"tau_{tau_str}_rho_{rho_str}.csv")

        if not os.path.exists(patches_csv) or not os.path.exists(imglevel_csv):
            print(f"[WARNING] File mancanti per {dataset} ({method}), salto.\n"
                  f"          {imglevel_csv}\n          {patches_csv}")
            continue

        df_img = pd.read_csv(imglevel_csv)
        df_p = pd.read_csv(patches_csv)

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
        auroc_val = plot_roc_curve_patch(y_true, y_scores, tag.replace("_", " "), roc_outpath)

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
        })

        norm_sub = subsample(norm_scores, max_samples, rng)
        anom_sub = subsample(anom_scores, max_samples, rng)
        name = tag.replace("_", " ")

        # Gli score hanno una coda lunga (pochi patch con score altissimo) che
        # stira l'asse X e schiaccia tutto sullo 0. Invece di fissare il limite
        # a mano (fragile: dipende dal dataset), lo rendo ADATTIVO ai dati:
        # taglio l'asse al 99.5 percentile degli score, cosi' la zona informativa
        # riempie il grafico e la coda estrema non lo appiattisce.
        combined = np.concatenate([norm_sub, anom_sub])
        hist_xlim = float(np.percentile(combined, 99.5))
        if not np.isfinite(hist_xlim) or hist_xlim <= 0:
            hist_xlim = float(np.max(combined)) or None
        plot_hist_two(norm_sub, anom_sub, name, os.path.join(output_dir, f"{tag}_hist.png"), x_limit=hist_xlim)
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

        _hist_safe(means_norm, f"Normal per-image mean ({tag})", f"{tag}_norm_means.png")
        _hist_safe(stds_norm,  f"Normal per-image std ({tag})",  f"{tag}_norm_stds.png")
        _hist_safe(means_anom, f"Anomalous per-image mean ({tag})", f"{tag}_anom_means.png")
        _hist_safe(stds_anom,  f"Anomalous per-image std ({tag})",  f"{tag}_anom_stds.png")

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

    ensure_dir(args.output_dir)
    all_summary = []
    for method, results_dir in runs:
        rows = process_method(
            method=method, results_dir=results_dir, output_dir=args.output_dir,
            datasets=DATASETS, max_samples=args.max_samples, seed=args.seed,
            coreset=args.coreset, sampling_ratio=args.sampling_ratio,
        )
        all_summary.extend(rows)

    # Summary combinato (tutti i metodi insieme) nella stessa cartella.
    combined = os.path.join(args.output_dir, "summary_all_anysat.csv")
    pd.DataFrame(all_summary).to_csv(combined, index=False)
    print(f"\n[INFO] Summary combinato -> {combined}")
    print("[INFO] DONE.")


if __name__ == "__main__":
    main()

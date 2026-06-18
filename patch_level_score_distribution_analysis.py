import os
import argparse
import numpy as np
import pandas as pd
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

'''
def plot_hist_two(norm_scores, anom_scores, name, outpath, bins=100):
    """Normal vs anomalous histogram"""
    print(f"[INFO] Plotting histogram → {outpath}")
    plt.figure(figsize=(10, 6))
    plt.hist(norm_scores, bins=bins, density=True, alpha=0.5, label="Normal")
    plt.hist(anom_scores, bins=bins, density=True, alpha=0.5, label="Anomalous")
    plt.xlabel("Patch anomaly score")
    plt.ylabel("Density")
    plt.title(f"Histogram (Normal vs Anomalous) — {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
'''

def plot_hist_two(norm_scores,
                  anom_scores,
                  name,
                  outpath,
                  bins=100,
                  x_limit=None):

    print(f"[INFO] Plotting histogram → {outpath}")

    plt.figure(figsize=(10, 6))

    # --- CORREZIONE: Calcolo dei bin comuni per uniformare lo spessore ---
    # Troviamo il minimo e il massimo assoluti tra i due set di dati
    # Se x_limit è impostato, lo usiamo come massimo per definire i bin nel range visibile
    d_min = min(np.min(norm_scores), np.min(anom_scores))
    d_max = x_limit if x_limit is not None else max(np.max(norm_scores), np.max(anom_scores))
    
    # Creiamo un array di confini per le colonne (bin edges)
    common_bins = np.linspace(d_min, d_max, bins)
    # --------------------------------------------------------------------

    plt.hist(
        norm_scores,
        bins=common_bins,  # Forza l'uso dei bin comuni
        density=True,
        alpha=0.5,
        label="Normal",
        color='tab:blue'
    )

    plt.hist(
        anom_scores,
        bins=common_bins,  # Forza l'uso dei bin comuni
        density=True,
        alpha=0.5,
        label="Anomalous",
        color='tab:orange'
    )

    # Fissa asse X per la visualizzazione finale
    if x_limit is not None:
        plt.xlim(-5, x_limit)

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
    """NEW: ROC curve and AUROC for patch-level scores."""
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
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extended anomaly score distribution analysis (normal + anomalous + heterogeneous)"
    )
    parser.add_argument("--results-dir", required=True, help="Root results folder")
    parser.add_argument("--output-dir", default="patchscore_analysis_extended", help="Where to save plots")
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    rng = np.random.default_rng(args.seed)

    # Homogeneous datasets
    homogeneous = [
        #"copernicuspretrain",
        #"hyperseg",
        #"hyperseg8bands",
        #"spectralearth",
        #"spectralearth7bands",
        #"floganormal",
        #"flogatestsemisupervised",
        #"flogatestfinetuningsemisupervisedfirstrun",
        #"flogatestfinetuningsemisupervisedsecondrun",
        #"flogatestfinetuningsemisupervisedfourthrun",
        #"baseline_copernicus_floga",
        #"baseline_hyperfree_floga",
        #"floga_semisupervised_hyperfree",
        #"finetuned_copernicus_nuovi_split",
        #"finetuned_copernicus_margin100",
        #"flogatest_anysat_baseline",
        "flogatest_anysat_finetuning"
    ]

    # Heterogeneous mixed pairs
    mixed_dir = os.path.join(args.results_dir, "mixed")
    heterogeneous = []
    if os.path.exists(mixed_dir):
        mixed_paths = [
            f for f in os.listdir(mixed_dir)
            if f.endswith(".csv") and not f.endswith("_patches.csv")
        ]
        heterogeneous = [m.replace(".csv", "") for m in mixed_paths]

    all_datasets = [(d, False) for d in homogeneous] #+ [(d, True) for d in heterogeneous]

    # Summary CSV rows
    summary_rows = []

    print("\n==============================")
    print(" Extended Patch Score Analysis")
    print("==============================\n")

    for dataset, is_mixed in all_datasets:

        print(f"\n========================================")
        print(f"[INFO] Processing: {dataset}  (mixed={is_mixed})")
        print("========================================")

        if not is_mixed:
            patches_csv = os.path.join(args.results_dir, dataset, "random", "0.1_patches.csv")
            imglevel_csv = os.path.join(args.results_dir, dataset, "random", "0.1.csv")
        else:
            patches_csv = os.path.join(args.results_dir, "mixed", f"{dataset}_patches.csv")
            imglevel_csv = os.path.join(args.results_dir, "mixed", f"{dataset}.csv")

        if not os.path.exists(patches_csv) or not os.path.exists(imglevel_csv):
            print(f"[WARNING] Missing files for {dataset}, skipping.")
            continue

        df_img = pd.read_csv(imglevel_csv)
        df_p = pd.read_csv(patches_csv)

        # Identify normal and anomalous images
        normal_images = set(df_img[df_img["label"] == 0]["image_name"].tolist())
        anomalous_images = set(df_img[df_img["label"] == 1]["image_name"].tolist())

        # Normal patches
        df_norm = df_p[df_p["image_name"].isin(normal_images)]
        # Anomalous patches
        df_anom = df_p[df_p["image_name"].isin(anomalous_images)]

        if len(df_norm) == 0 or len(df_anom) == 0:
            print(f"[WARNING] Dataset {dataset} has empty normal or anomalous patches — skipping plots.")
            continue

        norm_scores = df_norm["patch_score"].astype(float).to_numpy()
        anom_scores = df_anom["patch_score"].astype(float).to_numpy()

        # --------- NEW: AUROC on patch scores ----------
        y_true = np.concatenate([
            np.zeros(len(norm_scores), dtype=int),
            np.ones(len(anom_scores), dtype=int),
        ])
        y_scores = np.concatenate([norm_scores, anom_scores])

        roc_outpath = os.path.join(args.output_dir, f"{dataset}_roc.png")
        auroc_val = plot_roc_curve_patch(y_true, y_scores, dataset.replace("_", " "), roc_outpath)
        # ------------------------------------------------

        # Global statistics
        summary_rows.append({
            "dataset": dataset,
            "num_norm_patches": len(norm_scores),
            "num_anom_patches": len(anom_scores),
            "mean_norm": float(np.mean(norm_scores)),
            "mean_anom": float(np.mean(anom_scores)),
            "std_norm": float(np.std(norm_scores)),
            "std_anom": float(np.std(anom_scores)),
            "p95_norm": float(np.percentile(norm_scores, 95)),
            "p95_anom": float(np.percentile(anom_scores, 95)),
            "auroc_patches": float(auroc_val),  # NEW
        })

        # Subsample for visualization
        norm_sub = subsample(norm_scores, args.max_samples, rng)
        anom_sub = subsample(anom_scores, args.max_samples, rng)

        # --- Plots ---
        name = dataset.replace("_", " ")

        plot_hist_two(norm_sub, anom_sub, name, os.path.join(args.output_dir, f"{dataset}_hist.png"), x_limit=None)
        plot_boxplot_two(norm_sub, anom_sub, name, os.path.join(args.output_dir, f"{dataset}_boxplot.png"))
        plot_cdf_two(norm_sub, anom_sub, name, os.path.join(args.output_dir, f"{dataset}_cdf.png"))

        # Per-image stats
        # Normal images
        means_norm = df_norm.groupby("image_name")["patch_score"].mean().to_numpy()
        stds_norm = df_norm.groupby("image_name")["patch_score"].std().to_numpy()
        # Anomalous images
        means_anom = df_anom.groupby("image_name")["patch_score"].mean().to_numpy()
        stds_anom = df_anom.groupby("image_name")["patch_score"].std().to_numpy()

        # Normal per-image
        plt.figure(figsize=(10, 6))
        plt.hist(means_norm, bins=50, alpha=0.7)
        plt.title(f"Normal per-image mean ({dataset})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{dataset}_norm_means.png"))
        plt.close()

        plt.figure(figsize=(10, 6))
        plt.hist(stds_norm, bins=50, alpha=0.7)
        plt.title(f"Normal per-image std ({dataset})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{dataset}_norm_stds.png"))
        plt.close()

        # Anomalous per-image
        plt.figure(figsize=(10, 6))
        plt.hist(means_anom, bins=50, alpha=0.7)
        plt.title(f"Anomalous per-image mean ({dataset})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{dataset}_anom_means.png"))
        plt.close()

        plt.figure(figsize=(10, 6))
        plt.hist(stds_anom, bins=50, alpha=0.7)
        plt.title(f"Anomalous per-image std ({dataset})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{dataset}_anom_stds.png"))
        plt.close()

    # Save summary CSV
    summary_path = os.path.join(args.output_dir, "summary_extended_statistics.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"\n[INFO] Summary statistics saved to: {summary_path}")
    print("[INFO] DONE.")


if __name__ == "__main__":
    main()
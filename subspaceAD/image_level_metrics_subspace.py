#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
)

def load_scores_from_single_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Legge gli score e le label dal CSV generato da SubspaceAD.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Risultati CSV non trovati al percorso: {csv_path}")

    df = pd.read_csv(csv_path)

    if "score" in df.columns:
        df = df.rename(columns={"score": "anomaly_score"})

    required_cols = {"anomaly_score", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Il CSV deve contenere {required_cols}. Colonne attuali: {df.columns.tolist()}")

    scores = df["anomaly_score"].values.astype(float)
    labels = df["label"].values.astype(int)

    return scores, labels

def evaluate(scores, labels, strategy="f1", percentile=95):
    """
    Calcola la soglia ottimale e le metriche di valutazione.
    """
    if strategy == "f1":
        from sklearn.metrics import precision_recall_curve
        prec, rec, thresholds = precision_recall_curve(labels, scores)

        f1s = 2 * prec * rec / (prec + rec + 1e-8)
        best_idx = np.argmax(f1s)
        threshold = thresholds[best_idx]

    elif strategy == "percentile":
        threshold = np.percentile(scores[labels == 0], percentile)
    else:
        raise ValueError("Strategia di calcolo soglia non valida.")

    preds = (scores > threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": (preds == labels).mean(),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1_score": f1_score(labels, preds, zero_division=0),
        "auroc": roc_auc_score(labels, scores),
        "confusion_matrix": confusion_matrix(labels, preds),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=str, default="../../../data/datasets/SubspaceAD/results",
                        help="Cartella principale dei risultati (es. dove salva full_subspacead_pipeline).")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Nome del dataset (es. 'floga_baseline' o 'floga_finetuned').")
    
    # Parametri di naming di SubspaceAD
    parser.add_argument("--tau", type=float, default=0.99, help="Soglia PCA usata in fase di estrazione")
    parser.add_argument("--rho", type=float, default=0.05, help="Percentuale TVaR usata in fase di estrazione")
    
    parser.add_argument("--strategy", type=str, choices=["f1", "percentile"], default="f1")
    parser.add_argument("--percentile", type=int, default=95)
    args = parser.parse_args()

    # Compone il percorso del file CSV esatto
    csv_path = Path(args.results_root) / args.dataset / "subspacead" / f"tau_{args.tau}_rho_{args.rho}.csv"
    
    print(f"[INFO] Leggo gli score da: {csv_path}")
    scores, labels = load_scores_from_single_csv(csv_path)

    print(f"[INFO] Caricati {len(scores)} campioni "
          f"({(labels==1).sum()} anomali, {(labels==0).sum()} normali)")

    metrics = evaluate(scores, labels, strategy=args.strategy, percentile=args.percentile)

    print("\n==== Metriche di Valutazione (SubspaceAD) ====")
    for key, val in metrics.items():
        if key == "confusion_matrix":
            print(f"Confusion Matrix:\n{val}")
        else:
            print(f"{key:>16}: {val:.4f}")

if __name__ == "__main__":
    main()
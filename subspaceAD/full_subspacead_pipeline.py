#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import torch
from tqdm import tqdm

# ============================================================================
# SUBSPACE AD 
# ============================================================================
class SubspaceADBank:
    """
    Modella la normalità tramite PCA.
    Calcolo incrementale per non saturare la RAM/VRAM con migliaia di file .pt.
    """
    def __init__(self, tau=0.99, rho=0.05, device="cuda:0"):
        self.tau = tau  # Varianza spiegata dalla PCA (es. 99%)
        self.rho = rho  # TVaR: Percentuale di pixel per lo score immagine (es. top 5%)
        self.device = torch.device(device)
        self.mu = None
        self.C = None

    def build(self, feature_files):
        """Calcola la PCA (Media e Covarianza) sui file _pre in modo incrementale."""
        print(f"[SubspaceAD] Inizio fitting su {len(feature_files)} file...")
        
        # 1. Calcolo della Media incrementale
        sum_x = None
        n_patches = 0
        C_dim = None

        print("[SubspaceAD] Passo 1/3: Calcolo del Vettore Medio (\u03bc)...")
        for p in tqdm(feature_files, desc="Mean"):
            t = torch.load(p, map_location=self.device) # Shape: [C, H, W]
            C_dim, H, W = t.shape
            t_flat = t.view(C_dim, -1).T # Shape: [H*W, C]
            
            if sum_x is None:
                sum_x = torch.zeros(C_dim, device=self.device)
            
            sum_x += t_flat.sum(dim=0)
            n_patches += (H * W)

        self.mu = sum_x / n_patches

        # 2. Calcolo della Matrice di Covarianza incrementale
        print("[SubspaceAD] Passo 2/3: Calcolo della Matrice di Covarianza (\u03a3)...")
        cov = torch.zeros((C_dim, C_dim), device=self.device)
        for p in tqdm(feature_files, desc="Covariance"):
            t = torch.load(p, map_location=self.device)
            t_flat = t.view(C_dim, -1).T # [H*W, C]
            
            x_centered = t_flat - self.mu
            cov += x_centered.T @ x_centered # Aggiornamento covarianza
            
        cov /= (n_patches - 1)

        # 3. Decomposizione PCA (Autovalori e Autovettori)
        print("[SubspaceAD] Passo 3/3: Estrazione Componenti Principali (PCA)...")
        L, V = torch.linalg.eigh(cov)
        
        # Ordina in ordine decrescente
        L, idx = torch.sort(L, descending=True)
        V = V[:, idx]

        # Taglia le componenti basate sulla soglia tau (es. 0.99)
        explained_variance = torch.cumsum(L, dim=0) / torch.sum(L)
        r = torch.searchsorted(explained_variance, self.tau).item() + 1
        self.C = V[:, :r]
        
        print(f"[SubspaceAD] Fitting completato! Trattenute {r}/{C_dim} componenti (Tau={self.tau}).")

    # NUOVO: save/load del modello fittato (mu, C). Serve per poter riusare LO
    # STESSO sottospazio normale (fittato una volta sui "_pre" del TEST) anche
    # per scorare il VAL set nel calcolo della soglia GMATICS-comparabile
    # (pixel_level_metrics.py): senza questo, ogni run rifitta la PCA da zero
    # sui "_pre" della cartella che gli passi, e VAL/TEST finiscono scorati
    # rispetto a due sottospazi normali DIVERSI, quindi non confrontabili -
    # la soglia scelta su VAL non ha garanzia di trasferirsi al TEST.
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"mu": self.mu.cpu(), "C": self.C.cpu(), "tau": self.tau, "rho": self.rho},
            path,
        )
        print(f"[SubspaceAD] Modello salvato in {path}")

    def load(self, path) -> None:
        path = Path(path)
        state = torch.load(path, map_location=self.device)
        self.mu = state["mu"].to(self.device)
        self.C = state["C"].to(self.device)
        print(
            f"[SubspaceAD] Modello caricato da {path} "
            f"(mu shape={tuple(self.mu.shape)}, C shape={tuple(self.C.shape)}, "
            f"tau salvato={state.get('tau')}, rho salvato={state.get('rho')})"
        )

    def compute_anomaly_scores(self, test_files):
        """Calcola l'Anomaly Score proiettando le feature _post sul sottospazio."""
        image_scores = []
        patch_scores = {}
        
        print("[SubspaceAD] Calcolo degli Anomaly Score (Inferenza)...")
        for p in tqdm(test_files, desc="Scoring"):
            t = torch.load(p, map_location=self.device)
            C_dim, H, W = t.shape
            t_flat = t.view(C_dim, -1).T # [H*W, C]
            
            # Proiezione e Calcolo Errore (Residuale L2 al quadrato)
            x_centered = t_flat - self.mu
            x_proj = x_centered @ self.C @ self.C.T
            res = torch.norm(x_centered - x_proj, p=2, dim=1) ** 2 # Shape: [H*W]
            
            # TVaR Aggregation (Image Level Score)
            res_sorted, _ = torch.sort(res, descending=True)
            num_pixels = max(1, int(len(res_sorted) * self.rho)) # Prende il top rho%
            img_score = res_sorted[:num_pixels].mean().item()
            
            name = p.name
            image_scores.append((name, img_score))
            patch_scores[name] = res.cpu().numpy().tolist()
            
        return image_scores, patch_scores

# ============================================================================
# LOGICA DI SPLIT E GESTIONE CSV
# ============================================================================
def load_label_map(labels_csv: Path) -> dict:
    label_map = {}
    with labels_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label_map[row["sample_name"]] = int(row["label"])
    return label_map

def build_and_score_pipeline_single(
    features_folder: Path,
    labels_csv: Path,
    result_csv: Path,
    tau: float,
    rho: float,
    device: str,
    # NUOVO: percorsi opzionali per riusare/persistere il modello PCA fittato
    # (vedi commento su SubspaceADBank.save/load sopra).
    save_model_path=None,
    load_model_path=None,
) -> None:
    
    print("[INFO] Loading labels from CSV:", labels_csv)
    label_map = load_label_map(labels_csv)

    print("[INFO] Listing feature files from:", features_folder)
    # RIMOSSO UTILS: Usiamo la funzione nativa di Python per trovare i file .pt
    all_files = list(features_folder.rglob("*.pt"))
    if not all_files:
        raise FileNotFoundError(f"Nessun file .pt trovato in {features_folder}")
    
    memory_files = []      # Solo PRE (Modello Normalità)
    test_files = []        # Solo POST (Test Set)

    for p in all_files:
        stem = p.stem
        if stem not in label_map:
            continue
            
        lbl = label_map[stem]

        if "_pre" in stem.lower():
            if lbl == 1:
                print(f"[WARN] Immagine _pre etichettata come anomala! Stem: {stem}")
            memory_files.append(p)
        elif "_post" in stem.lower():
            test_files.append(p)

    print(f"[INFO] Using {len(memory_files)} PRE images for PCA Subspace Fitting.")
    print(f"[INFO] Test set contains {len(test_files)} POST images.")

    # 1. Costruisce il modello PCA (oppure carica un modello gia' fittato -
    # vedi commento su SubspaceADBank.save/load: serve a scorare VAL e TEST
    # rispetto allo STESSO sottospazio normale, per una soglia confrontabile).
    bank = SubspaceADBank(tau=tau, rho=rho, device=device)
    if load_model_path is not None:
        # bank.build(memory_files)  # SKIP: si usa il modello gia' fittato
        bank.load(load_model_path)
    else:
        bank.build(memory_files)
        if save_model_path is not None:
            bank.save(save_model_path)

    # 2. Calcola i punteggi sulle immagini di test
    image_scores, patch_scores = bank.compute_anomaly_scores(test_files)

    print(f"[INFO] Saving results to {result_csv}")
    result_csv.parent.mkdir(parents=True, exist_ok=True)

    with result_csv.open("w") as f:
        f.write("image_name,anomaly_score,label\n")
        for name, score in image_scores:
            stem = Path(name).stem  
            label = label_map.get(stem, 0)
            f.write(f"{name},{score:.6f},{label}\n")

    patch_csv = result_csv.with_name(result_csv.stem + "_patches.csv")
    print(f"[INFO] Saving patch-level results to {patch_csv}")
    with patch_csv.open("w") as f:
        f.write("image_name,patch_index,patch_score\n")
        for image_name, patch_list in patch_scores.items():
            for idx, score in enumerate(patch_list):
                f.write(f"{image_name},{idx},{score:.6f}\n")

    print("[INFO] Pipeline SubspaceAD completata con successo.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-folder", type=str, required=True, help="Cartella con le feature estratte .pt")
    parser.add_argument("--labels-csv", type=str, required=True, help="CSV con le label")
    parser.add_argument("--results-root", type=str, default="results")
    parser.add_argument("--dataset-name", type=str, required=True)
    
    parser.add_argument("--tau", type=float, default=0.99, help="Varianza spiegata dalla PCA (default 0.99)")
    parser.add_argument("--rho", type=float, default=0.05, help="Percentuale TVaR (default 0.05 = top 5%)")
    
    parser.add_argument("--device", type=str, default="cuda:0")
    # NUOVO: save/load del modello PCA fittato, per riusare lo stesso
    # sottospazio normale tra run diverse (es. VAL calibrato sullo stesso
    # modello del TEST). Vedi commento su SubspaceADBank.save/load.
    parser.add_argument(
        "--save-model-path", type=str, default=None,
        help="Se dato, dopo il fitting salva il modello PCA (mu, C) a questo path.",
    )
    parser.add_argument(
        "--load-model-path", type=str, default=None,
        help="Se dato, carica un modello PCA gia' fittato invece di rifittarlo dai _pre.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    features_folder = Path(args.features_folder)
    labels_csv = Path(args.labels_csv)
    
    results_dir = Path(args.results_root) / args.dataset_name / "subspacead"
    result_csv = results_dir / f"tau_{args.tau}_rho_{args.rho}.csv"

    build_and_score_pipeline_single(
        features_folder=features_folder,
        labels_csv=labels_csv,
        result_csv=result_csv,
        tau=args.tau,
        rho=args.rho,
        device=args.device,
        save_model_path=args.save_model_path,
        load_model_path=args.load_model_path,
    )

if __name__ == "__main__":
    main()

"""
python3 train_finetune_anysat_floga_semisupervised.py \
  --data-root "/data/datasets/FLOGA" \
  --splits-root "/data/datasets/FLOGA/finetuning data/floga_splits" \
  --out-ckpt-dir "/home/ndepalma/anysat_ckpt" \
  --teacher-cache-path "/home/ndepalma/anysat_ckpt/teacher_cache.pt" \
  --img-size 128 \
  --batch-size 8 \
  --min-batch-size 4 \
  --epochs 10 \
  --lambda-center 1.0 \
  --lambda-anom 2.0 \
  --lambda-distill 1.0 \
  --anom-margin 4.0 \
  --tau 0.99 \
  --rho 0.05 \
  --load-teacher-cache \
  --no-teacher-baseline \
  --device "cuda:0"###    """
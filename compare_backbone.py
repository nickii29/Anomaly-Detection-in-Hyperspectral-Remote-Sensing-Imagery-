#!/usr/bin/env python3
"""
Confronto PER-CAMPIONE dei tre backbone (AnySat / Copernicus / HyperFree)
a partire dai risultati image-level di PatchCore (0.1.csv).

Risponde alla domanda dei prof: "dove AnySat vince e dove perde rispetto agli
altri backbone?" — cosa che l'AUROC aggregato NON puo' dire.

Cosa fa:
  1. Carica i tre 0.1.csv (colonne: image_name, anomaly_score, label).
  2. CONTROLLO DI SICUREZZA: verifica che i tre file contengano le STESSE
     immagini. Se l'overlap non e' 100%, si ferma (niente join sbagliati).
  3. Converte lo score in PERCENTILE dentro ogni backbone (scale confrontabili).
  4. Definisce "beccata / mancata" con la soglia di Youden (max TPR-FPR) per
     ogni backbone -> soglia operativa difendibile, non arbitraria.
  5. Classifica ogni ANOMALIA in: facile_tutti / solo_anysat / anysat_manca /
     nessuno_becca / mista, e ordina per vantaggio relativo di AnySat.
  6. Salva un CSV completo e stampa i casi piu' interessanti da aprire
     nell'explorer (la colonna 'stem' coincide con 'label' nel CSV dell'UMAP).

Uso:
    conda activate embeddingprojector
    python compare_backbones_per_sample.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

# ============================================================
# CONFIG -- i tre file image-level (finetuned, stesso split)
# ============================================================
CSV = {
    "anysat":     "/home/ndepalma/anysat_results/flogatest_anysat_finetuning/random/0.1.csv",
    "copernicus": "/data/datasets/ndepalma/patchcore/results/finetuned_copernicus_margin100/random/0.1.csv",
    "hyperfree":  "/data/datasets/ndepalma/hyperfree/PatchCore/results/floga_semisupervised_hyperfree/random/0.1.csv",
}
REF = "anysat"                       # backbone di riferimento per il confronto
OUT_CSV = "per_sample_comparison.csv"
STRICT = True                        # True = si ferma se overlap < 100%

# ============================================================
# Caricamento + percentile + soglia di Youden per backbone
# ============================================================
def load(path):
    d = pd.read_csv(path)
    need = {"image_name", "anomaly_score", "label"}
    if not need.issubset(d.columns):
        raise SystemExit(f"{path}: colonne attese {need}, trovate {list(d.columns)}")
    d["stem"] = d["image_name"].astype(str).map(lambda n: os.path.splitext(n)[0])
    d["pct"] = d["anomaly_score"].rank(pct=True)          # percentile in [0,1]
    fpr, tpr, thr = roc_curve(d["label"], d["anomaly_score"])
    youden = thr[int(np.argmax(tpr - fpr))]               # soglia operativa
    d["caught"] = d["anomaly_score"] >= youden
    auroc = roc_auc_score(d["label"], d["anomaly_score"])
    auprc = average_precision_score(d["label"], d["anomaly_score"])
    return d, youden, auroc, auprc


data, thr, auroc, auprc = {}, {}, {}, {}
for name, path in CSV.items():
    if not os.path.exists(path):
        raise SystemExit(f"File non trovato: {path}")
    data[name], thr[name], auroc[name], auprc[name] = load(path)

print("=== Metriche aggregate (per contesto) ===")
print(f"{'backbone':>11} {'n':>7} {'anom':>5} {'AUROC':>7} {'AUPRC':>7} {'soglia':>9}")
for n in CSV:
    d = data[n]
    print(f"{n:>11} {len(d):7d} {int((d.label==1).sum()):5d} "
          f"{auroc[n]:7.3f} {auprc[n]:7.3f} {thr[n]:9.4f}")

# ============================================================
# CONTROLLO DI SICUREZZA: stesse immagini nei tre file?
# ============================================================
ref_stems = set(data[REF]["stem"])
print("\n=== Controllo overlap immagini (vs", REF, ") ===")
ok = True
for n in CSV:
    if n == REF:
        continue
    s = set(data[n]["stem"])
    ov = 100 * len(s & ref_stems) / len(ref_stems)
    extra, miss = len(s - ref_stems), len(ref_stems - s)
    print(f"{n:>11}: overlap {ov:6.2f}%  (in {n} ma non in {REF}: {extra}, "
          f"in {REF} ma non in {n}: {miss})")
    if ov < 100.0:
        ok = False

if not ok:
    msg = ("\nL'overlap NON e' 100%: i file non sono sullo stesso split. "
           "Il confronto per-campione non e' valido.")
    if STRICT:
        raise SystemExit(msg + " (metti STRICT=False per procedere comunque "
                               "sull'intersezione, a tuo rischio).")
    print(msg + " Procedo sull'intersezione perche' STRICT=False.")
else:
    print("OK: i tre file condividono esattamente le stesse immagini.")

# ============================================================
# Merge sullo stem
# ============================================================
def slim(d, name):
    return d[["stem", "label", "anomaly_score", "pct", "caught"]].rename(
        columns={"anomaly_score": f"score_{name}", "pct": f"pct_{name}",
                 "caught": f"caught_{name}", "label": f"label_{name}"})

m = slim(data[REF], REF)
for n in CSV:
    if n != REF:
        m = m.merge(slim(data[n], n).drop(columns=[f"label_{n}"]), on="stem", how="inner")

# coerenza etichette (devono essere uguali tra backbone, stesso split)
m = m.rename(columns={f"label_{REF}": "label"})
print(f"\nRighe dopo il merge: {len(m)}  | anomalie: {int((m.label==1).sum())}")

# ============================================================
# Solo anomalie -> classificazione e ranking
# ============================================================
others = [n for n in CSV if n != REF]
A = m[m.label == 1].copy()

# vantaggio relativo di AnySat = suo percentile - media percentili degli altri
A["delta_anysat"] = A[f"pct_{REF}"] - A[[f"pct_{n}" for n in others]].mean(axis=1)

caught_ref = A[f"caught_{REF}"]
caught_oth = A[[f"caught_{n}" for n in others]]

def categorize(row):
    cr = row[f"caught_{REF}"]
    co = [row[f"caught_{n}"] for n in others]
    if cr and all(co):
        return "facile_tutti"
    if cr and not any(co):
        return "solo_anysat"          # AnySat vince in modo netto
    if (not cr) and any(co):
        return "anysat_manca"         # AnySat perde
    if (not cr) and not any(co):
        return "nessuno_becca"        # candidata ad annotazione sbagliata
    return "mista"

A["categoria"] = A.apply(categorize, axis=1)

# ============================================================
# Riepilogo + salvataggio + casi da ispezionare
# ============================================================
print("\n=== Categorie delle 130 anomalie ===")
print(A["categoria"].value_counts().to_string())

cols = (["stem", "categoria", "delta_anysat"]
        + [f"pct_{n}" for n in CSV] + [f"caught_{n}" for n in CSV]
        + [f"score_{n}" for n in CSV])
A_out = A[cols].sort_values("delta_anysat", ascending=False).reset_index(drop=True)
A_out.to_csv(OUT_CSV, index=False)
print(f"\nSalvato confronto completo -> {OUT_CSV}")

def show(title, df):
    print(f"\n--- {title} ---")
    if df.empty:
        print("  (nessuno)")
        return
    for _, r in df.iterrows():
        pcts = "  ".join(f"{n}={r[f'pct_{n}']:.2f}" for n in CSV)
        print(f"  {r['stem']:40s}  {pcts}")

print("\n############  CASI DA APRIRE NELL'EXPLORER  ############")
print("(incolla lo 'stem' cercandolo nella colonna 'label' dell'UMAP explorer)")
show("DOVE ANYSAT VINCE (becca lui, gli altri no)",
     A[A.categoria == "solo_anysat"].sort_values("delta_anysat", ascending=False))
show("DOVE ANYSAT PERDE (lo mancano lui, lo prendono gli altri)",
     A[A.categoria == "anysat_manca"].sort_values("delta_anysat"))
show("NESSUNO LE BECCA (candidate ad annotazione sbagliata -> punto 2 TODO)",
     A[A.categoria == "nessuno_becca"])
print("\n[FATTO]")

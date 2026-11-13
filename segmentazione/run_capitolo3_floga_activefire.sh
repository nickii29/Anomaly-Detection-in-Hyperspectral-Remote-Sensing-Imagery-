#!/usr/bin/env bash
# =============================================================================
# run_capitolo3_floga_activefire.sh
# "Capitolo 3" del report (LIVELLO IMMAGINE: falsi negativi, falsi positivi,
# confronto tra backbone) per FLOGA e ActiveFire. Nessuna estrazione e nessuna
# metrica di segmentazione: legge solo i risultati PatchCore del TEST gia' esistenti
# (combinazioni_capitolo3_<dataset>.txt), le immagini PRE/POST e le maschere.
#
# Lancia dalla cartella principale del repo, nell'ambiente con torch (serve per i
# .pt di FLOGA), es.:
#     conda activate hyperfree
#     bash segmentazione/run_capitolo3_floga_activefire.sh 2>&1 | tee segmentazione/Outputs/log_capitolo3.txt
# Solo un dataset:   DATASETS=activefire bash segmentazione/run_capitolo3_floga_activefire.sh
# Opzioni in piu' (passate allo script python), es.:  ... run_capitolo3_floga_activefire.sh --workers 16
#
# Output: segmentazione/Outputs/capitolo3_<dataset>/ (CSV, figure, capitolo3_<dataset>.md
# e, se c'e' pandoc, capitolo3_<dataset>.docx).
# =============================================================================
set -u
DATASETS=${DATASETS:-"floga activefire"}
SEG=segmentazione
mkdir -p "$SEG/Outputs"
python3 -c "import numpy, pandas, scipy, sklearn, matplotlib, tifffile" 2>/dev/null || {
  echo "[ERRORE] mancano numpy/pandas/scipy/scikit-learn/matplotlib/tifffile: attiva l'ambiente giusto (es. conda activate hyperfree)."; exit 1; }
for DS in $DATASETS; do
  echo "=================== CAPITOLO 3: $DS ==================="
  if [[ "$DS" == "floga" ]] && ! python3 -c "import torch" 2>/dev/null; then
    echo "[ERRORE] per FLOGA serve torch (i .pt): attiva l'ambiente hyperfree. Salto FLOGA."; continue
  fi
  OUT="$SEG/Outputs/capitolo3_$DS"
  if python3 "$SEG/report_immagine_floga_activefire.py" --dataset "$DS" --out-dir "$OUT" "$@"; then
    if command -v pandoc >/dev/null 2>&1; then
      ( cd "$OUT" && pandoc "capitolo3_$DS.md" -o "capitolo3_$DS.docx" --resource-path=. ) \
        && echo "[OK] $OUT/capitolo3_$DS.docx" || echo "[WARN] conversione in .docx non riuscita (il .md c'e')."
    else
      echo "[INFO] pandoc non c'e': il capitolo e' in $OUT/capitolo3_$DS.md"
    fi
  else
    echo "[ERRORE] $DS fallito."
  fi
done

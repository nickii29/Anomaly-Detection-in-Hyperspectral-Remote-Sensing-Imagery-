#!/usr/bin/env bash
# =============================================================================
# run_segmentazione_activefire_baby.sh
# ActiveFire_baby -- PatchCore -- HyperFree, Copernicus, UniverSat (frozen+finetuned)
# Soglie sempre calibrate sul VAL (argmax F1 + TPR 70/80/90/95), metriche sul TEST.
#
# Per ogni combinazione lancia piu' configurazioni di pixel_level_metrics.py
# (vedi CONFIGS) e alla fine l'analisi qualitativa su tutte le combinazioni.
# Se esistono anche le varianti a griglia fine prodotte da
# segmentazione/sliding_window/run_sliding_window_activefire_baby.sh (suffissi _SW32,
# _SW16) vengono aggiunte automaticamente come combinazioni in piu'.
#
# Lancia dalla cartella principale del repo:
#     bash segmentazione/run_segmentazione_activefire_baby.sh            # 6 configurazioni base + analisi qualitativa
#     SET=nuove bash segmentazione/run_segmentazione_activefire_baby.sh  # SOLO le configurazioni nuove
#        (argmax F2, soglia relativa all'immagine, esclusione zone senza dati), senza
#        analisi qualitativa: le righe vengono AGGIUNTE allo stesso CSV, quelle gia'
#        presenti delle altre configurazioni restano invariate.
# Combinazioni con file mancanti -> [SKIP].
# =============================================================================
set -u

RESULTS=/data/datasets/ndepalma/patchcore/results
MANIFEST=/data/datasets/ActiveFire_baby/manifest.csv
DATASET_ROOT=/data/datasets/ActiveFire_baby
TPR_TARGETS="0.70 0.80 0.90 0.95"
BOOTSTRAP=1000
SEG=segmentazione
OUT_DIR=$SEG/Outputs
OUT_CSV=$OUT_DIR/pixel_metrics_activefire_baby.csv
COMBO_FILE=$SEG/combinazioni.txt   # se esiste, decide QUALI risultati leggere (vedi sotto)
QUAL_DIR=$OUT_DIR/analisi_qualitativa

# nome combinazione | prefisso cartella risultati (TEST = prefisso, VAL = prefisso_val)
BASES=(
  "hyperfree_frozen|activefire_baby_frozen_hyperfree"
  "hyperfree_finetuned|activefire_baby_finetuned_hyperfree"
  "copernicus_frozen|activefire_baby_frozen_copernicus"
  "copernicus_finetuned|activefire_baby_finetuned_copernicus"
  "universat_frozen|activefire_baby_frozen_universat"
  "universat_finetuned|activefire_baby_finetuned_universat"
)
VARIANTS="SW32 SW16"   # sliding window, se esiste

SET=${SET:-base}
# livello | normalizzazione | upsampling | gate immagine (vuoto = no) | extra (nodata = escludi zone senza dati)
if [[ "$SET" == "nuove" ]]; then
  FBETA_ARG="--fbeta 2"     # aggiunge il criterio argmax F2 (recall pesa il doppio)
  RUN_QUAL=${RUN_QUAL:-0}
  CONFIGS=(
    "patch|none|nearest||"                   # come prima + argmax F2 (sostituisce le stesse righe, valori identici)
    "pixel|none|patchcore||"                 # come prima + argmax F2
    "patch|image_max_ratio|nearest|0.90|"    # SOGLIA RELATIVA: gate immagine + alfa*massimo dell'immagine
    "pixel|image_max_ratio|patchcore|0.90|"
    "patch|none|nearest||nodata"             # ESCLUSIONE zone senza dati
    "pixel|none|patchcore||nodata"
    "patch|image_max_ratio|nearest|0.90|nodata"   # soglia relativa + esclusione zone senza dati
    "pixel|image_max_ratio|patchcore|0.90|nodata"
  )
else
  FBETA_ARG=""
  RUN_QUAL=${RUN_QUAL:-1}
  CONFIGS=(
    "patch|none|nearest||"              # risoluzione nativa del modello
    "pixel|none|nearest||"              # come prima (blocchi)
    "pixel|none|patchcore||"            # upsampling standard PatchCore (bilineare + gaussiano)
    "patch|image_median|nearest||"      # miglioramento: normalizzazione per immagine
    "pixel|image_median|patchcore||"
    "pixel|none|patchcore|0.90|"        # miglioramento: filtro a due stadi (immagine -> blocchi)
  )
fi
echo "[INFO] set di configurazioni: $SET (${#CONFIGS[@]} per combinazione)"

mkdir -p "$OUT_DIR"
python3 -c "import sklearn, scipy, matplotlib" 2>/dev/null || {
  echo "[ERRORE] in questo ambiente mancano scikit-learn/scipy/matplotlib: attiva l'ambiente giusto (es. conda activate hyperfree) o installali con pip."; exit 1; }
N_OK=0; N_FAIL=0
QUAL_ARGS=()

# COMBOS: nome | cartella risultati TEST | cartella risultati VAL (dentro $RESULTS)
COMBOS=()
if [[ -f "$COMBO_FILE" ]]; then
  # una riga per combinazione:  nome  cartella_test  cartella_val   (# = commento)
  echo "[INFO] Combinazioni lette da $COMBO_FILE"
  while read -r NAME TD VD _; do
    [[ -z "$NAME" || "$NAME" == \#* ]] && continue
    COMBOS+=("$NAME|$TD|$VD")
  done < <(sed 's/\r$//' "$COMBO_FILE")
else
  for b in "${BASES[@]}"; do
    IFS='|' read -r NAME PFX <<< "$b"
    COMBOS+=("$NAME|$PFX|${PFX}_val")
    for V in $VARIANTS; do COMBOS+=("${NAME}_${V}|${PFX}_${V}|${PFX}_${V}_val"); done
  done
fi

for c in "${COMBOS[@]}"; do
  IFS='|' read -r NAME TD VD <<< "$c"
  TEST=$RESULTS/$TD/random/0.1_patches.csv
  VAL=$RESULTS/$VD/random/0.1_patches.csv
  if [[ ! -f "$VAL" || ! -f "$TEST" ]]; then
    [[ "$NAME" == *_SW* ]] || \
      echo "[SKIP] $NAME: manca $( [[ -f "$VAL" ]] || echo "VAL=$VAL " )$( [[ -f "$TEST" ]] || echo "TEST=$TEST" )"
    continue
  fi
  QUAL_ARGS+=(--combo "$NAME" "$VAL" "$TEST")
  for cfg in "${CONFIGS[@]}"; do
    IFS='|' read -r LEVEL NORM UPS GATE EXTRA <<< "$cfg"
    GATE_ARG=""; [[ -n "$GATE" ]] && GATE_ARG="--image-gate-tpr $GATE"
    ND_ARG=""; [[ "${EXTRA:-}" == *nodata* ]] && ND_ARG="--exclude-nodata"
    echo "=================== $NAME  [$LEVEL | norm=$NORM | up=$UPS | gate=${GATE:-no} | nodata=${ND_ARG:+si}] ==================="
    if python3 $SEG/pixel_level_metrics.py \
        --val-patches-csv "$VAL" --test-patches-csv "$TEST" \
        --manifest-csv "$MANIFEST" --dataset-root "$DATASET_ROOT" \
        --backbone "$NAME" --level "$LEVEL" --score-norm "$NORM" --upsample "$UPS" $GATE_ARG $ND_ARG $FBETA_ARG \
        --tpr-targets $TPR_TARGETS --bootstrap $BOOTSTRAP --output-csv "$OUT_CSV"; then
      N_OK=$((N_OK + 1))
    else
      N_FAIL=$((N_FAIL + 1)); echo "[ERRORE] $NAME [$cfg] fallito."
    fi
  done
done

echo
if [[ $N_OK -gt 0 ]]; then
  echo "[OK] $N_OK run riusciti, $N_FAIL falliti. Riepilogo: $OUT_CSV"
else
  echo "[ERRORE] Nessun run riuscito ($N_FAIL falliti): il CSV non e' stato aggiornato."
fi

if [[ ${#QUAL_ARGS[@]} -gt 0 && "$RUN_QUAL" == "1" ]]; then
  echo "=================== ANALISI QUALITATIVA ==================="
  python3 $SEG/analisi_qualitativa_activefire_baby.py "${QUAL_ARGS[@]}" \
      --manifest-csv "$MANIFEST" --dataset-root "$DATASET_ROOT" --out-dir "$QUAL_DIR" \
    || echo "[ERRORE] analisi qualitativa fallita."
fi

# segmentazione/ — segmentazione PatchCore su ActiveFire_baby

Backbone: HyperFree, Copernicus, UniverSat (frozen + finetuned). Le soglie si scelgono sempre sul VAL (argmax F1 + TPR 70/80/90/95), le metriche si calcolano solo sul TEST. Tutti i comandi vanno lanciati dalla **cartella principale del repo**.

## Contenuto

| file | cosa fa |
|---|---|
| `pixel_level_metrics.py` | soglie dal VAL + tutte le metriche (pixel e patch, upsampling, oracolo, eventi, bootstrap) |
| `analisi_qualitativa_activefire_baby.py` | diagnostica (orientamento, AUROC immagine, oracolo), AUROC per dimensione del fuoco, distribuzioni degli score, galleria dei falsi positivi, descrittori spettrali, casi studio |
| `run_segmentazione_activefire_baby.sh` | lancia tutto per tutte le combinazioni presenti |
| `sliding_window/sliding_window_shift.py` | crea le immagini traslate (sliding window, passo 1) |
| `sliding_window/sliding_window_merge.py` | unisce le traslazioni in una griglia fine (passo 3) |
| `sliding_window/run_sliding_window_activefire_baby.sh` | estrazione + scoring: `base` (VAL mancanti, es. UniverSat) e `sw` (sliding window) |
| `Outputs/` | CSV delle metriche, log, `analisi_qualitativa/` |

Fuori da questa cartella, ma usati qui:

- `patchcore_localization_figures.py` (root), per le heatmap;
- `EmbeddingProjector/generate_activefire_baby_rgb.py`, per i PNG falso colore.

Entrambi importano `pixel_level_metrics.py` da qui. I `main.py` delle backbone non sono modificati: la sliding window li usa così come sono.

## Novità di `pixel_level_metrics.py`

- `--upsample nearest | bilinear | patchcore`. `patchcore` è bilineare più gaussiano con σ = 4, l'upsampling standard del paper PatchCore.
- `--score-norm none | image_median | image_zscore`: normalizzazione degli score per immagine, contro i falsi allarmi "di scena".
- `--image-gate-tpr X`: filtro a due stadi, prima l'immagine (soglia calibrata sul VAL) poi i blocchi.
- Nuove metriche:
  - **macro** IoU/F1 per immagine;
  - **frazione di immagini senza fuoco con falsi allarmi**;
  - **detection per evento** (fuochi = componenti connesse): `event_recall` e regioni false per immagine;
  - **intervalli di confidenza bootstrap** al 95% (`--bootstrap 1000`).
- Il CSV di output è cumulativo, con una riga per backbone × livello × upsampling × normalizzazione × gate × esclusione zone senza dati × criterio.
- Opzioni aggiunte per rendere la soglia meno severa (nessuna nuova estrazione):
  - `--score-norm image_max_ratio` insieme a `--image-gate-tpr X`: **soglia relativa all'immagine**. Il gate decide se l'immagine ha un fuoco; dentro le immagini promosse si accendono le patch con score ≥ α × massimo dell'immagine, con α scelto sul VAL.
  - `--exclude-nodata` (`--nodata-max-frac F`, default 0): esclude da tutto le patch con pixel senza dati (tutte le bande ≤ 0: il bordo nero della strisciata).
  - `--fbeta 2`: criterio in più, `argmax_f2` (soglia che massimizza l'F2 sul VAL; il recall pesa il doppio).
  - Per lanciare solo queste: `SET=nuove bash segmentazione/run_segmentazione_activefire_baby.sh` (8 configurazioni per combinazione, senza analisi qualitativa; le righe vengono aggiunte allo stesso CSV).

## 1. Metriche + analisi qualitativa (nessuna nuova estrazione)

```bash
cd /data/datasets/ndepalma
sed -i 's/\r$//' segmentazione/*.sh segmentazione/sliding_window/*.sh
bash segmentazione/run_segmentazione_activefire_baby.sh 2>&1 | tee segmentazione/Outputs/log_v3.txt
```

Output:

- `segmentazione/Outputs/pixel_metrics_activefire_baby.csv`
- `segmentazione/Outputs/analisi_qualitativa/<backbone>/`, con:
  - AUROC per dimensione del fuoco;
  - distribuzioni degli score;
  - galleria dei falsi positivi (+ CSV con colonna `categoria` da compilare a mano);
  - descrittori spettrali;
  - `pointing_game.csv`: metriche **senza soglia**, una riga per immagine con fuoco (rank della prima patch con fuoco, hit@1, hit@3, valori attesi a caso, AUROC intra-immagine, se è rilevata alla soglia);
  - `casi_studio/`: heatmap con **scala di colore globale** per backbone e linea della soglia sulla colorbar, in 5 categorie (A buona segmentazione, B fuoco al 1° posto ma sotto soglia, C fuoco grande non localizzato, D fuoco piccolo mancato, E immagine senza fuoco con falsi allarmi; `--n-casi` per categoria), più `mosaico_casi_studio.png`;
- `analisi_qualitativa/confronto_auroc_per_dimensione.png`
- `analisi_qualitativa/confronto_pointing_game.csv / .png`: hit@1, hit@3 (con il valore a caso) e immagini rilevate alla soglia, per tutte le backbone
- `analisi_qualitativa/riepilogo_diagnostica.csv`, con anche le colonne del pointing game

UniverSat entra da solo quando esistono i suoi `_val` e test: `activefire_baby_{frozen,finetuned}_universat[_val]/random/0.1_patches.csv`. Se mancano, li crea il modo `base` di `segmentazione/sliding_window/run_sliding_window_activefire_baby.sh` (vedi sotto).

## 2. Estrazioni nuove sul server: `run_sliding_window_activefire_baby.sh`

Lo script ha due modi:

- **base**: estrazione standard (griglia di default) di TEST e VAL. Serve alle combinazioni che non hanno ancora i `_patches.csv` di VAL, ad esempio UniverSat.
  - Con `EXISTING_BANK=<nome del bank>` fa **solo il VAL**, scorato con il memory bank già usato per il TEST. Il TEST non viene toccato: è il modo consigliato.
  - Senza `EXISTING_BANK` rifà TEST e VAL con un bank nuovo condiviso. Se i risultati esistono già si ferma, a meno di `FORCE=1`.
- **sw** (sliding window): immagini traslate di `stride` px, una estrazione e uno scoring per traslazione, poi merge in una griglia più fine.
  - 4×4 (patch da 64 px) con stride 32: 3 traslazioni nuove → 8×8.
  - UniverSat 8×8 con stride 16: 3 traslazioni nuove → 16×16.
  - La traslazione (0,0) è il run originale: il modello e la griglia non cambiano, e l'**AUROC per immagine già calcolato resta valido**. La sliding window raffina solo la mappa di localizzazione.

Prima compila la sezione CONFIGURAZIONE dello script: `BANKDIR`, i checkpoint finetuned e l'ambiente conda di UniverSat. Usa gli **stessi** checkpoint con cui hai estratto le feature attuali. Poi:

```bash
cd /data/datasets/ndepalma
EXISTING_BANK=activefire_baby_frozen_universat_random_0.1.pt \
  bash segmentazione/sliding_window/run_sliding_window_activefire_baby.sh universat_frozen base   # VAL di UniverSat
DRY_RUN=1 bash segmentazione/sliding_window/run_sliding_window_activefire_baby.sh hyperfree_finetuned sw   # controlla i comandi
bash segmentazione/sliding_window/run_sliding_window_activefire_baby.sh hyperfree_finetuned sw
```

I nuovi `_patches.csv` finiscono in `results/<prefisso>_SW32[_val]` (o `_SW16` per UniverSat). Rilanciando il passo 1, `run_segmentazione_activefire_baby.sh` li aggiunge da solo come combinazioni in più, ad esempio `hyperfree_finetuned_SW32`. Con la griglia più fine cambiano anche il tetto dell'oracolo e la prevalenza per patch, e lo script li ricalcola.

Note:

- `sw` richiede che esistano già i `_patches.csv` standard di TEST e VAL (traslazione 0,0): per UniverSat lancia prima `base`.
- La sliding window trasla anche le `_pre`, perché il memory bank si costruisce da loro. Ogni traslazione ha il suo bank, costruito sul TEST e ricaricato per il VAL.

## 3. Capitolo 3 (livello immagine) per FLOGA e ActiveFire

`report_immagine_floga_activefire.py` rifà il capitolo 3 del report di ActiveFire_baby (falsi negativi, falsi positivi, confronto tra backbone) su FLOGA e ActiveFire. Legge solo i risultati PatchCore del TEST già esistenti (`random/0.1.csv` e `random/0.1_patches.csv`, percorsi in `combinazioni_capitolo3_floga.txt` / `_activefire.txt`), le immagini PRE/POST e le maschere: niente estrazioni, niente metriche di segmentazione.

- Soglia immagine = argmax F1 sul TEST, identica a `patchcore/image_level_metrics.py` (cioè i numeri a livello immagine già in tesi). Il VAL già scorato di FLOGA/ActiveFire contiene solo POST con fuoco, quindi non si può calibrare lì. Con `--soglie-csv` (colonne `backbone,soglia`) si impone una soglia fissa.
- Per ogni FN e FP: coppia PRE | POST in falso colore (stessa scala), patch sopra soglia, dNBR, rapporto blu/NIR POST/PRE, pixel senza dati, e un motivo / categoria **suggeriti** con regole euristiche (soglie in testa allo script). La colonna `categoria` resta da compilare a mano.
- Confronto tra backbone: anomale mancate da (quasi) tutti, normali classificate anomale da (quasi) tutti (`immagini_anomale.csv`, `immagini_normali_falsi_allarmi.csv`).
- Bozza del capitolo già compilata: `Outputs/capitolo3_<dataset>/capitolo3_<dataset>.md` (+ `.docx` se c'è pandoc).

```bash
cd /data/datasets/ndepalma
sed -i 's/\r$//' segmentazione/*.sh segmentazione/combinazioni_capitolo3_*.txt
conda activate hyperfree            # serve torch per i .pt di FLOGA
bash segmentazione/run_capitolo3_floga_activefire.sh 2>&1 | tee segmentazione/Outputs/log_capitolo3.txt
# solo uno:  DATASETS=activefire bash segmentazione/run_capitolo3_floga_activefire.sh
```

Opzioni utili: `--workers 16` (lettura immagini in parallelo), `--max-descrittori N` (quante FN/FP per backbone leggere da disco, default 1500), `--n-mosaico N` (casi peggiori visualizzati, default 12), `--n-tabella N` (righe massime per tabella nel capitolo, default 30; la lista completa e' sempre nei CSV), `--dettaglio tutti` (tabelle di tutti i backbone nel capitolo; default i 2 con AUROC più alta), `--post-dir/--pre-dir/--mask-root/--af-mask-dirs` se i dati non sono nei percorsi di default.

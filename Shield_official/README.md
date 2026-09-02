# Shield ufficiale su FLOGA + Active Fire

Obiettivo: far girare il **codice ufficiale** di Shield (https://github.com/tangkai-RS/Shield)
— senza modifiche al metodo — sui tuoi due dataset. Un adattatore converte ogni tuo
tile nel formato che il loro `main.py` legge; il resto (AE, K-means, Gaussiana,
Mahalanobis, ICN, CRF, scala pixel) è tutto loro.

Questa cartella contiene:
- `configs/floga.yaml`, `configs/activefire.yaml` — config con 9/8 bande e gli iperparametri del repo
- `prepare_tiles.py` — scrive `dataset/<name>/{im1.tif, im2.tif, im1.png, GT.png}` per un tile

## STADIO 1 — un solo tile, per confermare che tutto funziona

### 1. Clona il repo ufficiale
```bash
cd /home/ndepalma
git clone https://github.com/tangkai-RS/Shield.git Shield_repo
```

### 2. Crea un env con le dipendenze (gdal e pydensecrf sono i punti delicati)
```bash
conda create -n shield python=3.10 -y
conda activate shield
conda install -c conda-forge gdal pydensecrf -y      # i due difficili
pip install torch numpy scikit-learn scipy pyyaml loguru einops joblib \
            matplotlib seaborn Pillow tifffile
```

### 3. Copia config e adattatore nel repo
```bash
cp /percorso/Shield_official/configs/floga.yaml       /home/ndepalma/Shield_repo/configs/
cp /percorso/Shield_official/configs/activefire.yaml  /home/ndepalma/Shield_repo/configs/
cp /percorso/Shield_official/prepare_tiles.py         /home/ndepalma/Shield_repo/
```

### 4. Prepara UN tile (primo con incendio) e lancia il loro codice
FLOGA:
```bash
cd /home/ndepalma/Shield_repo
python prepare_tiles.py --dataset floga --repo . --only-change
python main.py configs/floga.yaml
```
Active Fire:
```bash
python prepare_tiles.py --dataset activefire --repo . --only-change
python main.py configs/activefire.yaml
```

### 5. Dove esce il risultato
Il loro codice salva in
`experiments/experiments_<name>_p8_c4/visual/` le mappe: la heatmap di anomalia
(`norm_anomaly_map_epoch_*.tif`) e le mappe binarie di cambiamento
(`*_binary_map_norm_std_pixel_scale.png`), oltre alla mappa delle categorie.

## Cosa verifichiamo allo Stadio 1
- che gdal/pydensecrf siano installati e il loro `main.py` giri end-to-end;
- che i file `im1.tif/im2.tif/im1.png/GT.png` siano letti correttamente (bande giuste);
- che escano le mappe di anomalia/cambiamento.

Se un tile gira liscio, allo **Stadio 2** aggiungiamo un driver che ripete
prepare+run su un campione di tile e raccoglie AUROC / F1 su entrambi i dataset.

## Note
- `patch_size: 8` e `n_clusters: 4` nei config sono modificabili (loro usano patch_size 3
  sulle scene grandi; sui tuoi tile 256x256, 8 dà 32x32 patch — buon compromesso).
- Se `main.py` si lamenta di un RGB mancante per il CRF, è `im1.png`: l'adattatore lo scrive già.
- La GT usata per Active Fire è la maschera `intersection` (coerente con le tue etichette);
  cambiala con `--gt-method voting` se preferite.

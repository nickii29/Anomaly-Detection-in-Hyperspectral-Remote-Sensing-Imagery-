# Rassegna paper (giugno 2026 – settembre 2026)
### Anomaly Detection in Hyperspectral Remote Sensing Imagery — progetto di tesi

Ricerca sistematica dei paper usciti da giugno 2026 a oggi (1 settembre 2026) potenzialmente applicabili al progetto: foundation model per Earth Observation, anomaly detection (patch-based / subspace), disaster & change detection on-orbit, wildfire/hazard monitoring, benchmark di backbone. Per ciascun paper: data, uno-due frasi sul contenuto, perché potrebbe interessarti.

---

## 1. Metodi di anomaly detection (direttamente applicabili al tuo pipeline)

### ⭐ SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling
**arXiv 2602.23013** — v1: 26 feb 2026, v3 (attuale): 13 mag 2026
https://arxiv.org/abs/2602.23013

Stesso nome del tuo modulo `subspaceAD`. Estrae feature patch-level da un backbone **DINOv2 frozen**, poi modella con **PCA** il sottospazio delle variazioni "normali"; l'anomalia è lo score di ricostruzione residua rispetto a quel sottospazio. Nessun training, nessuna memory bank (a differenza di PatchCore). Risultati: AUROC immagine/pixel 97.1%/97.5% su MVTec-AD e 93.2%/98.2% su VisA in setting one-shot, superando metodi precedenti — inclusi quelli memory-bank based. Vale la pena controllare se è lo stesso metodo su cui hai basato il tuo `subspaceAD`, o se è una via alternativa/più recente da confrontare direttamente nella tua pipeline.

### Mahalanobis PatchCore: Covariance-Aware and Streaming-Compatible Industrial Anomaly Detection
**arXiv 2605.27748** — fine maggio 2026 (di poco fuori dalla finestra richiesta, ma troppo pertinente per non segnalarlo dato che tocchi PatchCore direttamente)
https://arxiv.org/abs/2605.27748

Estende PatchCore con retrieval "covariance-aware" (whitening delle embedding così la ricerca euclidea standard implementa di fatto una distanza di Mahalanobis) e una pipeline di training a memoria limitata (riduzione dimensionale incrementale, stima online della covarianza). Riduce l'uso di memoria della memory bank da 5.41GB a 2.78GB su MVTec mantenendo le performance, e migliora alcune metriche. Se il collo di bottiglia del tuo `patchcore` è la memory bank, questo è il paper da guardare.

---

## 2. Foundation model per Earth Observation (backbone/architetture)

### UniverSat: Resolution- and Modality-Agnostic Transformers for Earth Observation
**arXiv 2606.23503** — 22 giu 2026 (quello che mi hai già caricato)
https://arxiv.org/abs/2606.23503

Incluso per completezza: è nella finestra richiesta ed è il tuo punto di partenza.

### Emerging Flexible Designs for Geospatial Multimodal Foundation Models
**arXiv 2606.12595** — giugno 2026, Oak Ridge National Laboratory
https://arxiv.org/abs/2606.12595

Confronto controllato (stesso pretraining, stessi dataset) tra diverse architetture "flessibili" per FM geospaziali multimodali su GEOBench, con focus su configurazioni spettrali variabili. Metodologicamente è il paper più vicino a UniverSat che ho trovato — utile sia come backbone alternativo sia come modello di confronto per la tua metodologia di benchmark.

### Scalable and Trustworthy Earth Observation Foundation Models
**arXiv 2607.07758** — 8 lug 2026
https://arxiv.org/abs/2607.07758

Non un nuovo modello ma una sintesi critica: "nessun foundation model geospaziale è universalmente il migliore" e le valutazioni tra paper spesso non sono comparabili. Due case study (rilevamento fioriture algali, ottimizzazione stazioni di monitoraggio). Utile per la sezione di discussione/motivazione della tesi.

### From Spectral Indices to Foundation Models: A Review of The AI Revolution in Satellite-based Environmental Hazard Monitoring
**Earth Systems and Environment (Springer)** — 30 lug 2026
https://link.springer.com/article/10.1007/s41748-026-01328-8

Review ampia (200+ studi) sull'evoluzione dei metodi AI per il monitoraggio di rischi ambientali via satellite — incendi, alluvioni, siccità, land cover change — dagli indici spettrali ai foundation model geospaziali. Identifica limiti fisici (dinamiche caotiche degli incendi, saturazione spettrale in vegetazione densa) che nessun modello, per quanto sofisticato, può superare da solo. Ottima come inquadramento generale/stato dell'arte per l'introduzione della tesi.

---

## 3. Disaster detection / change detection + anomaly detection, on-orbit

### UDFPN — On-board Remote-Sensing Foundation Models for Unsupervised Change Detection of Disaster Events
**arXiv 2606.27018** — 25 giu 2026, Thales Alenia Space Spain
https://arxiv.org/abs/2606.27018

Il paper più vicino a Shield trovato finora: combina un backbone ResNet self-supervised con una FPN non addestrata, rileva disastri come "spostamenti semantici" nello spazio latente tra passaggi orbitali successivi, a livello di immagine intera (non patch) per essere leggero on-board. Si confronta esplicitamente con PANN e Ravæn (altri due metodi on-board da recuperare come baseline).

### Clay-CNN Hybrids: Leveraging Geospatial Foundation Models as Auxiliary Context for Landslide Detection
**arXiv 2606.14081** — giugno 2026
https://arxiv.org/html/2606.14081

Confronta tre architetture per segmentazione di frane su Landslide4Sense: Clay (FM geospaziale) come encoder primario, un U-Net con Clay come contesto ausiliario al bottleneck, e un U-Net baseline. Risultato chiave: **Clay da solo (55.2% F1) va peggio del semplice U-Net (59.9%)**, ma U-Net + Clay come contesto ausiliario con LoRA arriva al 64.5%. Il messaggio — un FM aiuta come contesto supplementare ma non sostituisce un'architettura ben progettata per la localizzazione fine — è direttamente rilevante se stai confrontando backbone "puri" contro architetture ibride.

---

## 4. Benchmark / metodologia di confronto (rilevante per come strutturare la tesi)

### A comprehensive and trustworthy benchmark of AI methods for change detection in Earth observation
**arXiv 2608.28247** — 28 ago 2026
https://arxiv.org/html/2608.28247

Benchmark standardizzato e open-source (10 architetture da CNN a ViT, 10 dataset, split/checkpoint/log pubblici, principi FAIR). Risultato scomodo ma utile: **architetture classiche ben ottimizzate (Siamese U-Net) spesso battono modelli molto più complessi e recenti** in rapporto performance/efficienza, mentre il pre-training aiuta sempre senza costare in deployment. Ti dà una baseline "semplice ma forte", pronta all'uso, da includere nel tuo confronto tra backbone.

---

## 5. Venue da monitorare (non singoli paper, ma dove escono i prossimi)

- **ADFM 2026 — Anomaly Detection with Foundation Models** (workshop CVPR 2026): https://adfmw.github.io/cvpr26/ — incrocio esatto dei tuoi due argomenti. Tra i lavori già in programma, *SAM-OOD: Foundation-Model-Guided Unknown Mining for Object-Level Anomaly Detection* usa un FM (SAM) per guidare il mining di anomalie invece di usarlo come semplice estrattore di feature — un'idea alternativa a PatchCore/subspaceAD potenzialmente interessante.
- **ISPRS 2026 (Toronto)** — sessioni tematiche su AI/foundation model per EO: https://www.isprs2026toronto.com/thematic-sessions

---

## Nota metodologica

Questa lista copre ciò che è emerso da ricerche mirate per tema (foundation model EO, anomaly detection patch/subspace, disaster detection on-orbit, wildfire/hazard monitoring, benchmark). Non è garantito sia esaustiva al 100% — arXiv non è interrogabile in modo sistematico da qui (le pagine di ricerca/API sono bloccate per l'accesso automatico), quindi la copertura si basa su ricerche testuali successive. Per un monitoraggio continuo e più affidabile ti consiglio un alert su Google Scholar con query come `"foundation model" anomaly detection remote sensing` e `hyperspectral anomaly detection`.

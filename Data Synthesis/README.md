### Fase 1: La Preparazione dei "Pesi" (SRF)
Prima di toccare l'immagine, il codice deve preparare la "maschera" di sensibilità. Poiché i dati della SRF (dal CSV) e i dati dell'immagine (PRISMA/EnMAP) hanno griglie diverse, usiamo l'**interpolazione**.

**Cosa fa il codice:**
```python
def interpolate_srf_to_grid(lambda_srf, srf, lambda_grid):
    # Proietta la curva del sensore (srf) sulle lunghezze d'onda del satellite (lambda_grid)
    return np.interp(lambda_grid, lambda_srf, srf, left=0.0, right=0.0)
```
* **Teoria:** Stai allineando perfettamente la "sensibilità del filtro" di Sentinel-2 sopra le bande strette di PRISMA. Se PRISMA ha una banda a 660nm, il codice va a vedere quanta sensibilità ha Sentinel-2 esattamente a 660nm.


---

### Fase 2: Il Calcolo del Numeratore (Energia Pesata)
Ora il codice prende il cubo iperspettrale e applica i pesi. Non è una somma piatta, ma una **sommatoria pesata** per ogni singolo pixel dell'immagine.

**Cosa fa il codice:**
```python
# dl_grid è la larghezza di ogni banda (calcolata con np.gradient)
weights = srf_grid * dl_grid  

# Moltiplica ogni banda dell'immagine (img_chw) per il suo peso specifico
weighted_data = img_chw * weights[:, None, None]

# Somma tutte le bande pesate (Numeratore dell'integrale)
numerator = weighted_data.sum(axis=0)
```
* **Teoria:** Qui avviene la **convoluzione**. Ogni banda iperspettrale contribuisce al risultato finale solo in proporzione a quanto il filtro del satellite target (es. Sentinel) la lascia passare. Le bande fuori dal filtro vengono moltiplicate per zero e "spariscono".



---

### Fase 3: Normalizzazione (Il Denominatore)
Per far sì che il dato finale sia una riflettanza corretta (compresa tra 0 e 1) e non un numero enorme dovuto alla somma, dobbiamo dividere per l'area totale della curva di sensibilità.

**Cosa fa il codice:**
```python
# Somma totale di tutti i pesi usati (Denominatore)
denominator = np.sum(weights)

# Calcolo finale: Media pesata
result_band = numerator / denominator
```
* **Teoria:** Questo passaggio garantisce l'**invarianza radiometrica**. Professionalmente, questo assicura che se inquadri un oggetto con riflettanza 0.5, il valore rimanga 0.5 sia nel dato iperspettrale che in quello multispettrale sintetizzato.



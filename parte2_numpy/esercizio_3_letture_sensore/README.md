# Esercizio 3 — [Intermedio] Pulire le letture di un sensore

I dati reali sono sporchi: valori mancanti, errori del sensore, misure impossibili. Il **boolean masking** è lo strumento idiomatico per individuarli, contarli e correggerli — tutto senza cicli. È esattamente la logica che ritroverai, quasi identica, quando pulirai i DataFrame in Pandas (Parte 3).

> **OBIETTIVO E CONCETTI ALLENATI**  
> Costruire maschere booleane e combinarle con gli operatori &, |, ~ — sezione 2.2.5.  
> Contare quanti elementi soddisfano una condizione (maschera.sum()) e filtrare i validi.  
> Sostituire valori con np.where, gestire i np.nan con np.nanmean, limitare il range con np.clip — sezioni 2.2.6 e 2.3.

## Il problema

Un sensore registra la temperatura ogni ora. Quando si guasta scrive il valore convenzionale `-999`; inoltre alcune letture sono palesemente impossibili (oltre 50 °C). Dato l'array delle letture: 1) individua e **conta** le letture guaste; 2) calcola la temperatura **media dei soli dati validi**; 3) ottieni la stessa media con la tecnica dei `NaN`; 4) “taglia” le letture nel range plausibile `[0, 40]`; 5) conta quante letture cadono in zona comfort `[20, 25]`. Naturalmente, **senza cicli**.

## Sviluppo passo per passo

### Passo 1 — I dati

Partiamo da un piccolo array di letture, con dentro due guasti (`-999`) e un outlier impossibile (`60.5`). Usare dati costanti, anziché casuali, ci permette di seguire i numeri a occhio.

```python
import numpy as np

letture = np.array([21.5, 22.0, -999, 23.1, 60.5, 22.8, -999, 21.9, 24.0, 23.3])
print(letture)
```
*Output:*
```text
[  21.5   22.  -999.    23.1   60.5   22.8 -999.    21.9   24.    23.3]
```
> **NOTA**  
> Basta un solo valore decimale perché tutto l'array diventi float64: un array ha un unico dtype. Per questo -999 viene mostrato come -999. e 22 come 22..

### Passo 2 — La maschera dei guasti, e contarli

Una lettura è guasta se vale `-999` **oppure** se supera i 50 °C. Le due condizioni si uniscono con `|` (or), ciascuna tra parentesi. Il risultato è un array di `True`/`False`. Poiché `True` vale 1 e `False` vale 0, `sum()` conta direttamente quanti guasti ci sono.

```python
guasti = (letture == -999) | (letture > 50)
print(guasti)
print(guasti.sum())
```
*Output:*
```text
[False False  True False  True False  True False False False]
3
```

### Passo 3 — Le statistiche sui soli dati validi

L'operatore `~` (not) inverte la maschera: `~guasti` seleziona i dati **buoni**. Filtrando l'array con questa maschera otteniamo solo le letture valide, su cui calcolare la media è immediato.

```python
validi = letture[~guasti]
print(validi)
print(round(validi.mean(), 2))
```
*Output:*
```text
[21.5 22.  23.1 22.8 21.9 24.  23.3]
22.66
```

### Passo 4 — La via dei NaN

Un'alternativa molto usata: invece di *rimuovere* i guasti, li si segna come `np.nan` (“not a number”, il segnaposto per dato mancante) e si usano le aggregazioni che li **ignorano**, come `np.nanmean`. `np.where(condizione, A, B)` è l'`if/else` vettorizzato: dove la condizione è vera mette `A` (`np.nan`), altrove lascia il valore originale.

```python
ripulite = np.where(guasti, np.nan, letture)
print(ripulite)
print(round(np.nanmean(ripulite), 2))
```
*Output:*
```text
[21.5 22.   nan 23.1  nan 22.8  nan 21.9 24.  23.3]
22.66
```
La media coincide con quella del Passo 3 (`22.66`): i due approcci sono equivalenti. La differenza è che qui l'array mantiene la stessa lunghezza dell'originale, con i guasti marcati anziché eliminati — utile quando le posizioni contano (per esempio, un valore per ogni ora).

### Passo 5 — Tagliare con np.clip

`np.clip(array, minimo, massimo)` riporta forzatamente ogni valore dentro un intervallo: ciò che è sotto il minimo diventa il minimo, ciò che è sopra il massimo diventa il massimo. Utile per gli outlier, ma osserva l'effetto sul sensore guasto.

```python
print(np.clip(letture, 0, 40))
```
*Output:*
```text
[21.5 22.   0.  23.1 40.  22.8  0.  21.9 24.  23.3]
```
`60.5` è stato giustamente riportato a `40`. Ma `-999` è diventato `0`, un valore *plausibile e falso*: per gli errori sentinella il clipping non è la scelta giusta (meglio i `NaN` del Passo 4). Lo strumento va scelto in base alla natura del dato sbagliato.

### Passo 6 — Condizioni combinate

Per contare le letture in zona comfort servono **due** condizioni vere insieme (≥ 20 **e** ≤ 25): si combinano con `&` (and). Sull'array filtrato, `.size` conta gli elementi.

```python
comfort = letture[(letture >= 20) & (letture <= 25)]
print(comfort, comfort.size)
```
*Output:*
```text
[21.5 22.  23.1 22.8 21.9 24.  23.3] 7
```

## Soluzione completa

```python
import numpy as np

letture = np.array([21.5, 22.0, -999, 23.1, 60.5, 22.8, -999, 21.9, 24.0, 23.3])

guasti = (letture == -999) | (letture > 50)   # sentinella OPPURE outlier
n_guasti = int(guasti.sum())                  # 3

validi = letture[~guasti]                      # solo i dati buoni
media_valida = round(validi.mean(), 2)         # 22.66

ripulite = np.where(guasti, np.nan, letture)   # guasti -> NaN
media_nan = round(np.nanmean(ripulite), 2)     # 22.66 (identica)

tagliate = np.clip(letture, 0, 40)             # outlier nel range [0, 40]
comfort  = letture[(letture >= 20) & (letture <= 25)]   # zona comfort
```
> **ATTENZIONE — ERRORI COMUNI**  
> `and`/`or` al posto di `&`/`|`. Su array NumPy le parole chiave Python sollevano l'errore “The truth value of an array is ambiguous”. Usa gli operatori bit a bit &, |, ~.  
> Parentesi mancanti. letture >= 20 & letture <= 25 viene letto male perché & ha priorità più alta dei confronti. Scrivi sempre (letture >= 20) & (letture <= 25).  
> Confondere i tipi di errore. Outlier (valore reale ma estremo) e sentinella -999 (codice di errore) vanno trattati diversamente: clip va bene per i primi, i NaN per i secondi. Applicare clip al -999 crea uno zero finto.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Questa stessa logica, in Pandas, diventerà df[(df["temp"] >= 20) & (df["temp"] <= 25)] e df["temp"].fillna(...). Avere capito qui, a livello di NumPy, perché servono le parentesi e come si propagano le maschere, ti farà sembrare Pandas un déjà-vu.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

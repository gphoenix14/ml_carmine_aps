# Esercizio 1 — Regressione: prevedere il prezzo delle case

> SCHEDA ESERCIZIO  ·  livello BASE  
> Concetti Parte 5: 5.2 (flusso e split), 5.3 (generalizzazione), 5.4 (scaling), 5.5 (regressione e metriche)  
> Dataset: California Housing (incluso in scikit-learn): 20.640 distretti, 8 feature, prezzo mediano da prevedere  
> Cosa imparerai: addestrare una regressione lineare e leggere MAE, RMSE e R² senza farti ingannare  
> File soluzione: esercizi/esercizio_1_regressione.py
**Il problema.** Vogliamo prevedere il **prezzo mediano** delle case di un distretto californiano a partire da informazioni come il reddito medio della zona, l'età degli edifici, il numero medio di stanze, la posizione geografica. È un problema di **regressione**: il target è un numero continuo (un prezzo), non una categoria.

## Soluzione passo per passo

### Passo 0 — Gli import

Importiamo tutto ciò che serve. Nota come ogni strumento arrivi dal suo sotto-modulo: i dati da `datasets`, lo split da `model_selection`, lo scaler da `preprocessing`, i modelli da `linear_model`, le metriche da `metrics`.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

### Passo 1 — Caricare ed esplorare i dati

Carichiamo il dataset come DataFrame (`as_frame=True`) per avere nomi di colonna leggibili. `X` è la **matrice delle feature** (una riga per distretto, una colonna per caratteristica); `y` è il **target**, il prezzo in centinaia di migliaia di dollari.

```python
dati = fetch_california_housing(as_frame=True)
X = dati.data                     # 8 feature numeriche
y = dati.target                   # prezzo mediano in 100.000 $
print("Numero di righe e colonne di X:", X.shape)
print("Feature disponibili:", list(X.columns))
print("Target (prime 5):", y.head().round(2).tolist(), "  [in 100k $]")
print("Prezzo medio:", round(y.mean(), 3), " min:", round(y.min(), 3),
      " max:", round(y.max(), 3))
```
*Output reale*

*Output:*
```text
Numero di righe e colonne di X: (20640, 8)
Feature disponibili: ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
Target (prime 5): [4.53, 3.58, 3.52, 3.41, 3.42]   [in 100k $]
Prezzo medio: 2.069  min: 0.15  max: 5.0
```
Abbiamo **20.640 esempi** e **8 feature** tutte numeriche. Il prezzo medio è 2,07 (cioè ~207.000 $); il valore massimo è 5,0 perché il dataset è “tagliato” (capping) a quella soglia: un dettaglio del dato reale da tenere a mente.

### Passo 2 — Separare training e test

Dividiamo i dati: l'80% per **addestrare**, il 20% per **valutare** su esempi mai visti. Il parametro `random_state=42` fissa il caso, così la divisione (e quindi i risultati) è riproducibile da chiunque.

```python
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("Righe di training:", X_tr.shape[0], "| righe di test:", X_te.shape[0])
```
*Output reale*

*Output:*
```text
Righe di training: 16512 | righe di test: 4128
```
> **NOTA**  
> Perché proprio 42? È solo una convenzione (una citazione nerd): qualunque numero va bene. L'importante è fissarlo, per ottenere sempre la stessa partizione ed esperimenti confrontabili.

### Passo 3 — Scaling senza data leakage

La regressione lineare lavora meglio se le feature hanno **scale confrontabili**. Lo `StandardScaler` porta ogni colonna a media 0 e deviazione standard 1. Il punto cruciale: si chiama `fit_transform` **solo sul training** (lo scaler “impara” media e deviazione dai soli dati di addestramento) e poi `transform` sul test con gli **stessi** parametri.

```python
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)   # impara media/dev.std SOLO dal training
X_te_s = scaler.transform(X_te)       # applica gli stessi parametri al test
print("Media (train, ~0):", X_tr_s.mean(axis=0).round(2))
print("Dev.std (train, ~1):", X_tr_s.std(axis=0).round(2))
```
*Output reale*

*Output:*
```text
Media (train, ~0): [-0. -0. -0. -0. -0.  0.  0.  0.]
Dev.std (train, ~1): [1. 1. 1. 1. 1. 1. 1. 1.]
```
> **ATTENZIONE**  
> Se avessi scalato tutti i dati prima dello split, la media e la deviazione avrebbero “visto” anche il test: è data leakage. Qui l'errore sarebbe lieve, ma su altri preprocessing (imputazione, encoding) può falsare pesantemente la valutazione. La regola “fit solo sul training” è sacra.

### Passo 4 — Addestrare il modello

Un'unica riga: `fit` trova la combinazione di coefficienti che minimizza l'errore quadratico tra prezzo previsto e prezzo reale sul training.

```python
modello = LinearRegression()
modello.fit(X_tr_s, y_tr)
```

### Passo 5 — Prevedere sul test

Applichiamo il modello ai dati di test (già scalati) e confrontiamo le prime previsioni con i valori reali.

```python
y_pred = modello.predict(X_te_s)
confronto = pd.DataFrame({"reale": y_te.values[:5].round(2),
                          "previsto": y_pred[:5].round(2)})
print(confronto.to_string(index=False))
```
*Output reale*

*Output:*
```text
reale  previsto
 0.48      0.72
 0.46      1.76
 5.00      2.71
 2.19      2.84
 2.78      2.60
```
Alcune previsioni sono buone (2,78 → 2,60), altre molto sbagliate (5,00 → 2,71). Quel 5,00 è proprio una casa “tagliata” al massimo: il modello lineare fatica con i valori estremi. Per giudicare *nel complesso* servono le metriche.

### Passo 6 — Valutare: MAE, RMSE e R²

Tre metriche, tre domande diverse. **MAE** (errore medio assoluto): di quanto sbaglio in media, nelle unità del target? **RMSE**: come il MAE ma eleva al quadrato gli errori, quindi **punisce di più gli errori grossi**. **R²**: che frazione della variabilità dei prezzi riesco a spiegare (1 = perfetto, 0 = come predire sempre la media).

```python
mae = mean_absolute_error(y_te, y_pred)
rmse = np.sqrt(mean_squared_error(y_te, y_pred))
r2 = r2_score(y_te, y_pred)
print(f"MAE  = {mae:.3f}")
print(f"RMSE = {rmse:.3f}")
print(f"R2   = {r2:.3f}")
```
*Output reale*

*Output:*
```text
MAE  = 0.533  (errore medio assoluto, in 100k $ -> ~53,320 $)
RMSE = 0.746  (penalizza di piu' gli errori grandi)
R2   = 0.576  (quota di varianza spiegata, 0..1)
```
> Metrica
Il fatto che **RMSE > MAE** è di per sé un'informazione: segnala la presenza di alcuni errori molto grandi (gli outlier a 5,0). Un R² di 0,58 è un punto di partenza onesto per un modello lineare su dati reali: migliorabile, ma tutt'altro che inutile.

### Passo 7 — Interpretare i coefficienti

Poiché le feature sono standardizzate, i **coefficienti sono confrontabili**: quello più grande in valore assoluto è la feature più influente. Ordiniamoli.

```python
coef = pd.Series(modello.coef_, index=X.columns).sort_values(
    key=abs, ascending=False)
print(coef.round(3).to_string())
```
*Output reale*

*Output:*
```text
Latitude     -0.897
Longitude    -0.870
MedInc        0.854
AveBedrms     0.339
AveRooms     -0.294
HouseAge      0.123
AveOccup     -0.041
Population   -0.002
```
Lettura: la **posizione geografica** (latitudine e longitudine) e il **reddito mediano** (`MedInc`) dominano. Il segno conta: `MedInc` positivo (più reddito → prezzi più alti, intuitivo); latitudine negativa (salendo verso nord, in California, i prezzi calano). `Population` è quasi irrilevante. Questa è l'**interpretabilità** dei modelli lineari, un loro grande pregio.

### Passo 8 — Confronto con un baseline banale

Un modello va sempre confrontato con un riferimento stupido: il `DummyRegressor` che predice **sempre la media**. Se non lo battiamo, non abbiamo imparato nulla.

```python
dummy = DummyRegressor(strategy="mean").fit(X_tr_s, y_tr)
r2_dummy = r2_score(y_te, dummy.predict(X_te_s))
print(f"R2 del baseline = {r2_dummy:.3f}")
```
*Output reale*

*Output:*
```text
R2 del baseline = -0.000  (per costruzione ~0)
Il nostro modello spiega il 57.6% della varianza: meglio del baseline.
```
Il baseline ha R² ≈ 0 (è la definizione stessa di R²). Il nostro modello, con 0,576, lo batte nettamente: il segnale c'è ed è stato catturato.

### Passo 9 — Bonus: la regolarizzazione con Ridge

`Ridge` è una regressione lineare con una **penalità** che frena i coefficienti, riducendo il rischio di overfitting. Qui i dati sono semplici e il guadagno è nullo, ma è importante conoscere lo strumento.

```python
ridge = Ridge(alpha=1.0).fit(X_tr_s, y_tr)
print(f"R2 Ridge = {r2_score(y_te, ridge.predict(X_te_s)):.3f}")
```
*Output reale*

*Output:*
```text
R2 Ridge = 0.576  (qui simile: il modello non era in overfitting)
```
> **APPROFONDIMENTO**  
> Ridge (penalità L2) restringe i coefficienti; Lasso (penalità L1) può portarli esattamente a zero, facendo di fatto selezione delle feature. Diventano decisivi quando le feature sono molte e correlate. Il parametro alpha regola la forza della penalità: lo si sceglie in cross-validation (esercizio 4).
> **ERRORI COMUNI DA EVITARE**  
> Scalare prima dello split: introduce data leakage. Prima si separa, poi si fa fit dello scaler solo sul training.  
> Valutare sul training: un R² altissimo sul training non dice nulla sulla capacità di generalizzare. Si valuta sempre sul test.  
> Confondere RMSE e R²: il primo è nelle unità del target (dollari), il secondo è adimensionale (0–1). Servono a domande diverse.  
> Dimenticare il baseline: senza un riferimento, non sai se 0,58 è tanto o poco.

## Cosa hai imparato

- Il **flusso completo** di regressione: dati → split → scaling → fit → predict → metriche.
- A **leggere** MAE, RMSE e R² e a capire cosa ti dice la loro differenza.
- A **interpretare i coefficienti** di un modello lineare (su feature scalate) e a confrontarti con un **baseline**.
> **PROVA TU (ESTENSIONI)**  
> Sostituisci LinearRegression con RandomForestRegressor() (da sklearn.ensemble): cattura relazioni non lineari. R² migliora?  
> Prova diversi alpha per Ridge (es. 0.1, 1, 10, 100) e osserva come cambiano R² e i coefficienti.  
> Aggiungi un grafico “previsto vs reale” con Matplotlib (Parte 4): i punti dovrebbero allinearsi sulla diagonale.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

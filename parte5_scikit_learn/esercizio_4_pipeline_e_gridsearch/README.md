# Esercizio 4 — Pipeline, ColumnTransformer e GridSearchCV

> SCHEDA ESERCIZIO  ·  livello AVANZATO  
> Concetti Parte 5: 5.4 (encoding, ColumnTransformer), 5.8 (Pipeline, cross-validation, GridSearchCV)  
> Dataset: Richieste di prestito sintetiche: 1500 casi, variabili numeriche E categoriche, con valori mancanti  
> Cosa imparerai: costruire un flusso professionale a prova di leakage e ottimizzare gli iperparametri in CV  
> File soluzione: esercizi/esercizio_4_pipeline_gridsearch.py
**Il problema.** I dati reali sono **misti**: colonne numeriche (reddito, importo) e categoriche (istruzione, tipo di contratto), spesso con **valori mancanti**. Ogni tipo richiede un preprocessing diverso. Vogliamo prevedere se un prestito viene **approvato**, costruendo un unico oggetto che gestisca tutto in modo coerente in addestramento, validazione e produzione: la **Pipeline**.

## Soluzione passo per passo

### Passo 1 — Un dataset realistico con tipi misti e NaN

Generiamo dati con 4 colonne numeriche e 3 categoriche, una relazione “vera” sottostante e poi **inseriamo valori mancanti** (come capita sempre nella realtà) per dover gestire l'imputazione.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
# ... (generazione dati: vedi file completo) ...
print("Forma:", df.shape, "| approvati:", int(df.approvato.sum()))
print(df.isna().sum()[df.isna().sum() > 0].to_string())
```
*Output reale*

*Output:*
```text
Forma: (1500, 8) | approvati: 755 / 1500
reddito        75
istruzione    120
```
Dataset bilanciato (755 approvati su 1500). Ci sono **75 redditi mancanti** e **120 valori di istruzione mancanti**: la pipeline dovrà imputarli, e dovrà farlo **senza guardare il test**.

### Passo 2 — Distinguere colonne numeriche e categoriche

Il preprocessing dipende dal tipo: le numeriche si imputano con la mediana e si scalano; le categoriche si imputano con la moda e si codificano. Elenchiamo quindi le colonne per gruppo.

```python
X = df.drop(columns="approvato"); y = df["approvato"]
num_cols = ["eta", "reddito", "importo", "anni_impiego"]
cat_cols = ["istruzione", "contratto", "casa"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```

### Passo 3 — Il ColumnTransformer: una ricetta per tipo

Il `ColumnTransformer` applica trasformazioni **diverse a colonne diverse**, in parallelo. Per le numeriche: imputa la mediana, poi standardizza. Per le categoriche: imputa la moda, poi `OneHotEncoder` (una colonna binaria per categoria). `handle_unknown="ignore"` evita errori se nel test compare una categoria mai vista.

```python
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
```
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Il OneHotEncoder crea una colonna 0/1 per ogni categoria, evitando di introdurre un ordine fittizio (se codificassi diploma=1, laurea=2, master=3, il modello crederebbe che master “vale” il triplo di diploma). È il modo corretto di dare le categorie a un modello matematico.

### Passo 4 — La Pipeline completa

Incateniamo il preprocessing e il modello in **un solo oggetto**. Da qui in poi `pipe` si comporta come un qualsiasi modello: ha `fit` e `predict`, ma dietro le quinte applica sempre tutte le trasformazioni nell'ordine giusto.

```python
pipe = Pipeline([("pre", pre),
                 ("clf", RandomForestClassifier(random_state=42))])
```

### Passo 5 — Baseline in cross-validation

Prima di ottimizzare, misuriamo il modello “di serie” con la **cross-validation a 5 fold**: i dati di training vengono divisi in 5 parti, si addestra su 4 e si valuta sulla quinta, a rotazione. Otteniamo 5 stime, più stabili di un singolo split. Usiamo la **ROC AUC** come metrica.

```python
base_auc = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
print("AUC per fold:", base_auc.round(3))
print(f"AUC media = {base_auc.mean():.3f} (+/- {base_auc.std():.3f})")
```
*Output reale*

*Output:*
```text
AUC per fold: [0.87  0.879 0.858 0.882 0.888]
AUC media = 0.875 (+/- 0.010)
```
AUC media **0,875** con oscillazione minima (±0,010): il modello è già buono e **stabile** tra i fold. La piccola deviazione standard ci dice che non stiamo valutando “a caso”: la stima è affidabile.

### Passo 6 — GridSearchCV: ottimizzare gli iperparametri

Gli **iperparametri** (numero di alberi, profondità...) si fissano *prima* dell'addestramento. `GridSearchCV` prova **tutte le combinazioni** di una griglia, ognuna in cross-validation, e tiene la migliore. Nota la sintassi `clf__parametro`: il doppio underscore “entra” nel passo `clf` della pipeline.

```python
griglia = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 8, 16],
    "clf__min_samples_leaf": [1, 5],
}
ricerca = GridSearchCV(pipe, griglia, cv=5, scoring="roc_auc", n_jobs=-1)
ricerca.fit(X_tr, y_tr)
print("Migliori iperparametri:", ricerca.best_params_)
print(f"Miglior AUC in CV = {ricerca.best_score_:.3f}")
```
*Output reale*

*Output:*
```text
Combinazioni provate: 12 x 5 fold = 60 addestramenti
Migliori iperparametri: {'clf__max_depth': None, 'clf__min_samples_leaf': 5, 'clf__n_estimators': 100}
Miglior AUC in CV = 0.886
```
La ricerca ha addestrato **60 modelli** (12 combinazioni × 5 fold) e ha trovato che `min_samples_leaf=5` migliora un po' la generalizzazione: AUC da 0,875 a **0,886**. `n_jobs=-1` usa tutti i core del processore per andare più veloce.

> **NOTA**  
> Quando usi n_jobs=-1, su Linux/macOS al termine dello script può comparire un messaggio del tipo “Exception ignored in: ResourceTracker... No child processes”. È un artefatto innocuo della chiusura dei processi worker di joblib: i risultati sono già stati calcolati correttamente e non ne sono influenzati. Su Windows non appare. Lo si può ignorare (oppure evitare del tutto usando n_jobs=1, più lento).

### Passo 7 — Valutazione finale sul test

Solo **adesso**, scelti gli iperparametri, tiriamo fuori il test mai visto e misuriamo le prestazioni reali. `best_estimator_` è la pipeline già riaddestrata su tutto il training con i parametri migliori.

```python
best = ricerca.best_estimator_
y_pred = best.predict(X_te)
y_proba = best.predict_proba(X_te)[:, 1]
print(f"ROC AUC sul test = {roc_auc_score(y_te, y_proba):.3f}")
print(classification_report(y_te, y_pred, target_names=["respinto","approvato"]))
```
*Output reale*

*Output:*
```text
ROC AUC sul test = 0.884
              precision    recall  f1-score   support
    respinto       0.77      0.81      0.79       149
   approvato       0.80      0.77      0.78       151
    accuracy                           0.79       300
   macro avg       0.79      0.79      0.79       300
weighted avg       0.79      0.79      0.79       300
```
AUC sul test **0,884**, in linea con la stima in CV (0,886): nessuna brutta sorpresa, segno che **non abbiamo overfittato** la procedura di selezione. La pipeline ha applicato imputazione, scaling e encoding in modo **identico** in CV, nel tuning e sul test: nessuna informazione del test è mai entrata nel preprocessing.

> **APPROFONDIMENTO**  
> Il vero valore della Pipeline non è l'eleganza, ma la correttezza: in ogni fold della cross-validation lo scaler e l'imputatore vengono rifittati solo sulla parte di addestramento di quel fold. Farlo a mano, fuori dalla pipeline, è la causa più comune e subdola di data leakage e di risultati “troppo belli per essere veri”.
> **ERRORI COMUNI DA EVITARE**  
> Imputare o scalare prima dello split / fuori dalla pipeline: leakage garantito. Metti tutto dentro la Pipeline.  
> Dimenticare `handle_unknown="ignore"`: una categoria nuova nel test farebbe crashare il OneHotEncoder.  
> Sbagliare la sintassi della griglia: è clf__n_estimators, con doppio underscore e il nome del passo.  
> Ottimizzare guardando il test: il test si tocca una volta sola, alla fine. Il tuning va fatto in cross-validation sul training.

## Cosa hai imparato

- A gestire **dati misti con valori mancanti** tramite `ColumnTransformer` e `SimpleImputer`.
- A racchiudere tutto in una **Pipeline** che elimina il data leakage per costruzione.
- A valutare in **cross-validation** e a ottimizzare gli iperparametri con **GridSearchCV**.
> **PROVA TU (ESTENSIONI)**  
> Aggiungi clf__max_features alla griglia: la ricerca migliora? Quanto cresce il numero di addestramenti?  
> Sostituisci GridSearchCV con RandomizedSearchCV (più combinazioni, campionate a caso): a parità di tempo trovi parametri migliori?  
> Cambia il modello finale in HistGradientBoostingClassifier lasciando lo stesso preprocessing: l'AUC migliora?

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

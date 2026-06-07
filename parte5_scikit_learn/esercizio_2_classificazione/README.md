# Esercizio 2 — Classificazione binaria con matrice di confusione

> SCHEDA ESERCIZIO  ·  livello INTERMEDIO  
> Concetti Parte 5: 5.6 (classificazione, regressione logistica, precision/recall/F1, matrice di confusione, soglia)  
> Dataset: Breast Cancer Wisconsin (incluso): 569 casi, 30 feature, tumore maligno o benigno  
> Cosa imparerai: perché l'accuratezza inganna e come scegliere la metrica in base al costo degli errori  
> File soluzione: esercizi/esercizio_2_classificazione.py
**Il problema.** Da 30 misure di un nucleo cellulare vogliamo prevedere se un tumore è **maligno** o **benigno**. È una **classificazione binaria**. L'errore più grave non è uno qualsiasi: dichiarare “benigno” un tumore in realtà maligno (un **falso negativo**) può costare la vita. Questo orienterà la scelta della metrica.

## Soluzione passo per passo

### Passo 1 — I dati e la convenzione delle etichette

Attenzione a una trappola: in questo dataset `0 = maligno` e `1 = benigno`. Ma a noi interessa **individuare i maligni**, quindi è più chiaro definire la classe **positiva = maligno**. Creiamo perciò un target `y_maligno` dove `1 = maligno` (il caso da non perdere).

```python
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

dati = load_breast_cancer(as_frame=True)
X, y = dati.data, dati.target
y_maligno = (y == 0).astype(int)   # 1 = maligno (la classe che ci interessa)
print("Righe x feature:", X.shape)
print("Maligni:", int(y_maligno.sum()), "/", len(y_maligno),
      f"({y_maligno.mean()*100:.1f}%)")
```
*Output reale*

*Output:*
```text
Righe x feature: (569, 30)
Maligni: 212 / 569 (37.3%)
```

### Passo 2 — Split stratificato

Con classi non bilanciate (37% di maligni) usiamo `stratify=y_maligno`: garantisce che train e test mantengano la **stessa proporzione** di maligni. Senza, un test sbilanciato per caso falserebbe la valutazione.

```python
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y_maligno, test_size=0.25, random_state=42, stratify=y_maligno)
print("Maligni nel train:", int(y_tr.sum()), "/", len(y_tr),
      "| nel test:", int(y_te.sum()), "/", len(y_te))
```
*Output reale*

*Output:*
```text
Maligni nel train: 159 / 426 | nel test: 53 / 143
```

### Passo 3 — Il modello in una Pipeline

Incapsuliamo scaling e modello in una `make_pipeline`: così lo `StandardScaler` viene rifittato correttamente a ogni uso e non rischiamo leakage. La **regressione logistica** stima la *probabilità* che un caso sia maligno.

```python
clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=5000, random_state=42))
clf.fit(X_tr, y_tr)
```

### Passo 4 — L'accuratezza (e perché inganna)

Calcoliamo l'accuratezza del modello e confrontiamola con un baseline che dice **sempre “benigno”** (la classe maggioritaria).

```python
y_pred = clf.predict(X_te)
acc = accuracy_score(y_te, y_pred)
acc_baseline = max(y_te.mean(), 1 - y_te.mean())
print(f"Accuratezza modello   = {acc:.3f}")
print(f"Accuratezza baseline  = {acc_baseline:.3f}  (dico sempre 'benigno')")
```
*Output reale*

*Output:*
```text
Accuratezza modello   = 0.965
Accuratezza baseline  = 0.629  (dico sempre 'benigno')
```
Il modello è accurato al 96,5%. Ma attenzione: un modello **stupido** che dice sempre “benigno” è già accurato al 62,9%. Su dati molto più sbilanciati (es. 1% di positivi) l'accuratezza del baseline sarebbe 99%: ecco perché **da sola non basta**.

### Passo 5 — La matrice di confusione

La matrice di confusione mostra i **tipi di errore**, non solo quanti. Le quattro caselle: veri negativi, falsi positivi, falsi negativi, veri positivi.

```python
cm = confusion_matrix(y_te, y_pred)
tn, fp, fn, tp = cm.ravel()
print("                 Pred: benigno  Pred: maligno")
print(f"Reale benigno         {tn:5d}          {fp:5d}")
print(f"Reale maligno         {fn:5d}          {tp:5d}")
print(f"Falsi negativi (maligni mancati!) = {fn}")
print(f"Falsi positivi (falsi allarmi)    = {fp}")
```
*Output reale*

*Output:*
```text
                 Pred: benigno  Pred: maligno
Reale benigno            89              1
Reale maligno             4             49
Falsi negativi (maligni mancati!) = 4
Falsi positivi (falsi allarmi)    = 1
```
Su 53 maligni reali ne abbiamo riconosciuti 49 e **mancati 4** (falsi negativi): l'errore clinicamente più pericoloso. I falsi allarmi (1) sono molti meno. Questi 4 falsi negativi sono il vero metro di giudizio del modello, e l'accuratezza globale li nascondeva.

### Passo 6 — Precision, recall, F1

Tre numeri che descrivono il modello *sulla classe positiva* (maligno). **Precision**: dei casi che dico maligni, quanti lo sono davvero. **Recall**: dei maligni reali, quanti ne trovo. **F1**: la media armonica delle due, un riassunto unico.

```python
print(f"Precision = {precision_score(y_te, y_pred):.3f}")
print(f"Recall    = {recall_score(y_te, y_pred):.3f}")
print(f"F1        = {f1_score(y_te, y_pred):.3f}")
print(classification_report(y_te, y_pred, target_names=["benigno","maligno"]))
```
*Output reale*

*Output:*
```text
Precision = 0.980  (dei predetti maligni, quanti lo sono)
Recall    = 0.925  (dei maligni veri, quanti ne troviamo)
F1        = 0.951  (media armonica di precision e recall)

              precision    recall  f1-score   support
     benigno       0.96      0.99      0.97        90
     maligno       0.98      0.92      0.95        53
    accuracy                           0.97       143
   macro avg       0.97      0.96      0.96       143
weighted avg       0.97      0.97      0.96       143
```
La **recall sui maligni è 0,925**: troviamo il 92,5% dei tumori maligni. In un contesto diagnostico vorremmo alzarla ancora, anche a costo di qualche falso allarme in più. È esattamente ciò che faremo al passo 7.

### Passo 7 — La soglia di decisione e la ROC AUC

Di default un caso è “maligno” se la probabilità stimata supera 0,5. Ma la soglia è una **leva**: abbassandola a 0,30 dichiariamo maligni più casi, aumentando la recall (meno maligni persi) al prezzo di possibili falsi allarmi. La **ROC AUC** misura la qualità del modello *indipendentemente* dalla soglia.

```python
proba = clf.predict_proba(X_te)[:, 1]   # probabilita' di "maligno"
print(f"ROC AUC = {roc_auc_score(y_te, proba):.3f}")

y_pred_03 = (proba >= 0.30).astype(int)
print(f"Recall    {recall_score(y_te, y_pred):.3f} -> {recall_score(y_te, y_pred_03):.3f}")
print(f"Precision {precision_score(y_te, y_pred):.3f} -> {precision_score(y_te, y_pred_03):.3f}")
```
*Output reale*

*Output:*
```text
ROC AUC = 0.996  (1.0 = perfetto, 0.5 = caso)

Spostando la soglia a 0.30 (priorita' alla recall):
Recall    0.925 -> 0.962
Precision 0.980 -> 0.981
```
Un'AUC di **0,996** è eccellente: il modello separa quasi perfettamente le due classi. Abbassando la soglia la recall sale a 0,962 (perdiamo meno maligni) senza intaccare la precision. **La metrica giusta dipende dal costo degli errori**: in diagnosi medica un falso negativo pesa più di un falso allarme, quindi privilegiamo la recall.

> **COLLEGAMENTO COL RESTO DEL CORSO**  
> La scelta della soglia è una decisione di dominio, non solo tecnica: la stessa logica vale per il rilevamento di frodi o di intrusioni in cybersecurity, dove “mancare” un attacco (falso negativo) costa molto più di un allarme in più da verificare.
> **ERRORI COMUNI DA EVITARE**  
> Fermarsi all'accuratezza: su classi sbilanciate è fuorviante. Guarda sempre matrice di confusione, precision e recall.  
> Ignorare quale classe è “positiva”: precision e recall si riferiscono a una classe precisa. Definiscila in modo consapevole.  
> Split non stratificato su dati sbilanciati: può produrre un test con proporzioni diverse e metriche instabili.  
> Scegliere la metrica a caso: parti dal costo degli errori del tuo problema, poi scegli (recall, precision, F1, AUC...).

## Cosa hai imparato

- Perché l'**accuratezza inganna** e come la **matrice di confusione** rivela i tipi di errore.
- Il significato operativo di **precision**, **recall** e **F1**, e come leggerli nel `classification_report`.
- Come la **soglia** e la **ROC AUC** ti permettono di adattare il modello al **costo reale** degli errori.
> **PROVA TU (ESTENSIONI)**  
> Sostituisci la regressione logistica con RandomForestClassifier: cambia l'AUC? E la recall?  
> Traccia la curva precision-recall al variare della soglia (con precision_recall_curve).  
> Calcola quante soglie servono per arrivare a recall = 1.0 (nessun maligno perso) e quanti falsi allarmi comporta.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

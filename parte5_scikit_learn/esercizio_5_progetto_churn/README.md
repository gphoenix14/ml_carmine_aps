# Esercizio 5 — Progetto: churn dei clienti end-to-end

> SCHEDA ESERCIZIO  ·  livello PROGETTO  
> Concetti Parte 5: tutto il modulo: 5.1–5.8 (flusso, preprocessing, confronto modelli, metriche, CV, tuning)  
> Dataset: Abbonati a un servizio: 3000 clienti, variabili miste, target = ha abbandonato (churn)  
> Cosa imparerai: condurre un progetto dal dato grezzo al modello validato, con scelte motivate e analisi degli errori  
> File soluzione: esercizi/esercizio_5_progetto_churn.py
**Il problema.** Il *churn* è l'abbandono dei clienti. Trattenere un cliente costa meno che acquisirne uno nuovo, quindi prevedere **chi sta per andarsene** ha enorme valore di business. Questo è il **progetto di fine modulo**: integra tutto ciò che hai visto e ti chiede di **decidere** (quale metrica? quale modello? quale soglia?), non solo di eseguire.

## Soluzione passo per passo

### Passo 1 — Esplorazione dei dati (EDA)

Generiamo un dataset realistico in cui il churn dipende da fattori plausibili (contratto mensile, reclami, poca anzianità) con **interazioni e non-linearità**, più qualche valore mancante. Poi esploriamo: dimensioni, tasso di churn, churn per tipo di contratto.

```python
# (generazione dati realistici con interazioni: vedi file completo)
print("Forma del dataset:", df.shape)
print(f"Tasso di churn: {df.churn.mean()*100:.1f}%")
print((df.groupby("tipo_contratto")["churn"].mean()*100).round(1).to_string())
print("Valori mancanti:", int(df.isna().sum().sum()))
```
*Output reale*

*Output:*
```text
Forma del dataset: (3000, 7)
Tasso di churn: 48.1%  (classe sbilanciata)

Churn per tipo di contratto:
annuale     34.7
biennale    14.7
mensile     63.7

Valori mancanti: 90 (in spesa_mensile)
```
Già l'EDA suggerisce la storia: chi ha un contratto **mensile** abbandona molto di più (63,7%) di chi ha un **biennale** (14,7%). Il tipo di contratto sarà quasi certamente la feature più importante. Annotiamolo: ci servirà per validare il modello.

### Passo 2 — Split stratificato

```python
X = df.drop(columns="churn"); y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```
*Output reale*

*Output:*
```text
Split: 2400 train / 600 test
```

### Passo 3 — Preprocessing condiviso

Come nell'esercizio 4, un `ColumnTransformer` gestisce numeriche (imputa + scala) e categoriche (one-hot). Lo definiamo **una volta** e lo riuseremo per tutti i modelli, così il confronto è equo.

```python
num_cols = ["mesi_cliente", "spesa_mensile", "num_reclami"]
cat_cols = ["tipo_contratto", "metodo_pagamento", "supporto_tecnico"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
```

### Passo 4 — Confrontare tre algoritmi

Non esiste “il” modello migliore a priori: si **confrontano**. Mettiamo a gara una regressione logistica, una random forest e un gradient boosting, tutti nella stessa pipeline, valutati in cross-validation con la **ROC AUC** (robusta allo sbilanciamento).

```python
modelli = {
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
}
for nome, mod in modelli.items():
    pipe = Pipeline([("pre", pre), ("clf", mod)])
    score = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
    print(f"  {nome:22s}: AUC {score.mean():.3f} (+/- {score.std():.3f})")
```
*Output reale*

*Output:*
```text
  LogisticRegression    : AUC 0.755 (+/- 0.018)
  RandomForest          : AUC 0.700 (+/- 0.009)
  HistGradientBoosting  : AUC 0.722 (+/- 0.012)
Algoritmo migliore: LogisticRegression
```
Sorpresa istruttiva: vince la **regressione logistica** (0,755), il modello più semplice, davanti agli ensemble più complessi. È una lezione cardine della Parte 5 (sezione 5.3): *più complesso non significa migliore*. Su molti problemi tabellari un modello semplice e ben regolarizzato è competitivo o superiore — e in più è veloce e interpretabile.

> **NOTA**  
> Questo risultato dipende dal dataset: su dati con interazioni molto forti spesso vincono HistGradientBoosting o RandomForest. Il punto metodologico non è quale vince, ma il fatto che tu lo decida con un confronto in cross-validation, non per fede nell'algoritmo di moda.

### Passo 5 — Ottimizzare il vincitore

Ottimizziamo **il modello che ha vinto il confronto** (qui la regressione logistica), cercando il miglior parametro di regolarizzazione `C` in cross-validation. Il flusso resta onesto: si tuna ciò che si è scelto, non un modello deciso a priori.

```python
pipe = Pipeline([("pre", pre),
                 ("clf", LogisticRegression(max_iter=5000, random_state=42))])
griglia = {"clf__C": [0.1, 0.5, 1.0, 3.0], "clf__penalty": ["l2"]}
ricerca = GridSearchCV(pipe, griglia, cv=5, scoring="roc_auc", n_jobs=-1)
ricerca.fit(X_tr, y_tr)
print("Migliori iperparametri:", ricerca.best_params_)
print(f"Miglior AUC in CV = {ricerca.best_score_:.3f}")
```
*Output reale*

*Output:*
```text
Migliori iperparametri: {'clf__C': 3.0, 'clf__penalty': 'l2'}
Miglior AUC in CV = 0.755
```

### Passo 6 — Valutazione finale sul test

Misuriamo sul test mai visto: AUC, matrice di confusione e report completo. È il momento della verità.

```python
best = ricerca.best_estimator_
y_proba = best.predict_proba(X_te)[:, 1]
y_pred = best.predict(X_te)
print(f"ROC AUC sul test = {roc_auc_score(y_te, y_proba):.3f}")
print(confusion_matrix(y_te, y_pred))
print(classification_report(y_te, y_pred, target_names=["resta","churn"]))
```
*Output reale*

*Output:*
```text
ROC AUC sul test = 0.801
Matrice di confusione [righe=reale, colonne=predetto]:
            pred:resta  pred:churn
reale resta      216        95
reale churn       76       213

              precision    recall  f1-score   support
       resta       0.74      0.69      0.72       311
       churn       0.69      0.74      0.71       289
    accuracy                           0.71       600
   macro avg       0.72      0.72      0.71       600
weighted avg       0.72      0.71      0.72       600
```
AUC sul test **0,801**, persino meglio della stima in CV: il modello generalizza bene. Con soglia di default intercettiamo il 74% dei churner (recall 0,74). Restano **76 churner non individuati** (falsi negativi): nel prossimo passo proviamo a recuperarli.

### Passo 7 — Importanza delle feature

Quali variabili contano davvero? La **permutation importance** mescola una colonna alla volta e misura quanto peggiora l'AUC: più peggiora, più quella feature era importante. È un metodo affidabile e valido per *qualsiasi* modello.

```python
from sklearn.inspection import permutation_importance
imp = permutation_importance(best, X_te, y_te, scoring="roc_auc",
                             n_repeats=10, random_state=42)
print(pd.Series(imp.importances_mean, index=X.columns)
      .sort_values(ascending=False).round(4).to_string())
```
*Output reale*

*Output:*
```text
tipo_contratto      0.1948
num_reclami         0.0543
mesi_cliente        0.0344
supporto_tecnico    0.0142
metodo_pagamento    0.0064
spesa_mensile       0.0020
```
Conferma netta: il **tipo di contratto** domina (0,195), seguito da reclami e anzianità — esattamente ciò che l'EDA del passo 1 lasciava intuire. Quando il modello “concorda” con l'analisi esplorativa, hai una buona ragione per **fidarti** di lui.

### Passo 8 — Analisi degli errori e leva di business

Il modello produce probabilità: spostando la **soglia** decidiamo il compromesso tra **trovare più churner** (recall alta) e **non disturbare chi resterebbe** (pochi falsi allarmi). È una scelta di business, non statistica.

```python
for soglia in [0.5, 0.4, 0.3]:
    pred_s = (y_proba >= soglia).astype(int)
    rec = recall_score(y_te, pred_s)
    fp = ((pred_s == 1) & (y_te == 0)).sum()
    print(f"  soglia {soglia:.1f}: recall churn = {rec:.3f} | falsi allarmi = {fp}")
```
*Output reale*

*Output:*
```text
soglia 0.5: recall churn = 0.737 | falsi allarmi = 95
soglia 0.4: recall churn = 0.865 | falsi allarmi = 144
soglia 0.3: recall churn = 0.924 | falsi allarmi = 184
```
Abbassando la soglia da 0,5 a 0,3 la recall sale da 0,74 a **0,92** (intercettiamo quasi tutti i churner), ma i falsi allarmi raddoppiano (da 95 a 184). **Qual è la scelta giusta?** Dipende dai costi: se una mail di retention costa pochi centesimi e perdere un cliente costa molto, conviene una soglia bassa (più recall). Se il contatto è costoso (una telefonata), si alza la soglia.

> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Questo è il cuore del mestiere: tradurre un modello in decisioni che tengono conto dei costi reali. La stessa logica governa il rilevamento di frodi e gli alert di sicurezza. Un modello senza una soglia scelta in base al business è un esercizio incompleto.

## Conclusioni del progetto

Hai portato a termine un progetto di Machine Learning **completo e difendibile**:

- **EDA** che ha generato un'ipotesi (il contratto conta), poi **confermata** dal modello.
- **Confronto motivato** di tre algoritmi in cross-validation, con scelta del vincitore basata sui dati.
- **Metrica adeguata** (ROC AUC + recall) coerente con un problema sbilanciato e col costo degli errori.
- **Tuning** del modello scelto, **valutazione onesta** sul test e **analisi degli errori** con una leva di business (la soglia).
> **APPROFONDIMENTO**  
> Per andare oltre: gestisci lo sbilanciamento con class_weight="balanced" o con SMOTE (libreria imbalanced-learn, vedi Parte 8); calibra le probabilità (CalibratedClassifierCV); stima il valore economico atteso di ciascuna soglia con una matrice di costi. Sono i passi che trasformano un buon esercizio in un sistema da produzione.
> **PROVA TU (ESTENSIONI)**  
> Aggiungi class_weight="balanced" alla regressione logistica: cambia il bilanciamento precision/recall?  
> Costruisci una matrice dei costi (es. falso negativo = 100 €, falso positivo = 5 €) e trova la soglia che minimizza il costo totale.  
> Riesegui il confronto del passo 4 aggiungendo XGBoost (Parte 8): batte la regressione logistica su questi dati?
Appendice — Schede di riferimento

## Scheda A — L'API di scikit-learn in una pagina

> Operazione

## Scheda B — Quale metrica per quale problema

> Tipo di problema

## Scheda C — I dieci errori che vedrai più spesso

- **Data leakage**: preprocessing fatto prima dello split o fuori dalla Pipeline.
- **Valutare sul training**: dà numeri illusori; valuta sempre sul test.
- **Solo accuratezza** su classi sbilanciate: usa precision/recall/F1/AUC.
- **Niente scaling** con modelli a distanza (K-Means, KNN, SVM, regressione lineare).
- **`ValueError: could not convert string to float`**: hai dato categorie testuali a un modello senza encoding.
- **`ConvergenceWarning`** nella regressione logistica: aumenta `max_iter` o scala le feature.
- **Forme incompatibili (`X has N features...`)**: il test è stato trasformato diversamente dal training (ennesimo motivo per usare la Pipeline).
- **Dimenticare `random_state`**: risultati non riproducibili, impossibili da confrontare.
- **`stratify` assente** su classi sbilanciate: split e metriche instabili.
- **Ottimizzare guardando il test**: il test si usa una sola volta, alla fine.
*Fine della guida agli esercizi della Parte 5. Prossima tappa: Parte 6 — reti neurali con TensorFlow/Keras, dove ritroverai split, metriche e diagnosi dell'overfitting su un terreno nuovo.*

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

# -*- coding: utf-8 -*-
"""
ESERCIZIO 5 - [PROGETTO] Churn dei clienti: dal dato grezzo al modello validato
Corso Python/ML/LLM - Parte 5 (scikit-learn)

Obiettivo: progetto end-to-end che integra TUTTA la Parte 5.
Si prevede quali clienti abbandoneranno (churn) un servizio in abbonamento.
Flusso: esplorazione -> split -> preprocessing -> confronto di 3 algoritmi in
cross-validation -> scelta della metrica adatta -> tuning -> valutazione su
test -> importanza delle feature -> analisi degli errori -> conclusioni.

Esegui con:  python esercizio_5_progetto_churn.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, recall_score)

# ============================================================================
# STEP 1 - Generazione di un dataset di churn realistico (riproducibile)
# ============================================================================
rng = np.random.default_rng(2024)
n = 3000
mesi_cliente = rng.integers(1, 72, n)                       # anzianita'
spesa_mensile = rng.normal(65, 25, n).clip(15, 150)
tipo_contratto = rng.choice(["mensile", "annuale", "biennale"], n,
                            p=[0.55, 0.30, 0.15])
metodo_pagamento = rng.choice(["carta", "bonifico", "bollettino"], n,
                              p=[0.45, 0.35, 0.20])
supporto_tecnico = rng.choice(["si", "no"], n, p=[0.4, 0.6])
num_reclami = rng.poisson(0.8, n)

# Probabilita' "vera" di churn. Oltre agli effetti lineari inseriamo
# NON-LINEARITA' e INTERAZIONI (tipiche dei dati reali): i nuovi clienti
# sono fragili, e contratto mensile + molti reclami e' esplosivo. Sono
# proprio questi pattern che i modelli ad albero catturano meglio di una
# semplice regressione logistica.
mensile = (tipo_contratto == "mensile")
logit = (-0.6
         + 1.3 * mensile
         - 1.2 * (tipo_contratto == "biennale")
         + 0.30 * num_reclami
         + 1.1 * (mensile & (num_reclami >= 2))        # interazione
         + 0.9 * (mesi_cliente < 6)                    # soglia: nuovi clienti
         - 0.020 * mesi_cliente
         + 0.7 * ((spesa_mensile > 100) & (supporto_tecnico == "no"))  # interazione
         + 0.4 * (supporto_tecnico == "no")
         + 0.4 * (metodo_pagamento == "bollettino")
         + rng.normal(0, 0.5, n))
prob = 1 / (1 + np.exp(-logit))
churn = (rng.random(n) < prob).astype(int)

df = pd.DataFrame({
    "mesi_cliente": mesi_cliente, "spesa_mensile": spesa_mensile.round(2),
    "num_reclami": num_reclami, "tipo_contratto": tipo_contratto,
    "metodo_pagamento": metodo_pagamento, "supporto_tecnico": supporto_tecnico,
    "churn": churn})
# Un po' di valori mancanti come nella realta'
df.loc[rng.choice(n, 90, replace=False), "spesa_mensile"] = np.nan

print("=" * 64)
print("STEP 1 - Esplorazione (EDA)")
print("=" * 64)
print("Forma del dataset:", df.shape)
print(f"Tasso di churn: {df.churn.mean()*100:.1f}%  (classe sbilanciata)")
print("\nChurn per tipo di contratto:")
print((df.groupby("tipo_contratto")["churn"].mean()*100).round(1).to_string())
print("\nValori mancanti:", int(df.isna().sum().sum()), "(in spesa_mensile)")

# ============================================================================
# STEP 2 - Split train/test stratificato
# ============================================================================
X = df.drop(columns="churn")
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\n" + "=" * 64)
print("STEP 2 - Split:", X_tr.shape[0], "train /", X_te.shape[0], "test")

# ============================================================================
# STEP 3 - Preprocessing condiviso (ColumnTransformer)
# ============================================================================
num_cols = ["mesi_cliente", "spesa_mensile", "num_reclami"]
cat_cols = ["tipo_contratto", "metodo_pagamento", "supporto_tecnico"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
print("=" * 64)
print("STEP 3 - Preprocessing pronto (num: impute+scale | cat: onehot)")

# ============================================================================
# STEP 4 - Confronto di 3 algoritmi in cross-validation
# ============================================================================
# Scegliamo ROC AUC come metrica: robusta allo sbilanciamento e indipendente
# dalla soglia. Per il churn ci interessa anche la RECALL (trovare chi parte).
modelli = {
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
}
print("=" * 64)
print("STEP 4 - Confronto algoritmi (5-fold CV, ROC AUC)")
risultati = {}
for nome, mod in modelli.items():
    pipe = Pipeline([("pre", pre), ("clf", mod)])
    score = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
    risultati[nome] = score.mean()
    print(f"  {nome:22s}: AUC {score.mean():.3f} (+/- {score.std():.3f})")
vincitore = max(risultati, key=risultati.get)
print("Algoritmo migliore:", vincitore)
print("(Lezione: su dati tabellari un modello semplice e ben regolarizzato")
print(" e' spesso competitivo o superiore agli ensemble piu' complessi - cfr. 5.3.)")

# ============================================================================
# STEP 5 - Tuning del modello VINCENTE con GridSearchCV
# ============================================================================
# Ottimizziamo davvero il vincitore del confronto: ogni modello ha la sua
# griglia di iperparametri sensata. Cosi' il flusso resta onesto e coerente.
griglie = {
    "LogisticRegression": (LogisticRegression(max_iter=5000, random_state=42),
        {"clf__C": [0.1, 0.5, 1.0, 3.0], "clf__penalty": ["l2"]}),
    "RandomForest": (RandomForestClassifier(random_state=42),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 8, 16],
         "clf__min_samples_leaf": [1, 5]}),
    "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=42),
        {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [None, 4, 8],
         "clf__max_iter": [200, 400]}),
}
modello_base, griglia = griglie[vincitore]
pipe = Pipeline([("pre", pre), ("clf", modello_base)])
ricerca = GridSearchCV(pipe, griglia, cv=5, scoring="roc_auc", n_jobs=-1)
ricerca.fit(X_tr, y_tr)
print("\n" + "=" * 64)
print(f"STEP 5 - Tuning (GridSearchCV) del vincitore: {vincitore}")
print("Migliori iperparametri:", ricerca.best_params_)
print(f"Miglior AUC in CV = {ricerca.best_score_:.3f}")

# ============================================================================
# STEP 6 - Valutazione finale sul test
# ============================================================================
best = ricerca.best_estimator_
y_proba = best.predict_proba(X_te)[:, 1]
y_pred = best.predict(X_te)
print("\n" + "=" * 64)
print("STEP 6 - Valutazione sul test (mai visto)")
print(f"ROC AUC sul test = {roc_auc_score(y_te, y_proba):.3f}")
cm = confusion_matrix(y_te, y_pred)
print("Matrice di confusione [righe=reale, colonne=predetto]:")
print("            pred:resta  pred:churn")
print(f"reale resta   {cm[0,0]:6d}    {cm[0,1]:6d}")
print(f"reale churn   {cm[1,0]:6d}    {cm[1,1]:6d}")
print("\nReport:")
print(classification_report(y_te, y_pred, target_names=["resta", "churn"]))

# ============================================================================
# STEP 7 - Importanza delle feature (permutation importance)
# ============================================================================
print("=" * 64)
print("STEP 7 - Importanza delle feature (permutation, su AUC)")
imp = permutation_importance(best, X_te, y_te, scoring="roc_auc",
                             n_repeats=10, random_state=42)
ord_imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(
    ascending=False)
print(ord_imp.round(4).to_string())

# ============================================================================
# STEP 8 - Analisi degli errori + leva di business (soglia)
# ============================================================================
print("\n" + "=" * 64)
print("STEP 8 - Analisi degli errori e soglia di business")
# Con soglia 0.5 quanti churner perdiamo? Abbassiamola per aumentare la recall.
for soglia in [0.5, 0.4, 0.3]:
    pred_s = (y_proba >= soglia).astype(int)
    rec = recall_score(y_te, pred_s)
    fp = ((pred_s == 1) & (y_te == 0)).sum()
    print(f"  soglia {soglia:.1f}: recall churn = {rec:.3f} | "
          f"falsi allarmi = {fp}")
print("Abbassando la soglia intercettiamo piu' clienti a rischio (recall su),")
print("al costo di contattarne alcuni che sarebbero rimasti (falsi allarmi).")
print("La scelta dipende dal costo della campagna di retention vs. valore del cliente.")
print("\nFINE PROGETTO.")

# -*- coding: utf-8 -*-
"""
ESERCIZIO 4 - [AVANZATO] Pipeline con ColumnTransformer + GridSearchCV
Corso Python/ML/LLM - Parte 5 (scikit-learn)

Obiettivo: costruire un flusso professionale che gestisce in modo corretto
variabili numeriche E categoriche, con valori mancanti, dentro un'unica
Pipeline. La Pipeline elimina alla radice il data leakage; GridSearchCV
sceglie automaticamente gli iperparametri in cross-validation.

Caso: prevedere se una richiesta di prestito viene APPROVATA.

Esegui con:  python esercizio_4_pipeline_gridsearch.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# --- STEP 1: dataset sintetico ma realistico, con tipi misti e NaN ----------
rng = np.random.default_rng(7)
n = 1500
reddito = rng.normal(32000, 12000, n).clip(8000)
importo = rng.normal(12000, 6000, n).clip(1000)
anni_impiego = rng.integers(0, 30, n)
eta = rng.integers(20, 70, n)
istruzione = rng.choice(["diploma", "laurea", "master", "obbligo"], n,
                        p=[0.4, 0.35, 0.1, 0.15])
contratto = rng.choice(["indet", "determ", "autonomo"], n, p=[0.5, 0.3, 0.2])
casa = rng.choice(["proprieta", "affitto", "altro"], n, p=[0.45, 0.45, 0.10])

# Relazione "vera" (latente) che decide l'approvazione + un po' di rumore
punteggio = (
    0.000035 * reddito
    - 0.00004 * importo
    + 0.03 * anni_impiego
    + 0.6 * (istruzione == "laurea") + 0.9 * (istruzione == "master")
    + 0.7 * (contratto == "indet") - 0.6 * (contratto == "autonomo")
    + 0.4 * (casa == "proprieta")
    + rng.normal(0, 0.5, n))
approvato = (punteggio > punteggio.mean()).astype(int)

df = pd.DataFrame({
    "eta": eta, "reddito": reddito, "importo": importo,
    "anni_impiego": anni_impiego, "istruzione": istruzione,
    "contratto": contratto, "casa": casa, "approvato": approvato})

# Inseriamo valori mancanti reali (5% su reddito, 8% su istruzione)
df.loc[rng.choice(n, int(0.05*n), replace=False), "reddito"] = np.nan
df.loc[rng.choice(n, int(0.08*n), replace=False), "istruzione"] = np.nan
print("STEP 1 - Dataset")
print("Forma:", df.shape, "| approvati:", int(df.approvato.sum()), "/", n)
print("Valori mancanti per colonna:")
print(df.isna().sum()[df.isna().sum() > 0].to_string())

# --- STEP 2: separare X/y e individuare colonne numeriche e categoriche -----
X = df.drop(columns="approvato")
y = df["approvato"]
num_cols = ["eta", "reddito", "importo", "anni_impiego"]
cat_cols = ["istruzione", "contratto", "casa"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\nSTEP 2 - Colonne numeriche:", num_cols)
print("          Colonne categoriche:", cat_cols)

# --- STEP 3: il ColumnTransformer (ricette diverse per tipo di colonna) -----
# Numeriche: imputa con la mediana, poi standardizza.
# Categoriche: imputa con la moda, poi one-hot encoding.
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
print("\nSTEP 3 - ColumnTransformer costruito (impute+scale | impute+onehot)")

# --- STEP 4: Pipeline completa preprocessing + modello ----------------------
pipe = Pipeline([("pre", pre),
                 ("clf", RandomForestClassifier(random_state=42))])
print("STEP 4 - Pipeline = preprocessing -> RandomForest")

# --- STEP 5: baseline in cross-validation (prima del tuning) ----------------
base_auc = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
print("\nSTEP 5 - Baseline (5-fold CV, ROC AUC)")
print(f"AUC per fold: {base_auc.round(3)}")
print(f"AUC media = {base_auc.mean():.3f} (+/- {base_auc.std():.3f})")

# --- STEP 6: GridSearchCV per gli iperparametri -----------------------------
# Nota la sintassi 'passo__parametro' per raggiungere i parametri annidati.
griglia = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 8, 16],
    "clf__min_samples_leaf": [1, 5],
}
ricerca = GridSearchCV(pipe, griglia, cv=5, scoring="roc_auc", n_jobs=-1)
ricerca.fit(X_tr, y_tr)
print("\nSTEP 6 - GridSearchCV")
print("Combinazioni provate:", len(ricerca.cv_results_["params"]),
      "x 5 fold =", len(ricerca.cv_results_["params"]) * 5, "addestramenti")
print("Migliori iperparametri:", ricerca.best_params_)
print(f"Miglior AUC in CV = {ricerca.best_score_:.3f}")

# --- STEP 7: valutazione FINALE sul test (mai visto) ------------------------
best = ricerca.best_estimator_
y_pred = best.predict(X_te)
y_proba = best.predict_proba(X_te)[:, 1]
print("\nSTEP 7 - Valutazione sul test")
print(f"ROC AUC sul test = {roc_auc_score(y_te, y_proba):.3f}")
print(classification_report(y_te, y_pred, target_names=["respinto", "approvato"]))
print("La Pipeline ha applicato imputazione, scaling e encoding in modo")
print("identico in CV, nel tuning e sul test: nessuna informazione del test")
print("e' MAI entrata nel preprocessing -> niente data leakage.")

# -*- coding: utf-8 -*-
"""
ESERCIZIO 2 - [INTERMEDIO] Classificazione binaria con matrice di confusione
Corso Python/ML/LLM - Parte 5 (scikit-learn)

Obiettivo: distinguere tumori maligni da benigni e capire perche' la sola
accuratezza non basta. Si usano precision, recall, F1, matrice di confusione
e curva ROC/AUC, scegliendo la metrica in base al COSTO degli errori.

Esegui con:  python esercizio_2_classificazione.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# --- STEP 1: i dati e la convenzione delle etichette ------------------------
dati = load_breast_cancer(as_frame=True)
X, y = dati.data, dati.target
# ATTENZIONE alla convenzione di questo dataset: 0 = maligno, 1 = benigno.
# Ci interessa individuare i MALIGNI -> definiamo "positivo" = maligno = 0,
# quindi creiamo un target in cui 1 = maligno (il caso da non perdere).
y_maligno = (y == 0).astype(int)
print("STEP 1 - Dati")
print("Righe x feature:", X.shape)
print("Distribuzione classi (1=maligno, 0=benigno):",
      dict(pd.Series(y_maligno).value_counts().sort_index()))
print(f"Percentuale di maligni: {y_maligno.mean()*100:.1f}%  -> dataset un po' sbilanciato")

# --- STEP 2: split stratificato (mantiene le proporzioni delle classi) ------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y_maligno, test_size=0.25, random_state=42, stratify=y_maligno)
print("\nSTEP 2 - Split stratificato")
print("Maligni nel train:", int(y_tr.sum()), "/", len(y_tr),
      "| nel test:", int(y_te.sum()), "/", len(y_te))

# --- STEP 3: modello in pipeline (scaling + regressione logistica) ----------
# La pipeline garantisce che lo scaler sia fittato solo sul train a ogni fold.
clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=5000, random_state=42))
clf.fit(X_tr, y_tr)
print("\nSTEP 3 - Modello addestrato (StandardScaler + LogisticRegression)")

# --- STEP 4: previsioni e baseline ingenuo ----------------------------------
y_pred = clf.predict(X_te)
acc = accuracy_score(y_te, y_pred)
# Baseline "dico sempre benigno" (classe maggioritaria):
acc_baseline = max(y_te.mean(), 1 - y_te.mean())
print("\nSTEP 4 - Accuratezza")
print(f"Accuratezza modello   = {acc:.3f}")
print(f"Accuratezza baseline  = {acc_baseline:.3f}  (dico sempre 'benigno')")
print("L'accuratezza da sola inganna: il baseline sembra gia' alto.")

# --- STEP 5: matrice di confusione ------------------------------------------
cm = confusion_matrix(y_te, y_pred)
tn, fp, fn, tp = cm.ravel()
print("\nSTEP 5 - Matrice di confusione")
print("                 Pred: benigno  Pred: maligno")
print(f"Reale benigno         {tn:5d}          {fp:5d}")
print(f"Reale maligno         {fn:5d}          {tp:5d}")
print(f"-> Falsi negativi (maligni mancati!) = {fn}  <- l'errore piu' grave")
print(f"-> Falsi positivi (falsi allarmi)    = {fp}")

# --- STEP 6: precision, recall, F1 ------------------------------------------
print("\nSTEP 6 - Metriche fini (classe positiva = maligno)")
print(f"Precision = {precision_score(y_te, y_pred):.3f}  (dei predetti maligni, quanti lo sono)")
print(f"Recall    = {recall_score(y_te, y_pred):.3f}  (dei maligni veri, quanti ne troviamo)")
print(f"F1        = {f1_score(y_te, y_pred):.3f}  (media armonica di precision e recall)")
print("\nReport completo:")
print(classification_report(y_te, y_pred,
                            target_names=["benigno", "maligno"]))

# --- STEP 7: AUC e la soglia di decisione -----------------------------------
proba = clf.predict_proba(X_te)[:, 1]    # probabilita' di "maligno"
auc = roc_auc_score(y_te, proba)
print(f"STEP 7 - ROC AUC = {auc:.3f}  (1.0 = perfetto, 0.5 = caso)")

# Abbassare la soglia da 0.5 a 0.3 aumenta la recall (meno maligni persi)
y_pred_03 = (proba >= 0.30).astype(int)
print("\nSpostando la soglia a 0.30 (priorita' alla recall):")
print(f"Recall    {recall_score(y_te, y_pred):.3f} -> {recall_score(y_te, y_pred_03):.3f}")
print(f"Precision {precision_score(y_te, y_pred):.3f} -> {precision_score(y_te, y_pred_03):.3f}")
print("In diagnosi medica perdere un maligno (FN) costa piu' di un falso allarme:")
print("si accetta meno precision in cambio di piu' recall.")

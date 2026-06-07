# -*- coding: utf-8 -*-
"""
ESERCIZIO 1 - [BASE] Regressione lineare per prevedere un prezzo
Corso Python/ML/LLM - Parte 5 (scikit-learn)

Obiettivo: prevedere il prezzo medio delle case nei distretti della California
e imparare a leggere le metriche di regressione (MAE, RMSE, R2).

Esegui con:  python esercizio_1_regressione.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- STEP 1: caricamento ed esplorazione dei dati ---------------------------
dati = fetch_california_housing(as_frame=True)
X = dati.data                     # 8 feature numeriche
y = dati.target                   # prezzo mediano in 100.000 $
print("STEP 1 - Esplorazione")
print("Numero di righe e colonne di X:", X.shape)
print("Feature disponibili:", list(X.columns))
print("Target (prime 5):", y.head().round(2).tolist(), "  [in 100k $]")
print("Prezzo medio:", round(y.mean(), 3), " min:", round(y.min(), 3),
      " max:", round(y.max(), 3))

# --- STEP 2: separazione train / test ---------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("\nSTEP 2 - Split")
print("Righe di training:", X_tr.shape[0], "| righe di test:", X_te.shape[0])

# --- STEP 3: scaling (fit SOLO sul training: niente data leakage) -----------
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)   # impara media/dev.std SOLO dal training
X_te_s = scaler.transform(X_te)       # applica gli stessi parametri al test
print("\nSTEP 3 - Scaling")
print("Media delle feature scalate (train, ~0):", X_tr_s.mean(axis=0).round(2))
print("Dev. std delle feature scalate (train, ~1):", X_tr_s.std(axis=0).round(2))

# --- STEP 4: addestramento del modello --------------------------------------
modello = LinearRegression()
modello.fit(X_tr_s, y_tr)
print("\nSTEP 4 - Addestramento: modello addestrato.")

# --- STEP 5: previsione sul test --------------------------------------------
y_pred = modello.predict(X_te_s)
print("\nSTEP 5 - Previsione (prime 5 case del test)")
confronto = pd.DataFrame({"reale": y_te.values[:5].round(2),
                          "previsto": y_pred[:5].round(2)})
print(confronto.to_string(index=False))

# --- STEP 6: valutazione con le metriche ------------------------------------
mae = mean_absolute_error(y_te, y_pred)
rmse = np.sqrt(mean_squared_error(y_te, y_pred))
r2 = r2_score(y_te, y_pred)
print("\nSTEP 6 - Metriche sul test")
print(f"MAE  = {mae:.3f}  (errore medio assoluto, in 100k $ -> ~{mae*100000:,.0f} $)")
print(f"RMSE = {rmse:.3f}  (penalizza di piu' gli errori grandi)")
print(f"R2   = {r2:.3f}  (quota di varianza spiegata, 0..1)")

# --- STEP 7: interpretazione dei coefficienti -------------------------------
coef = pd.Series(modello.coef_, index=X.columns).sort_values(key=abs,
                                                             ascending=False)
print("\nSTEP 7 - Coefficienti (su feature standardizzate)")
print(coef.round(3).to_string())

# --- STEP 8: confronto con un baseline banale -------------------------------
dummy = DummyRegressor(strategy="mean").fit(X_tr_s, y_tr)
r2_dummy = r2_score(y_te, dummy.predict(X_te_s))
print("\nSTEP 8 - Baseline (predice sempre la media)")
print(f"R2 del baseline = {r2_dummy:.3f}  (per costruzione ~0)")
print(f"Il nostro modello spiega il {r2*100:.1f}% della varianza: meglio del baseline.")

# --- STEP 9 (bonus): regolarizzazione con Ridge -----------------------------
ridge = Ridge(alpha=1.0).fit(X_tr_s, y_tr)
r2_ridge = r2_score(y_te, ridge.predict(X_te_s))
print("\nSTEP 9 - Bonus: Ridge (alpha=1.0)")
print(f"R2 Ridge = {r2_ridge:.3f}  (qui simile: il modello non era in overfitting)")

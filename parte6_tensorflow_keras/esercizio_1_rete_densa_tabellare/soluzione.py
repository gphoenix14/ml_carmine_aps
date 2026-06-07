# -*- coding: utf-8 -*-
# Parte 6 — TensorFlow e Keras (Deep Learning) — Esercizio 1 — Rete densa per classificazione binaria su dati tabellari
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)

# 1-2. Dati
dati = load_breast_cancer()
X, y = dati.data, dati.target
print("Forma di X:", X.shape, "| classi:", np.bincount(y))

# 3. Split stratificato
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scaling (fit solo sul train)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

# 5. Rete densa
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_tr.shape[1],)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid'),
])

# 6. Compilazione
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 7. Addestramento
history = model.fit(X_tr, y_tr, epochs=60, batch_size=16,
                    validation_split=0.2, verbose=0)

# 8. Valutazione
loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f"Accuratezza sul test (Keras): {acc:.3f}")
proba = model.predict(X_te, verbose=0).ravel()
pred = (proba >= 0.5).astype(int)
print(classification_report(y_te, pred, target_names=dati.target_names))

# 9. Confronto con scikit-learn
logr = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_tr, y_tr)
print("Regressione logistica:", round(logr.score(X_te, y_te), 3))
print("Random forest        :", round(rf.score(X_te, y_te), 3))

# 10. Curve
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='perdita train')
plt.plot(history.history['val_loss'], label='perdita validazione')
plt.xlabel('epoca'); plt.ylabel('perdita (binary crossentropy)')
plt.title('Rete densa su Breast Cancer'); plt.legend(); plt.tight_layout()
plt.show()

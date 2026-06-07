# -*- coding: utf-8 -*-
"""
ESERCIZIO 3 - [INTERMEDIO] Segmentazione clienti con K-Means
Corso Python/ML/LLM - Parte 5 (scikit-learn)

Obiettivo: raggruppare i clienti in segmenti omogenei SENZA etichette
(apprendimento non supervisionato). Si sceglie k con il metodo del gomito e
il silhouette score, si interpretano i gruppi e si visualizzano con la PCA.

Esegui con:  python esercizio_3_clustering.py
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# --- STEP 1: costruiamo un dataset clienti realistico e riproducibile -------
# Tre profili nascosti: giovani spendaccioni, famiglie prudenti, alto reddito.
rng = np.random.default_rng(42)
def gruppo(n, eta, reddito, spesa, freq):
    out = np.column_stack([
        rng.normal(eta[0], eta[1], n),
        rng.normal(reddito[0], reddito[1], n),
        rng.normal(spesa[0], spesa[1], n),
        rng.normal(freq[0], freq[1], n)])
    out[:, 0] = np.clip(np.round(out[:, 0]), 18, 80)   # eta intera, 18-80
    out[:, 1] = np.clip(out[:, 1], 8000, None)         # reddito non negativo
    out[:, 2] = np.clip(out[:, 2], 0, None)            # spesa non negativa
    out[:, 3] = np.clip(np.round(out[:, 3]), 1, None)  # acquisti interi >= 1
    return out
A = gruppo(120, (26, 4), (24000, 4000), (4200, 600), (28, 5))   # giovani attivi
B = gruppo(150, (45, 8), (38000, 6000), (1500, 400), (8, 3))    # famiglie prudenti
C = gruppo(90,  (52, 7), (95000, 12000), (8800, 1500), (15, 4)) # alto reddito
dati = np.vstack([A, B, C])
clienti = pd.DataFrame(dati, columns=["eta", "reddito", "spesa_annua", "acquisti_anno"])
clienti = clienti.sample(frac=1, random_state=0).reset_index(drop=True)  # mescola
print("STEP 1 - Dataset clienti")
print(clienti.describe().round(0).to_string())

# --- STEP 2: scaling (K-Means usa le distanze: le scale vanno uniformate) ---
X = StandardScaler().fit_transform(clienti)
print("\nSTEP 2 - Scaling fatto (necessario: 'reddito' altrimenti domina la distanza)")

# --- STEP 3: scelta di k con gomito (inertia) e silhouette ------------------
print("\nSTEP 3 - Scelta di k")
print(" k | inertia | silhouette")
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_)
    print(f" {k} | {km.inertia_:7.1f} | {sil:.3f}")
print("L'inertia cala sempre; il 'gomito' e il silhouette piu' alto indicano k=3.")

# --- STEP 4: clustering finale con k scelto ---------------------------------
k = 3
km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
clienti["segmento"] = km.labels_
print(f"\nSTEP 4 - K-Means con k={k}")
print("Numerosita' dei segmenti:",
      dict(clienti["segmento"].value_counts().sort_index()))

# --- STEP 5: interpretazione dei segmenti (profilo medio) -------------------
print("\nSTEP 5 - Profilo medio di ogni segmento (valori originali)")
profili = clienti.groupby("segmento").mean().round(0)
print(profili.to_string())
print("\nLettura possibile (i numeri dei cluster sono arbitrari):")
print("- un segmento giovane, reddito basso, spesa alta, molti acquisti;")
print("- un segmento maturo, reddito medio, spesa bassa, pochi acquisti;")
print("- un segmento alto reddito, spesa molto alta -> clienti premium.")

# --- STEP 6: visualizzazione in 2D con PCA ----------------------------------
pca = PCA(n_components=2, random_state=42)
proj = pca.fit_transform(X)
var = pca.explained_variance_ratio_
print("\nSTEP 6 - PCA per la visualizzazione")
print(f"Varianza spiegata dalle 2 componenti: {var.round(3)}  (somma {var.sum():.1%})")
print("Proiettando su queste 2 componenti i 3 gruppi risultano ben separati")
print("(salveresti lo scatter con Matplotlib: plt.scatter(proj[:,0], proj[:,1], c=labels)).")

# --- STEP 7: come classificare un NUOVO cliente -----------------------------
colonne = ["eta", "reddito", "spesa_annua", "acquisti_anno"]
# DataFrame con le STESSE colonne usate in addestramento (niente warning).
nuovo = pd.DataFrame([[24, 23000, 4500, 30]], columns=colonne)
# Va scalato con lo STESSO scaler: rifacciamo la pipeline in modo compatto.
scaler = StandardScaler().fit(clienti[colonne])
seg = km.predict(scaler.transform(nuovo))[0]
print("\nSTEP 7 - Nuovo cliente assegnato al segmento:", int(seg))

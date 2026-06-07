# -*- coding: utf-8 -*-
# Esercizio 4 - Heatmap delle correlazioni. Soluzione completa, identica al DOCX.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dati_clienti.csv")
num = df[["eta", "reddito", "spesa_mensile", "num_ordini", "soddisfazione"]]
corr = num.corr()

mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # nasconde meta tabella (simmetrica)

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Matrice di correlazione delle variabili numeriche")

fig.tight_layout()
fig.savefig("ex4_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

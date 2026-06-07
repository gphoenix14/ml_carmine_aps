# -*- coding: utf-8 -*-
# Esercizio 3 - Dispersione con colore per categoria. Soluzione completa, identica al DOCX.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dati_clienti.csv")

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="reddito", y="spesa_mensile",
                hue="regione", hue_order=["Nord", "Centro", "Sud", "Isole"],
                alpha=0.85, s=55, edgecolor="white", ax=ax)

# retta di tendenza globale
b, a = np.polyfit(df["reddito"], df["spesa_mensile"], 1)
xs = np.array([df["reddito"].min(), df["reddito"].max()])
ax.plot(xs, a + b * xs, color="black", ls="--", lw=2, label="tendenza globale")

r = df["reddito"].corr(df["spesa_mensile"])
ax.set_title(f"Reddito vs spesa mensile per regione (r = {r:.2f})")
ax.set_xlabel("Reddito annuo (migliaia di euro)"); ax.set_ylabel("Spesa mensile (euro)")
ax.legend(title="Regione")

fig.tight_layout()
fig.savefig("ex3_dispersione.png", dpi=150, bbox_inches="tight")
plt.show()

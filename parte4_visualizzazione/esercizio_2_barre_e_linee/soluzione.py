# -*- coding: utf-8 -*-
# Esercizio 2 - Barre e linee. Soluzione completa, identica al DOCX.
import pandas as pd
import matplotlib.pyplot as plt

df  = pd.read_csv("dati_clienti.csv")
dfm = pd.read_csv("vendite_mensili.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# --- barre: confronto fra categorie ---
barre = ax1.bar(media_reg.index, media_reg.values, color="steelblue", edgecolor="#1F4E79")
ax1.bar_label(barre, fmt="%.0f", padding=3)
ax1.set_title("Spesa media mensile per regione")
ax1.set_xlabel("Regione"); ax1.set_ylabel("Spesa media (euro)")
ax1.margins(y=0.15)

# --- linee: andamento nel tempo ---
ax2.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)
i_picco = dfm["vendite_k"].idxmax()
ax2.annotate("picco di dicembre",
             xy=(i_picco, dfm["vendite_k"].iloc[i_picco]),
             xytext=(i_picco - 4.5, dfm["vendite_k"].iloc[i_picco] + 2),
             arrowprops=dict(arrowstyle="->", color="crimson"), color="crimson")
ax2.set_title("Vendite totali per mese")
ax2.set_xlabel("Mese"); ax2.set_ylabel("Vendite (migliaia di euro)")

fig.tight_layout()
fig.savefig("ex2_barre_linee.png", dpi=150, bbox_inches="tight")
plt.show()

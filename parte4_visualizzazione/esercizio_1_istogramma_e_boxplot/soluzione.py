# -*- coding: utf-8 -*-
# Esercizio 1 - Istogramma e boxplot. Soluzione completa, identica al DOCX.
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dati_clienti.csv")
spesa = df["spesa_mensile"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5),
                               gridspec_kw={"width_ratios": [2, 1]})

# --- istogramma: la forma della distribuzione ---
ax1.hist(spesa, bins=25, color="steelblue", edgecolor="white")
ax1.axvline(spesa.mean(),   color="crimson",  ls="--", lw=2, label=f"media = {spesa.mean():.0f} euro")
ax1.axvline(spesa.median(), color="seagreen", ls="-",  lw=2, label=f"mediana = {spesa.median():.0f} euro")
ax1.set_title("Distribuzione della spesa mensile")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("Numero di clienti")
ax1.legend()

# --- boxplot: cinque numeri e valori anomali ---
ax2.boxplot(spesa, patch_artist=True,
            boxprops=dict(facecolor="#EAF1FB"),
            medianprops=dict(color="crimson", linewidth=2))
ax2.set_title("Boxplot")
ax2.set_ylabel("Spesa mensile (euro)")
ax2.set_xticklabels(["tutti i clienti"])

fig.tight_layout()
fig.savefig("ex1_distribuzione.png", dpi=150, bbox_inches="tight")
plt.show()

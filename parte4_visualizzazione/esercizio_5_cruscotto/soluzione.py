# -*- coding: utf-8 -*-
# Esercizio 5 - Cruscotto 2x2. Soluzione completa, identica al DOCX.
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df  = pd.read_csv("dati_clienti.csv")
dfm = pd.read_csv("vendite_mensili.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
(ax1, ax2), (ax3, ax4) = axes

# 1) distribuzione della spesa (istogramma)
ax1.hist(df["spesa_mensile"], bins=25, color="steelblue", edgecolor="white")
ax1.axvline(df["spesa_mensile"].median(), color="crimson", ls="--", lw=2)
ax1.set_title("1. Come si distribuisce la spesa")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("N. clienti")

# 2) spesa media per regione (barre)
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)
b2 = ax2.bar(media_reg.index, media_reg.values, color="seagreen", edgecolor="#145A23")
ax2.bar_label(b2, fmt="%.0f", padding=2)
ax2.set_title("2. Dove si spende di più")
ax2.set_xlabel("Regione"); ax2.set_ylabel("Spesa media (euro)")
ax2.margins(y=0.18)

# 3) reddito vs spesa (dispersione con colore)
sns.scatterplot(data=df, x="reddito", y="spesa_mensile", hue="regione",
                hue_order=ordine, alpha=0.8, legend=False, ax=ax3)
ax3.set_title("3. Chi guadagna di più spende di più")
ax3.set_xlabel("Reddito (migliaia di euro)"); ax3.set_ylabel("Spesa mensile (euro)")

# 4) andamento mensile (linea)
ax4.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)
ax4.set_title("4. Quando si vende di più")
ax4.set_xlabel("Mese"); ax4.set_ylabel("Vendite (migliaia euro)")
ax4.tick_params(axis="x", labelrotation=45)

fig.suptitle("Cruscotto clienti - una storia in quattro grafici",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("ex5_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()

# -*- coding: utf-8 -*-
# Parte 3 — Pandas — Esercizio 2 — [Base] Selezione e filtraggio: loc, iloc e maschere
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import pandas as pd

vendite = pd.DataFrame({
    "prodotto":  ["Mouse", "Tastiera", "Monitor", "Cuffie", "Webcam", "SSD"],
    "categoria": ["Accessori", "Accessori", "Video", "Audio", "Video", "Storage"],
    "prezzo":    [15.0, 45.0, 220.0, 80.0, 60.0, 95.0],
    "quantita":  [40, 25, 8, 18, 12, 30],
    "regione":   ["Sud", "Nord", "Nord", "Sud", "Centro", "Nord"],
})
vendite["totale"] = vendite["prezzo"] * vendite["quantita"]
print(vendite)
print(vendite.iloc[0])          # la prima RIGA (come Series)
print(vendite.iloc[0:3, 0:2])   # righe 0,1,2  e  colonne 0,1
vp = vendite.set_index("prodotto")
print(vp.loc["Monitor"])              # la riga etichettata "Monitor"
print(vp.loc[["Mouse", "SSD"], ["prezzo", "totale"]])
maschera = vendite["prezzo"] > 50
print(maschera)               # la maschera: una Series di True/False
print(vendite[vendite["prezzo"] > 50])   # solo le righe dove e' True
# regione Nord  E  totale superiore a 1000
filtro = (vendite["regione"] == "Nord") & (vendite["totale"] > 1000)
print(vendite[filtro])
# categoria fra Video o Audio
print(vendite[vendite["categoria"].isin(["Video", "Audio"])])
# la stessa logica del Passo 4, in stile SQL
print(vendite.query("prezzo < 100 and quantita >= 20"))
v2 = vendite.copy()
v2["scontato"] = v2["totale"]                     # copia di partenza
v2.loc[v2["totale"] > 1000, "scontato"] *= 0.9    # sconto dove totale > 1000
print(v2[["prodotto", "totale", "scontato"]])

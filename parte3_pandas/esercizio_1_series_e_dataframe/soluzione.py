# -*- coding: utf-8 -*-
# Parte 3 — Pandas — Esercizio 1 — [Base] Series e DataFrame: dal CSV all'ispezione
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import pandas as pd

voti = pd.Series([28, 30, 24, 27],
                 index=["Anna", "Bruno", "Carla", "Dario"],
                 name="voto")
print(voti)
print(voti["Bruno"])   # accesso per ETICHETTA
print(voti.iloc[0])    # accesso per POSIZIONE (la prima)
print(voti.mean())     # un'aggregazione: la media
dati = {
    "nome":  ["Anna", "Bruno", "Carla", "Dario", "Elena"],
    "eta":   [20, 22, 21, 23, 20],
    "voto":  [28, 30, 24, 27, 30],
    "citta": ["Napoli", "Roma", "Napoli", "Milano", "Roma"],
}
df = pd.DataFrame(dati)
print(df)
df.to_csv("studenti.csv", index=False)
df = pd.read_csv("studenti.csv")
print(df.head(3))
print(df.shape)            # (righe, colonne)
print(list(df.columns))    # nomi delle colonne
print(df.dtypes)           # tipo di ciascuna colonna
df.info()
print(df.describe())
print(df["voto"])            # stringa  -> Series (una colonna)
print(df[["nome", "voto"]])  # lista    -> DataFrame (più colonne)

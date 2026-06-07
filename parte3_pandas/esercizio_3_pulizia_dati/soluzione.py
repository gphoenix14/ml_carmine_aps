# -*- coding: utf-8 -*-
# Parte 3 — Pandas — Esercizio 3 — [Intermedio] Pulizia dei dati: mancanti, formati e duplicati
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import pandas as pd

sporco = pd.DataFrame({
    "cliente":     ["  Mario Rossi", "luisa bianchi", "Anna Verdi", "luisa bianchi", "Marco Neri"],
    "citta":       ["Napoli", "ROMA", "Milano", "ROMA", "Napoli"],
    "eta":         [34, 41, None, 41, 29],
    "fatturato":   ["1.200", "3.450", "980", "3.450", "2.100"],
    "data_ordine": ["15/01/2025", "03/02/2025", "20/03/2025", "03/02/2025", "11/04/2025"],
})
print(sporco)
print(sporco.dtypes)
print(sporco.isna().sum())
df = sporco.copy()
df["cliente"] = df["cliente"].str.strip().str.title()
df["citta"]   = df["citta"].str.strip().str.title()
print(df[["cliente", "citta"]])
df["fatturato"] = pd.to_numeric(df["fatturato"].str.replace(".", "", regex=False))
print(df["fatturato"])
df["data_ordine"] = pd.to_datetime(df["data_ordine"], dayfirst=True)
print(df["data_ordine"])
print("Righe duplicate:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Righe rimaste:", len(df))
mediana = df["eta"].median()
df["eta"] = df["eta"].fillna(mediana).astype("int64")
print("Mediana usata:", mediana)
print(df)
print(df.dtypes)
print("Mancanti residui:", df.isna().sum().sum())

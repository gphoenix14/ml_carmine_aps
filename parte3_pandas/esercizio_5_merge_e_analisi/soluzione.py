# -*- coding: utf-8 -*-
# Parte 3 — Pandas — Esercizio 5 — [Avanzato] Merge di due dataset e mini-analisi esplorativa
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import pandas as pd

clienti = pd.DataFrame({
    "id_cliente": [101, 102, 103, 104, 105, 106, 107],
    "nome": ["Mario Rossi", "Luisa Bianchi", "Anna Verdi", "Marco Neri",
             "Sara Gialli", "Paolo Blu", "Elena Viola"],
    "regione": ["Campania", "Lazio", "Lombardia", "Campania",
                "Lazio", "Lombardia", "Campania"],
})

ordini = pd.DataFrame({
    "id_ordine":  list(range(1, 13)),
    "id_cliente": [101, 102, 101, 103, 104, 101, 105, 103, 102, 106, 101, 104],
    "totale":     [250.0, 90.0, 140.0, 500.0, 75.0, 320.0, 60.0, 210.0, 130.0, 410.0, 95.0, 180.0],
    "data":       ["2025-01-05", "2025-01-07", "2025-02-02", "2025-02-15", "2025-03-01",
                   "2025-03-10", "2025-03-22", "2025-04-01", "2025-04-09", "2025-04-18",
                   "2025-05-02", "2025-05-20"],
})
print(clienti)
print(ordini.head())
completo = ordini.merge(clienti, on="id_cliente", how="left")
completo["data"] = pd.to_datetime(completo["data"])
print(completo.head())
for tipo in ["left", "inner", "outer"]:
    n = len(ordini.merge(clienti, on="id_cliente", how=tipo))
    print(tipo, "->", n, "righe")
chk = ordini.merge(clienti, on="id_cliente", how="outer", indicator=True)
senza_ordini = chk.loc[chk["_merge"] == "right_only", ["id_cliente", "nome"]]
print(senza_ordini)
top = completo.groupby("nome")["totale"].sum().nlargest(5)
print(top)
print(completo.groupby("regione")["totale"].sum().sort_values(ascending=False))
print(completo.groupby("regione")["totale"].agg(["count", "mean"]).round(2))
completo["mese"] = completo["data"].dt.to_period("M")
print(completo.groupby("mese")["totale"].sum())
print("Ordini totali:   ", len(completo))
print("Fatturato totale:", completo["totale"].sum())
print("Scontrino medio: ", round(completo["totale"].mean(), 2))

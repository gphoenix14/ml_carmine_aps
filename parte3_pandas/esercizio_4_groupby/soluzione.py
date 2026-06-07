# -*- coding: utf-8 -*-
# Parte 3 — Pandas — Esercizio 4 — [Intermedio] Aggregazioni con groupby
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import pandas as pd

ordini = pd.DataFrame({
    "regione":   ["Sud", "Nord", "Nord", "Sud", "Centro", "Nord", "Sud", "Centro"],
    "categoria": ["A", "B", "A", "A", "B", "B", "B", "A"],
    "totale":    [120, 300, 250, 90, 180, 220, 130, 160],
    "pezzi":     [2, 5, 3, 1, 4, 3, 2, 2],
})
print(ordini)
print(ordini.groupby("regione")["totale"].sum())
print(ordini.groupby("regione")["totale"].agg(["sum", "mean", "count"]))
ris = ordini.groupby("regione").agg(
    fatturato=("totale", "sum"),
    ordine_medio=("totale", "mean"),
    pezzi_tot=("pezzi", "sum"),
).sort_values("fatturato", ascending=False)
print(ris)
print(ordini.groupby(["regione", "categoria"])["totale"].sum())
print(pd.pivot_table(ordini, values="totale", index="regione",
                     columns="categoria", aggfunc="sum", fill_value=0))
o2 = ordini.copy()
o2["tot_regione"] = o2.groupby("regione")["totale"].transform("sum")
o2["quota_%"] = (o2["totale"] / o2["tot_regione"] * 100).round(1)
print(o2)

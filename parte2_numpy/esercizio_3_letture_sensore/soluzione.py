# -*- coding: utf-8 -*-
# Parte 2 — NumPy — Esercizio 3 — [Intermedio] Pulire le letture di un sensore
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np

letture = np.array([21.5, 22.0, -999, 23.1, 60.5, 22.8, -999, 21.9, 24.0, 23.3])

guasti = (letture == -999) | (letture > 50)   # sentinella OPPURE outlier
n_guasti = int(guasti.sum())                  # 3

validi = letture[~guasti]                      # solo i dati buoni
media_valida = round(validi.mean(), 2)         # 22.66

ripulite = np.where(guasti, np.nan, letture)   # guasti -> NaN
media_nan = round(np.nanmean(ripulite), 2)     # 22.66 (identica)

tagliate = np.clip(letture, 0, 40)             # outlier nel range [0, 40]
comfort  = letture[(letture >= 20) & (letture <= 25)]   # zona comfort

# -*- coding: utf-8 -*-
# Parte 2 — NumPy — Esercizio 1 — [Base] La tavola pitagorica
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np

v = np.arange(1, 11)                         # fattori 1..10
print(v.ndim, v.shape, v.size, v.dtype)      # 1 (10,) 10 int32

# Tavola pitagorica per broadcasting (prodotto esterno), senza cicli
tavola = v[:, np.newaxis] * v[np.newaxis, :]
print(tavola.shape)                          # (10, 10)

print(tavola[6])          # tabellina del 7 (riga di indice 6)
print(np.diag(tavola))    # diagonale = quadrati perfetti
print(tavola[:3, :3])     # blocco 3x3 in alto a sinistra

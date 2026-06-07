# -*- coding: utf-8 -*-
# Parte 2 — NumPy — Esercizio 4 — [Avanzato] La matrice delle distanze
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np

P = np.array([[0., 0.], [3., 0.], [0., 4.], [3., 4.], [6., 8.]])

# Matrice delle distanze in due righe, per broadcasting
diff = P[:, np.newaxis, :] - P[np.newaxis, :, :]   # (5, 5, 2)
D = np.sqrt((diff ** 2).sum(axis=2))               # (5, 5)

# Vicino piu' vicino di ciascun punto (escludendo se stesso)
D_no_self = D.copy()
np.fill_diagonal(D_no_self, np.inf)
vicino = D_no_self.argmin(axis=1)                  # [1 0 3 2 3]

# -*- coding: utf-8 -*-
# Parte 2 — NumPy — Esercizio 2 — [Intermedio] Disegnare con lo slicing
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np

# 1) Scacchiera 8x8
board = np.zeros((8, 8), dtype=int)
board[::2, 1::2] = 1
board[1::2, ::2] = 1

# 2) Cornice 6x6
frame = np.zeros((6, 6), dtype=int)
frame[0, :] = frame[-1, :] = 1
frame[:, 0] = frame[:, -1] = 1

# 3) Ribaltamenti (sono viste, non copie)
capovolta  = board[::-1]      # specchio verticale
specchiata = board[:, ::-1]   # specchio orizzontale

# 4) Vista vs copia
riga = board[0]; riga[:] = 9          # cambia anche board
riga_c = board[0].copy(); riga_c[:] = 7   # board NON cambia

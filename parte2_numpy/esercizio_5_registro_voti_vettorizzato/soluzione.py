# -*- coding: utf-8 -*-
# Parte 2 — NumPy — Esercizio 5 — [Avanzato] Il registro dei voti vettorizzato
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import numpy as np

studenti = np.array(["Anna", "Bruno", "Carla", "Dino", "Elsa", "Fabio"])
materie  = np.array(["Mate", "Ita", "Sto", "Sci"])
voti = np.array([
    [30, 28, 27, 30], [18, 20, 16, 22], [25, 24, 30, 28],
    [15, 17, 14, 19], [28, 30, 29, 27], [21, 19, 23, 18],
])

media_studente = voti.mean(axis=1)     # per riga (studente)
media_materia  = voti.mean(axis=0)     # per colonna (materia)

i_best   = media_studente.argmax()                 # indice del migliore
promossi = studenti[(voti >= 18).all(axis=1)]      # sufficienza ovunque
ordine   = np.argsort(media_studente)[::-1]        # classifica decrescente
classifica = studenti[ordine]

z = (voti - voti.mean(axis=0)) / voti.std(axis=0)  # z-score per materia
righe, colonne = np.where(z > 1)                   # eccellenze (coordinate)

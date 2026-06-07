# -*- coding: utf-8 -*-
# Parte 1 — Python di base — Esercizio 1 — Analizzatore di testo
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import string

def normalizza(parola):
    """Minuscolo e senza punteggiatura ai bordi."""
    return parola.strip(string.punctuation).lower()

def analizza(testo):
    """Stampa un piccolo rapporto statistico sul testo."""
    parole = testo.split()
    parole_pulite = [normalizza(p) for p in parole]

    n_vocali = sum(1 for c in testo if c in "aeiouAEIOU")
    frequenze = {}
    for p in parole_pulite:
        frequenze[p] = frequenze.get(p, 0) + 1

    parola_top = max(frequenze, key=frequenze.get)
    top3 = sorted(frequenze.items(), key=lambda kv: kv[1], reverse=True)[:3]

    print("Caratteri totali:", len(testo))
    print("Caratteri senza spazi:", len(testo.replace(" ", "").replace("\n", "")))
    print("Parole:", len(parole))
    print("Frasi:", testo.count("."))
    print("Vocali:", n_vocali)
    print("Parole uniche:", len(set(parole_pulite)))
    print("Parola piu' frequente:", parola_top, "(", frequenze[parola_top], "volte )")
    print("Top 3:", top3)

if __name__ == "__main__":
    testo = """Python e' un linguaggio potente. Python e' anche semplice da imparare.
Imparare Python apre molte porte: dati, web, automazione."""
    analizza(testo)

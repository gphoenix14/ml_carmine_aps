# -*- coding: utf-8 -*-
# Parte 1 — Python di base — Esercizio 2 — Indovina il numero
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import random

MAX_TENTATIVI = 7

def leggi_tentativo(n_tentativo):
    """Chiede un intero finche' l'utente non ne fornisce uno valido."""
    while True:
        try:
            return int(input(f"Tentativo {n_tentativo} > "))
        except ValueError:
            print("Devi inserire un numero intero.")

def suggerimento(tentativo, segreto):
    if tentativo == segreto:
        return "esatto"
    elif tentativo < segreto:
        return "troppo basso"
    else:
        return "troppo alto"

def gioca():
    segreto = random.randint(1, 100)
    print(f"Indovina il numero (1-100). Hai {MAX_TENTATIVI} tentativi.")
    for n in range(1, MAX_TENTATIVI + 1):
        esito = suggerimento(leggi_tentativo(n), segreto)
        if esito == "esatto":
            print(f"Esatto! Indovinato in {n} tentativi.")
            break
        print(esito.capitalize() + "!")
    else:
        print(f"Hai esaurito i tentativi. Il numero era {segreto}.")

if __name__ == "__main__":
    while True:
        gioca()
        if input("Giochiamo ancora? (s/n) ").lower() != "s":
            print("Alla prossima!")
            break

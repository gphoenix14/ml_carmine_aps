# -*- coding: utf-8 -*-
# Parte 1 — Python di base — Esercizio 3 — Registro voti della classe
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

def media(voti):
    """Media aritmetica; 0.0 se la lista e' vuota."""
    return sum(voti) / len(voti) if voti else 0.0

def stampa_report(registro, soglia=24):
    medie = {nome: media(voti) for nome, voti in registro.items()}

    for nome, m in medie.items():
        print(f"{nome:6} media {m:5.2f}")

    media_classe = sum(medie.values()) / len(medie)
    print(f"Media di classe: {media_classe:.2f}")

    promossi  = [nome for nome, m in medie.items() if m >= soglia]
    a_rischio = [nome for nome, m in medie.items() if m < soglia]
    print(f"Promossi (>={soglia}):", promossi)
    print(f"A rischio (<{soglia}):", a_rischio)

    classifica = sorted(medie.items(), key=lambda kv: kv[1], reverse=True)
    print("Classifica:")
    for posizione, (nome, m) in enumerate(classifica, start=1):
        print(f"  {posizione}. {nome} ({m:.2f})")

if __name__ == "__main__":
    registro = {
        "Anna":  [28, 30, 26, 30],
        "Luca":  [18, 24, 21],
        "Marco": [30, 30, 30, 28, 27],
        "Sara":  [22, 17, 25, 28],
    }
    stampa_report(registro)

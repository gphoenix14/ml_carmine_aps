# -*- coding: utf-8 -*-
# Parte 1 — Python di base — Esercizio 5 — Mini-gestionale di magazzino (OOP)
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import json

class ProdottoNonTrovato(Exception):
    """Sollevata quando si opera su un codice non presente in magazzino."""
    pass

class Prodotto:
    def __init__(self, codice, nome, prezzo, quantita):
        self.codice = codice
        self.nome = nome
        self.prezzo = prezzo
        self.quantita = quantita

    def valore(self):
        return self.prezzo * self.quantita

    def to_dict(self):
        return {"tipo": "Prodotto", "codice": self.codice, "nome": self.nome,
                "prezzo": self.prezzo, "quantita": self.quantita}

    def __str__(self):
        return f"[{self.codice}] {self.nome}: {self.quantita} pz x {self.prezzo:.2f} EUR = {self.valore():.2f} EUR"

class ProdottoDeperibile(Prodotto):
    def __init__(self, codice, nome, prezzo, quantita, scadenza):
        super().__init__(codice, nome, prezzo, quantita)
        self.scadenza = scadenza

    def to_dict(self):
        d = super().to_dict()
        d["tipo"] = "ProdottoDeperibile"
        d["scadenza"] = self.scadenza
        return d

    def __str__(self):
        return super().__str__() + f" (scade il {self.scadenza})"

def crea_da_dict(d):
    """Factory: ricostruisce l'oggetto giusto a partire dal dizionario."""
    if d["tipo"] == "ProdottoDeperibile":
        return ProdottoDeperibile(d["codice"], d["nome"], d["prezzo"], d["quantita"], d["scadenza"])
    return Prodotto(d["codice"], d["nome"], d["prezzo"], d["quantita"])

class Magazzino:
    def __init__(self):
        self.prodotti = {}

    def aggiungi(self, prodotto):
        self.prodotti[prodotto.codice] = prodotto

    def rimuovi(self, codice):
        if codice not in self.prodotti:
            raise ProdottoNonTrovato(f"Codice {codice} inesistente")
        del self.prodotti[codice]

    def valore_totale(self):
        return sum(p.valore() for p in self.prodotti.values())

    def sotto_scorta(self, soglia=5):
        return [p for p in self.prodotti.values() if p.quantita < soglia]

    def salva(self, percorso="magazzino.json"):
        dati = [p.to_dict() for p in self.prodotti.values()]
        with open(percorso, "w", encoding="utf-8") as f:
            json.dump(dati, f, indent=2, ensure_ascii=False)

    def carica(self, percorso="magazzino.json"):
        try:
            with open(percorso, encoding="utf-8") as f:
                for d in json.load(f):
                    self.aggiungi(crea_da_dict(d))
        except FileNotFoundError:
            pass

def menu():
    mag = Magazzino()
    mag.carica()
    while True:
        print("\n1) Elenca  2) Aggiungi  3) Rimuovi  4) Valore totale  0) Esci")
        scelta = input("Scelta > ").strip()
        if scelta == "1":
            for p in mag.prodotti.values():
                print(p)
        elif scelta == "2":
            codice = input("Codice: ").strip()
            nome = input("Nome: ").strip()
            try:
                prezzo = float(input("Prezzo: "))
                quantita = int(input("Quantita: "))
            except ValueError:
                print("Prezzo/quantita non validi.")
                continue
            mag.aggiungi(Prodotto(codice, nome, prezzo, quantita))
            mag.salva()
        elif scelta == "3":
            try:
                mag.rimuovi(input("Codice da rimuovere: ").strip())
                mag.salva()
            except ProdottoNonTrovato as e:
                print("Errore:", e)
        elif scelta == "4":
            print(f"Valore totale: {mag.valore_totale():.2f} EUR")
        elif scelta == "0":
            print("Arrivederci!")
            break
        else:
            print("Scelta non valida.")

if __name__ == "__main__":
    menu()

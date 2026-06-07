# -*- coding: utf-8 -*-
# Parte 1 — Python di base — Esercizio 4 — Gestore spese da file (CSV → JSON)
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

import csv, json
from collections import defaultdict

def analizza_spese(file_csv, file_report):
    totale = 0.0
    per_categoria = defaultdict(float)
    n_validi = 0
    scartate = []

    with open(file_csv, encoding="utf-8") as f:
        for n_riga, riga in enumerate(csv.DictReader(f), start=2):
            try:
                importo = float(riga["importo"])
            except (ValueError, TypeError):
                scartate.append(n_riga)
                continue
            totale += importo
            per_categoria[riga["categoria"]] += importo
            n_validi += 1

    report = {
        "totale": round(totale, 2),
        "per_categoria": {c: round(v, 2) for c, v in sorted(per_categoria.items())},
        "n_movimenti_validi": n_validi,
        "righe_scartate": scartate,
        "categoria_piu_costosa": max(per_categoria, key=per_categoria.get),
    }
    with open(file_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report

if __name__ == "__main__":
    risultato = analizza_spese("spese.csv", "report_spese.json")
    print(json.dumps(risultato, indent=2, ensure_ascii=False))

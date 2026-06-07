# Esercizio 4 — Gestore spese da file (CSV → JSON)

> Voce
> **OBIETTIVO**  
> Costruiremo un mini-gestore di spese che legge i movimenti da un file CSV (il formato dei fogli di calcolo), li pulisce scartando le righe non valide, calcola i totali per categoria e salva un report JSON. È il primo esercizio che dialoga col mondo esterno: file in ingresso, file in uscita.

## Cosa costruiamo

Partiamo da un file `spese.csv`. La prima riga è l'*intestazione* con i nomi delle colonne; nota che abbiamo lasciato di proposito due righe **problematiche** (un importo mancante e uno scritto a parole), per imparare a gestirle:

*Contenuto di spese.csv*

*Output:*
```text
data,categoria,importo,descrizione
2026-01-03,Spesa,42.50,supermercato
2026-01-05,Trasporti,1.50,biglietto bus
2026-01-05,Spesa,17.20,panetteria
2026-01-08,Svago,,cinema con amici
2026-01-12,Trasporti,28.00,benzina
2026-01-15,Spesa,tanti,errore di battitura
2026-01-20,Bollette,89.90,luce e gas
```
Il programma finito produrrà questo report `report_spese.json`:

*Contenuto di report_spese.json*

*Output:*
```text
{
  "totale": 179.1,
  "per_categoria": {
    "Bollette": 89.9,
    "Spesa": 59.7,
    "Trasporti": 29.5
  },
  "n_movimenti_validi": 5,
  "righe_scartate": [
    5,
    7
  ],
  "categoria_piu_costosa": "Bollette"
}
```

## Analisi: scomponiamo il problema

- **Capire il formato CSV** e creare un file di esempio.
- **Leggere** il file riga per riga con `csv.DictReader` dentro un `with`.
- **Validare** ogni importo: le righe non numeriche vanno *scartate*, non devono bloccare il programma.
- **Aggregare** i totali per categoria con `collections.defaultdict`.
- **Calcolare** totale generale e categoria più costosa.
- **Salvare** il report in JSON con `json.dump`.

## Costruzione passo per passo

### Passo 1 — Il formato CSV e un file di prova

Un **CSV** (*Comma-Separated Values*) è un semplice file di testo in cui ogni riga è un record e i campi sono separati da virgole. È lo standard di fatto per i dati tabellari. Creiamo il file di esempio da codice, così l'esercizio è autosufficiente; il blocco `with` garantisce che il file venga **chiuso** correttamente anche in caso di errore.

```python
contenuto = """data,categoria,importo,descrizione
2026-01-03,Spesa,42.50,supermercato
2026-01-05,Trasporti,1.50,biglietto bus
2026-01-05,Spesa,17.20,panetteria
2026-01-08,Svago,,cinema con amici
2026-01-12,Trasporti,28.00,benzina
2026-01-15,Spesa,tanti,errore di battitura
2026-01-20,Bollette,89.90,luce e gas
"""

with open("spese.csv", "w", encoding="utf-8") as f:
    f.write(contenuto)
```
> **NOTA**  
> Specifica sempre encoding="utf-8" aprendo i file: garantisce che lettere accentate e simboli vengano letti e scritti correttamente, su qualunque sistema operativo. È una piccola abitudine che evita molti grattacapi.

### Passo 2 — Leggere il CSV con DictReader

Il modulo `csv` della libreria standard sa interpretare il formato. `csv.DictReader` è particolarmente comodo: usa la prima riga come intestazione e restituisce **ogni riga come un dizionario** `{nome_colonna: valore}`, così accediamo ai campi per nome anziché per posizione.

```python
import csv

with open("spese.csv", encoding="utf-8") as f:
    lettore = csv.DictReader(f)
    for riga in lettore:
        print(riga)
        break        # stampo solo la prima per vedere com'e' fatta
```
*Output:*
```text
{'data': '2026-01-03', 'categoria': 'Spesa', 'importo': '42.50', 'descrizione': 'supermercato'}
```
Osserva che **tutti i valori sono stringhe**, anche `'42.50'`: il CSV non conosce i tipi. Sarà compito nostro convertire l'importo in numero — ed è proprio lì che possono nascere gli errori.

### Passo 3 — Validare gli importi (il cuore della robustezza)

I dati reali sono *sporchi*: importi mancanti, scritti a parole, con simboli. La regola è **garbage in, garbage out**: se non puliamo, i conti saranno falsati. Proviamo a convertire ogni importo con `float()` dentro un `try`; se fallisce (importo vuoto o non numerico), registriamo il **numero di riga** scartato e proseguiamo con `continue`.

```python
import csv
from collections import defaultdict

totale = 0.0
per_categoria = defaultdict(float)   # categoria -> somma (parte da 0.0)
n_validi = 0
scartate = []

with open("spese.csv", encoding="utf-8") as f:
    lettore = csv.DictReader(f)
    for n_riga, riga in enumerate(lettore, start=2):   # riga 1 = intestazione
        try:
            importo = float(riga["importo"])
        except (ValueError, TypeError):
            scartate.append(n_riga)     # importo non valido: salto la riga
            continue
        totale += importo
        per_categoria[riga["categoria"]] += importo
        n_validi += 1

print("Righe scartate:", scartate)
print("Movimenti validi:", n_validi)
```
*Output:*
```text
Righe scartate: [5, 7]
Movimenti validi: 5
```
Due dettagli importanti. `enumerate(lettore, start=2)` numera le righe partendo da 2, perché la riga 1 del file è l'intestazione: così i numeri scartati `[5, 7]` corrispondono alle righe reali del file. E catturiamo **due** eccezioni insieme, `(ValueError, TypeError)`: `ValueError` per «tanti» (testo non numerico), `TypeError` per il campo vuoto. `continue` salta al giro successivo senza eseguire il resto del corpo del ciclo.

### Passo 4 — Aggregare per categoria con defaultdict

Abbiamo già aggregato nel passo precedente grazie a `defaultdict(float)`. È la versione "intelligente" del dizionario: quando accedi a una chiave **mai vista**, invece di sollevare `KeyError` la crea con un valore di default (qui `0.0`). Così `per_categoria[cat] += importo` funziona anche la prima volta, senza il `.get(...)` che usavamo nell'Esercizio 1.

```python
# Cosa contiene ora per_categoria:
for categoria, somma in sorted(per_categoria.items()):
    print(f"{categoria:10} {somma:7.2f}")
```
*Output:*
```text
Bollette     89.90
Spesa        59.70
Trasporti    29.50
```

### Passo 5 — Totale e categoria più costosa

Il totale lo abbiamo accumulato strada facendo. La categoria con la spesa maggiore si trova con `max()` e il parametro `key`, come nell'Esercizio 1: chiediamo la chiave con il valore associato più alto.

```python
categoria_top = max(per_categoria, key=per_categoria.get)
print(f"Totale speso: {totale:.2f}")
print(f"Categoria piu' costosa: {categoria_top}")
```
*Output:*
```text
Totale speso: 179.10
Categoria piu' costosa: Bollette
```

### Passo 6 — Salvare il report in JSON

Il **JSON** è il formato di scambio dati più diffuso (lingua franca delle API web): rappresenta dizionari e liste in modo leggibile. Costruiamo un dizionario `report` e lo scriviamo con `json.dump`. L'opzione `indent=2` lo rende leggibile (*pretty print*); `ensure_ascii=False` mantiene leggibili gli accenti. Usiamo una *dict comprehension* per arrotondare gli importi a 2 decimali.

```python
import json

report = {
    "totale": round(totale, 2),
    "per_categoria": {c: round(v, 2) for c, v in sorted(per_categoria.items())},
    "n_movimenti_validi": n_validi,
    "righe_scartate": scartate,
    "categoria_piu_costosa": max(per_categoria, key=per_categoria.get),
}

with open("report_spese.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("Report salvato in report_spese.json")
```
Per **rileggere** il report in un secondo momento basterebbe l'operazione inversa, `json.load`: `with open("report_spese.json", encoding="utf-8") as f: dati = json.load(f)`. Scrittura e lettura JSON sono perfettamente simmetriche.

## Programma completo

```python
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
```
Nota `json.dumps` (con la *s* finale) usato per la stampa a schermo: a differenza di `json.dump`, non scrive su file ma restituisce una **stringa** JSON. È comodo per controllare al volo il risultato.

> **ERRORI COMUNI DA EVITARE**  
> File non chiuso. Aprire i file con with garantisce la chiusura automatica. Evita open() "nudo" senza with.  
> Numero di riga sbagliato. Con DictReader la prima riga di dati è la riga 2 del file (la 1 è l'intestazione): per questo enumerate(..., start=2).  
> Catturare solo `ValueError`. L'importo vuoto può dare TypeError: cattura entrambe con except (ValueError, TypeError).  
> Confondere `dump` e `dumps`. json.dump(obj, file) scrive su file; json.dumps(obj) restituisce una stringa. Stessa coppia per load/loads.  
> Dimenticare `encoding="utf-8"`. Su alcuni sistemi gli accenti diventano caratteri strani: specifica sempre la codifica.

## Varianti e sfide

- **Conteggio per categoria** (quanti movimenti, non solo la somma) usando in più un `collections.Counter`.
- **Spesa media per movimento** e spesa media per categoria.
- **Filtrare per mese** leggendo il campo `data` (con il modulo `datetime`).
- **Log degli scarti su file:** invece della lista dei numeri di riga, scrivi un `scarti.txt` con la riga problematica e il motivo.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Questo è, in miniatura, il flusso di data cleaning che in Pandas (Parte 3) farai con pd.read_csv, dropna/fillna per i valori mancanti e groupby("categoria").sum() per le aggregazioni. La pulizia dei dati è il 70–80% del lavoro di un data scientist: averla fatta "a mano" qui ti farà capire cosa automatizza Pandas e perché.

---

## Come eseguire

```bash
python soluzione.py
```

*Nessuna dipendenza esterna: serve solo Python 3.10+.*

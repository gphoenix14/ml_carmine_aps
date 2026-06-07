# Esercizio 1 — Analizzatore di testo

> Voce
> **OBIETTIVO**  
> Costruiremo un programma che, dato un testo, stampa un piccolo rapporto: quanti caratteri e parole contiene, quante vocali, quante parole diverse usa e qual è la parola più ricorrente. È il cuore di strumenti reali come i contatori di parole o l'analisi di leggibilità.

## Cosa costruiamo

Partiamo da un testo (lo scriviamo nel codice; più avanti vedremo come chiederlo all'utente). Il programma finito produrrà un output di questo tipo:

*Output del programma finito*

*Output:*
```text
Caratteri totali: 128
Caratteri senza spazi: 110
Parole: 19
Frasi: 3
Vocali: 44
Parole uniche: 15
Parola piu' frequente: python ( 3 volte )
Top 3: [('python', 3), ('e', 2), ('imparare', 2)]
```

## Analisi: scomponiamo il problema

Prima di scrivere codice, chiediamoci *quali sotto-problemi* dobbiamo risolvere. Ognuno diventerà un passo:

- **Procurarci il testo** e contarne caratteri e parole.
- **Contare le vocali** scorrendo i caratteri.
- **Normalizzare** le parole (minuscole, senza punteggiatura) per poterle confrontare.
- Trovare le **parole uniche** con un *insieme* (`set`).
- Contare le **frequenze** con un *dizionario* (`dict`).
- Individuare la **parola più frequente** e la classifica delle prime tre.

## Costruzione passo per passo

### Passo 1 — Il testo, i caratteri e le parole

In Python un testo è una **stringa** (`str`). La funzione `len()` ne conta i caratteri (spazi e ritorni a capo inclusi). Il metodo `.split()` senza argomenti spezza la stringa sugli spazi e restituisce una **lista** di parole: `len()` su quella lista ci dà il numero di parole. Le **triple virgolette** `"""..."""` permettono di scrivere una stringa su più righe.

```python
testo = """Python e' un linguaggio potente. Python e' anche semplice da imparare.
Imparare Python apre molte porte: dati, web, automazione."""

n_caratteri = len(testo)                                  # tutto incluso
n_senza_spazi = len(testo.replace(" ", "").replace("\n", ""))  # tolgo spazi e a-capo
parole = testo.split()                                    # lista di parole
n_parole = len(parole)
n_frasi = testo.count(".")                                # quante volte appare "."

print("Caratteri totali:", n_caratteri)
print("Caratteri senza spazi:", n_senza_spazi)
print("Parole:", n_parole)
print("Frasi:", n_frasi)
```
*Output:*
```text
Caratteri totali: 128
Caratteri senza spazi: 110
Parole: 19
Frasi: 3
```
Nota la **immutabilità** delle stringhe: `replace` non modifica `testo`, ma restituisce una *nuova* stringa. Per questo possiamo concatenare due `replace` di seguito: il secondo lavora sul risultato del primo. `count(".")` conta le occorrenze del punto, un'approssimazione semplice del numero di frasi.

### Passo 2 — Contare le vocali

Per contare le vocali scorriamo la stringa **un carattere alla volta** con un ciclo `for`. L'operatore `in` verifica se un carattere appartiene all'insieme delle vocali. Sommiamo `1` per ogni carattere che è una vocale.

```python
vocali = "aeiouAEIOU"          # maiuscole e minuscole
n_vocali = 0
for carattere in testo:
    if carattere in vocali:
        n_vocali += 1
print("Vocali:", n_vocali)
```
*Output:*
```text
Vocali: 44
```
> **NOTA**  
> Lo stesso conteggio si scrive in una riga con una comprehension (argomento 1.6): sum(1 for c in testo if c in vocali). Tienila a mente: la riprendiamo nell'Esercizio 3. Per ora la versione con il ciclo esplicito è più trasparente.

### Passo 3 — Normalizzare le parole

Vogliamo che `Python`, `python` e `python.` vengano contate come **la stessa** parola. Servono due ritocchi: portare tutto in **minuscolo** con `.lower()` e togliere la **punteggiatura** ai bordi con `.strip(...)`. Il modulo `string` ci offre `string.punctuation`, cioè l'elenco già pronto dei segni di punteggiatura.

```python
import string

def normalizza(parola):
    """Minuscolo e senza punteggiatura ai bordi: 'Python.' -> 'python'."""
    return parola.strip(string.punctuation).lower()

parole_pulite = [normalizza(p) for p in parole]   # applico a tutte le parole
print(parole_pulite[:6])
```
*Output:*
```text
['python', 'e', 'un', 'linguaggio', 'potente', 'python']
```
`strip(string.punctuation)` rimuove i segni di punteggiatura **solo all'inizio e alla fine** della parola (non in mezzo): così `potente.` diventa `potente` e `e'` diventa `e`. Abbiamo già usato, senza dirlo, una *list comprehension* per costruire `parole_pulite`: la spieghiamo a fondo nell'Esercizio 3.

### Passo 4 — Le parole uniche con un set

Un **insieme** (`set`) è una collezione **senza duplicati**. Convertendo la lista delle parole in un set otteniamo automaticamente solo quelle distinte; `len()` ce ne dà il numero. È il caso d'uso perfetto del set.

```python
parole_uniche = set(parole_pulite)
print("Parole uniche:", len(parole_uniche))
```
*Output:*
```text
Parole uniche: 15
```

### Passo 5 — Le frequenze con un dizionario

Per sapere *quante volte* compare ogni parola usiamo un **dizionario** che associa `parola -> conteggio`. Il metodo `.get(chiave, default)` restituisce il valore se la chiave esiste, altrimenti il default: così possiamo incrementare il conteggio anche la prima volta che incontriamo una parola, senza errori.

```python
frequenze = {}
for p in parole_pulite:
    frequenze[p] = frequenze.get(p, 0) + 1   # se assente parte da 0

print(frequenze["python"], "occorrenze di 'python'")
```
*Output:*
```text
3 occorrenze di 'python'
```
> **NOTA**  
> Questo schema (d[k] = d.get(k, 0) + 1) è così comune che la libreria standard offre una scorciatoia: collections.Counter. La incontreremo nell'Esercizio 4. Impararla "a mano" qui aiuta a capire cosa fa sotto il cofano.

### Passo 6 — La parola più frequente e la Top 3

`max()` può ricevere il parametro `key`, una funzione che dice *secondo quale criterio* confrontare gli elementi. Passando `key=frequenze.get` chiediamo: «restituisci la chiave con il valore più alto». Per la classifica completa usiamo `sorted(...)` ordinando per valore in modo decrescente.

```python
parola_top = max(frequenze, key=frequenze.get)
print("Parola piu' frequente:", parola_top, "(", frequenze[parola_top], "volte )")

# Classifica: trasformo in coppie (parola, conteggio) e ordino per conteggio
top3 = sorted(frequenze.items(), key=lambda kv: kv[1], reverse=True)[:3]
print("Top 3:", top3)
```
*Output:*
```text
Parola piu' frequente: python ( 3 volte )
Top 3: [('python', 3), ('e', 2), ('imparare', 2)]
```
`frequenze.items()` produce le coppie `(parola, conteggio)`; `key=lambda kv: kv[1]` dice di ordinare guardando il **secondo** elemento di ogni coppia (il conteggio); `reverse=True` mette i più grandi davanti; `[:3]` è uno *slice* che tiene i primi tre. Anche `lambda` e `sorted` tornano nell'Esercizio 3.

## Programma completo

Ecco tutti i pezzi assemblati in un unico file, `analizzatore.py`, leggibile dall'alto in basso:

```python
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
```
Abbiamo raccolto la logica in due **funzioni** (`normalizza` e `analizza`): è il primo passo verso codice riutilizzabile (argomento 1.5). Il blocco `if __name__ == "__main__":` contiene il codice che parte solo quando esegui il file direttamente — una convenzione che incontrerai ovunque.

> **ERRORI COMUNI DA EVITARE**  
> Confondere caratteri e parole. len(testo) conta i caratteri; per le parole serve prima .split().  
> Dimenticare la normalizzazione. Senza .lower() e .strip(), Python e python. risultano parole diverse e i conteggi sono sbagliati.  
> Modificare la stringa "sul posto". Le stringhe sono immutabili: testo.replace(...) non cambia testo, restituisce una nuova stringa. Se ti serve il risultato, assegnalo a una variabile.  
> `KeyError` sul dizionario. Scrivere frequenze[p] += 1 su una chiave mai vista solleva errore: usa .get(p, 0) (o Counter).

## Varianti e sfide

- **Input dall'utente.** Sostituisci il testo fisso con `testo = input("Incolla un testo: ")`. Ricorda: `input()` restituisce *sempre* una stringa.
- **Lunghezza media delle parole** (in caratteri), con una sola espressione su `parole_pulite`.
- **Conta le parole "lunghe"** (più di 6 lettere) usando un filtro.
- **Ignora le parole brevissime** (articoli, preposizioni) prima di calcolare la Top 3.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Contare e raggruppare elementi (qui le parole) è esattamente ciò che farai su scala industriale con Pandas (value_counts, groupby) nella Parte 3, e che è alla base della tokenizzazione dei testi negli LLM della Parte 7. Hai appena costruito a mano l'intuizione di entrambe.

---

## Come eseguire

```bash
python soluzione.py
```

*Nessuna dipendenza esterna: serve solo Python 3.10+.*

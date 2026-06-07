# Esercizio 5 — [Avanzato] Il registro dei voti vettorizzato

L'esercizio conclusivo mette insieme quasi tutto: creazione, aggregazioni per asse, boolean masking, ricerca di massimi e ordinamenti, broadcasting per la standardizzazione. È un piccolo “gestionale” analitico che risolve domande reali su una tabella di voti, interamente senza cicli.

> **OBIETTIVO E CONCETTI ALLENATI**  
> Aggregare con axis=0 (per colonna) e axis=1 (per riga) e capire quale asse “sparisce” — sezione 2.3.5.  
> Trovare posizioni con argmax e ordinare con argsort; filtrare righe con .all(axis=1) — sezioni 2.2 e 2.3.  
> Standardizzare per colonna con il broadcasting e localizzare i valori notevoli con np.where — sezioni 2.3.3 e 2.2.6.

## Il problema

Una tabella contiene i voti (scala 0–30) di **6 studenti** in **4 materie**: le righe sono gli studenti, le colonne le materie. Calcola: 1) la media di ogni studente e di ogni materia; 2) lo studente migliore; 3) chi ha la sufficienza (≥ 18) in **tutte** le materie; 4) la classifica degli studenti per media; 5) lo *z-score* per materia e le “eccellenze” (voti con z > 1). Tutto vettorizzato.

## Sviluppo passo per passo

### Passo 1 — I dati e le etichette

Mettiamo i nomi in due array di stringhe (utili per stampare risultati leggibili) e i voti in una matrice `(6, 4)`.

```python
import numpy as np

studenti = np.array(["Anna", "Bruno", "Carla", "Dino", "Elsa", "Fabio"])
materie  = np.array(["Mate", "Ita", "Sto", "Sci"])

voti = np.array([
    [30, 28, 27, 30],
    [18, 20, 16, 22],
    [25, 24, 30, 28],
    [15, 17, 14, 19],
    [28, 30, 29, 27],
    [21, 19, 23, 18],
])
print(voti.shape)
```
*Output:*
```text
(6, 4)
```

### Passo 2 — Le medie, per riga e per colonna

Qui si decide tutto con l'`axis`. **`axis=1`** aggrega lungo le colonne e lascia un valore **per riga**: la media di ogni studente. **`axis=0`** aggrega lungo le righe e lascia un valore **per colonna**: la media di ogni materia. La regola da ripetersi: *l'asse indicato è quello che sparisce dal risultato*.

```python
media_studente = voti.mean(axis=1)   # una media per studente (riga)
media_materia  = voti.mean(axis=0)   # una media per materia (colonna)
print(np.round(media_studente, 2))
print(np.round(media_materia, 2))
```
*Output:*
```text
[28.75 19.   26.75 16.25 28.5  20.25]
[22.83 23.   23.17 24.  ]
```

### Passo 3 — Lo studente migliore

`argmax` non restituisce il valore massimo, ma la sua **posizione**. Applicato alle medie degli studenti, dà l'indice del migliore, che usiamo per pescare nome e voto dagli array.

```python
i_best = media_studente.argmax()
print(studenti[i_best], round(float(media_studente[i_best]), 2))
```
*Output:*
```text
Anna 28.75
```

### Passo 4 — Chi è promosso in tutto

`voti >= 18` produce una matrice di `True`/`False` della stessa forma dei voti. `.all(axis=1)` chiede, **riga per riga**, se *tutti* i valori sono `True`: restituisce un vettore di 6 booleani, uno per studente. Lo usiamo come maschera sull'array dei nomi.

```python
promossi = (voti >= 18).all(axis=1)
print(studenti[promossi])
```
*Output:*
```text
['Anna' 'Carla' 'Elsa' 'Fabio']
```
Bruno è escluso (16 in Storia) e Dino pure (sotto il 18 ovunque tranne che di poco): bastava una sola insufficienza per non comparire. Con `.any(axis=1)` chiederesti invece “almeno una” sufficienza.

### Passo 5 — La classifica

`argsort` restituisce gli **indici** che ordinerebbero l'array in senso **crescente**. Per la classifica dal migliore al peggiore lo invertiamo con `[::-1]`, poi riordiniamo i nomi con quegli indici (fancy indexing).

```python
ordine = np.argsort(media_studente)[::-1]   # crescente -> invertito
print(studenti[ordine])
```
*Output:*
```text
['Anna' 'Elsa' 'Carla' 'Fabio' 'Bruno' 'Dino']
```

### Passo 6 — Z-score per materia ed eccellenze

Lo *z-score* dice quante deviazioni standard un voto dista dalla media **della sua materia**: rende confrontabili materie con difficoltà diverse. La formula `(voti - media_materia) / dev_materia` usa il **broadcasting**: `media` e `dev` hanno forma `(4,)` e si applicano a tutte le 6 righe. `np.where(z > 1)` restituisce le **coordinate** (righe, colonne) dei voti eccellenti, che accoppiamo con `zip` per stamparli.

```python
z = (voti - voti.mean(axis=0)) / voti.std(axis=0)
righe, colonne = np.where(z > 1)
for r, c in zip(righe, colonne):
    print(f"{studenti[r]} in {materie[c]} (z={z[r, c]:.2f})")
```
*Output:*
```text
Anna in Mate (z=1.34)
Anna in Ita (z=1.05)
Anna in Sci (z=1.31)
Carla in Sto (z=1.10)
Elsa in Ita (z=1.47)
```
Qui un ciclo `for` compare, ma solo per *stampare* in modo ordinato un risultato già calcolato in modo vettorizzato: non sta facendo i conti, sta formattando l'output. È un uso legittimo del ciclo.

## Soluzione completa

```python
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
```
> **ATTENZIONE — ERRORI COMUNI**  
> Scambiare gli assi. “Media per studente” è axis=1 (collassa le materie); “media per materia” è axis=0 (collassa gli studenti). È l'errore più comune: ripeti l'asse indicato sparisce.  
> Pensare che `argmax`/`argsort` diano i valori. Restituiscono indici/posizioni: per ottenere i valori devi reindicizzare (studenti[i_best], media[ordine]).  
> `.all()` senza `axis`. Senza l'asse, .all() chiede se tutta la matrice è ≥ 18 (un solo True/False). Per ragionare per studente serve .all(axis=1).  
> Dividere per `std` quando può essere 0. Se una materia avesse tutti voti uguali, la deviazione standard sarebbe 0 e lo z-score darebbe inf/nan. Con dati reali, verifica sempre questo caso limite.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Lo z-score per colonna che hai appena scritto è la standardizzazione che lo StandardScaler di scikit-learn applica alle feature prima di addestrare un modello (Parte 5). E ordinamenti, conteggi e medie per gruppo sono esattamente ciò che farai con groupby in Pandas (Parte 3): qui ne hai visto la meccanica di base.
Riepilogo e autovalutazione

I cinque esercizi, presi insieme, ripercorrono l'intera Parte 2. Ecco la mappa di cosa hai allenato, da usare come ripasso veloce.

> Esercizio

## Checklist: ho davvero capito se...

- ...so spiegare **perché** un'espressione vettorizzata batte un ciclo `for`, e riesco a riscrivere un ciclo in forma vettorizzata.
- ...davanti a un risultato inatteso, la prima cosa che controllo è lo `.shape` (e a volte il `.dtype`).
- ...distinguo una **vista** da una **copia** e so quando mi serve `.copy()`.
- ...combino condizioni con `&`, `|`, `~` ricordando le **parentesi**, e non con `and`/`or`.
- ...so dire, senza esitare, cosa fa `axis=0` e cosa fa `axis=1` su una matrice.
- ...uso `np.newaxis` per allineare le forme e far funzionare il **broadcasting**.

## Sfida bonus (facoltativa)

Se vuoi metterti alla prova combinando tutto: genera con `rng.normal` un dataset di 1000 “clienti” con 3 caratteristiche numeriche, standardizzalo per colonna, poi — riusando la tecnica dell'Esercizio 4 — trova per i primi 5 clienti i 3 clienti più simili (distanza minima) nello spazio standardizzato. È un mini motore di raccomandazioni in poche righe, ed è esattamente l'idea dietro molti sistemi reali.

*Fine degli esercizi della Parte 2. Hai messo in pratica gli array, lo slicing, il masking e il broadcasting: le fondamenta su cui poggia tutto il resto del corso.*

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

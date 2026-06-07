# Esercizio 1 — [Base] La tavola pitagorica

Un esercizio di riscaldamento per prendere confidenza con la creazione degli array, i loro attributi e il primo, sorprendente uso del *broadcasting*: costruire un'intera tabella a partire da un solo vettore, senza scrivere nemmeno un ciclo.

> **OBIETTIVO E CONCETTI ALLENATI**  
> Creare array con np.arange e leggerne gli attributi (ndim, shape, size, dtype) — sezione 2.1.  
> Usare np.newaxis per trasformare un vettore in riga e colonna e generare una tabella per broadcasting (prodotto esterno) — sezione 2.3.  
> Selezionare righe, colonne, diagonale e sotto-blocchi con indicizzazione e slicing — sezione 2.2.

## Il problema

Costruisci la classica **tavola pitagorica 10×10** (la tabella in cui la cella di riga *i* e colonna *j* contiene il prodotto dei due numeri). Devi farlo **senza cicli**, partendo dal vettore dei numeri da 1 a 10. Poi: stampa gli attributi dell'array, estrai la “tabellina del 7”, la diagonale dei quadrati perfetti e il blocco 3×3 in alto a sinistra.

## Sviluppo passo per passo

### Passo 1 — Il vettore dei fattori

Tutto parte da un vettore con i numeri da 1 a 10. `np.arange(1, 11)` li genera: ricorda che l'estremo destro (`11`) è **escluso**, esattamente come in `range`.

```python
import numpy as np

v = np.arange(1, 11)
print(v)
```
*Output:*
```text
[ 1  2  3  4  5  6  7  8  9 10]
```

### Passo 2 — L'anatomia dell'array

Prima di manipolarlo, impara a “interrogare” l'array. Quattro attributi rispondono alle domande fondamentali: quante dimensioni ha, che forma, quanti elementi e di che tipo.

```python
print(v.ndim, v.shape, v.size, v.dtype)
```
*Output:*
```text
1 (10,) 10 int32
```
Traduzione: **1** dimensione (è un vettore), **forma** `(10,)` cioè 10 elementi su un solo asse, **10** elementi in totale, di tipo **`int32`**. Nota la forma `(10,)` con la virgola: è una tupla di un solo elemento, il modo di NumPy per dire “array 1D”.

### Passo 3 — La tabella per broadcasting

Ecco il cuore dell'esercizio. Se trasformo `v` in un **vettore colonna** `(10, 1)` e lo moltiplico per `v` come **vettore riga** `(1, 10)`, il broadcasting espande entrambi a `(10, 10)` e calcola ogni prodotto incrociato: è il *prodotto esterno*. `np.newaxis` è ciò che aggiunge l'asse necessario.

```python
tavola = v[:, np.newaxis] * v[np.newaxis, :]
print(tavola)
```
*Output:*
```text
[[  1   2   3   4   5   6   7   8   9  10]
 [  2   4   6   8  10  12  14  16  18  20]
 [  3   6   9  12  15  18  21  24  27  30]
 [  4   8  12  16  20  24  28  32  36  40]
 [  5  10  15  20  25  30  35  40  45  50]
 [  6  12  18  24  30  36  42  48  54  60]
 [  7  14  21  28  35  42  49  56  63  70]
 [  8  16  24  32  40  48  56  64  72  80]
 [  9  18  27  36  45  54  63  72  81  90]
 [ 10  20  30  40  50  60  70  80  90 100]]
```

### Passo 4 — Verificare la forma

Una sana abitudine: dopo un'operazione di broadcasting, controlla sempre la forma del risultato. Conferma che la nostra intuizione “10×10” sia corretta.

```python
print(tavola.shape)
```
*Output:*
```text
(10, 10)
```

### Passo 5 — Tabellina del 7 e diagonale

Ora che la tabella esiste, selezionarne parti è puro slicing. La **riga di indice 6** è la tabellina del 7 (gli indici partono da 0, quindi il “7” è in posizione 6). La **diagonale** — gli elementi dove riga e colonna coincidono — contiene i quadrati perfetti, e `np.diag` la estrae in un colpo.

```python
print(tavola[6])         # riga di indice 6 -> tabellina del 7
print(np.diag(tavola))   # diagonale -> quadrati perfetti
```
*Output:*
```text
[ 7 14 21 28 35 42 49 56 63 70]
[  1   4   9  16  25  36  49  64  81 100]
```

### Passo 6 — Un sotto-blocco

Lo slicing su due assi, separati dalla virgola, ritaglia rettangoli qualsiasi. Le prime tre righe e le prime tre colonne danno l'angolo in alto a sinistra.

```python
print(tavola[:3, :3])
```
*Output:*
```text
[[1 2 3]
 [2 4 6]
 [3 6 9]]
```

## Soluzione completa

```python
import numpy as np

v = np.arange(1, 11)                         # fattori 1..10
print(v.ndim, v.shape, v.size, v.dtype)      # 1 (10,) 10 int32

# Tavola pitagorica per broadcasting (prodotto esterno), senza cicli
tavola = v[:, np.newaxis] * v[np.newaxis, :]
print(tavola.shape)                          # (10, 10)

print(tavola[6])          # tabellina del 7 (riga di indice 6)
print(np.diag(tavola))    # diagonale = quadrati perfetti
print(tavola[:3, :3])     # blocco 3x3 in alto a sinistra
```
> **ATTENZIONE — ERRORI COMUNI**  
> Dimenticare `np.newaxis`. Scrivere v * v darebbe [1, 4, 9, ...] (prodotto elemento per elemento, forma (10,)), non la tabella. Servono due forme diverse — (10, 1) e (1, 10) — perché il broadcasting le incroci.  
> Confondere riga e colonna. v[:, np.newaxis] è la colonna (10, 1); v[np.newaxis, :] è la riga (1, 10). Invertirle qui non cambia il risultato (il prodotto è simmetrico), ma in generale sì: tieni a mente quale asse stai aggiungendo.  
> Indici che partono da 1. La tabellina del 7 è tavola[6], non tavola[7]: in Python si conta da 0.
> **VARIANTI ED ESTENSIONI**  
> Prova a costruire una tabella delle somme invece che dei prodotti: ti basta cambiare * in +. Oppure genera la tabella 20×20 cambiando un solo numero. Infine, ottieni la diagonale anche con lo slicing puro tavola[np.arange(10), np.arange(10)] (fancy indexing) e verifica che coincida con np.diag.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

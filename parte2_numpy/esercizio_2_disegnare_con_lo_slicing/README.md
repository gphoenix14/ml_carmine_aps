# Esercizio 2 — [Intermedio] Disegnare con lo slicing

Lo slicing non serve solo a *leggere* porzioni di array: con l'assegnazione “a passo” puoi anche *scriverle*, disegnando motivi regolari senza cicli. Questo esercizio è anche l'occasione per capire fino in fondo la differenza tra **vista** e **copia**, una delle prime fonti di bug per chi inizia.

> **OBIETTIVO E CONCETTI ALLENATI**  
> Creare array di zeri con np.zeros e una forma 2D — sezione 2.1.  
> Usare lo slicing con passo (inizio:fine:passo) su due assi per assegnare valori a celle alterne — sezione 2.2.  
> Estrarre e ribaltare righe/colonne; capire che uno slice è una view e quando serve .copy() — sezione 2.2.3.

## Il problema

1) Crea una matrice 8×8 di interi e riempila a **scacchiera** (0 e 1 alternati) usando solo lo slicing, senza cicli. 2) Costruisci una **cornice** 6×6: il bordo a 1 e l'interno a 0. 3) Ottieni la matrice **ribaltata** verticalmente. 4) Dimostra, con un esempio, la differenza tra modificare una **vista** e una **copia** di una riga.

## Sviluppo passo per passo

### Passo 1 — La tela

Partiamo da una matrice 8×8 di zeri. Il parametro `dtype=int` la rende di interi (di default `np.zeros` produce `float64`).

```python
import numpy as np

board = np.zeros((8, 8), dtype=int)
```

### Passo 2 — La scacchiera con due slice

Il motivo a scacchiera si ottiene mettendo a 1 due insiemi di celle. `board[::2, 1::2]` seleziona le **righe pari** (`::2` = da 0 a passo 2) e, di queste, le **colonne dispari** (`1::2` = da 1 a passo 2). La seconda riga di codice copre l'altra metà. Assegnando `1` a quelle selezioni, disegniamo l'intero motivo in due righe.

```python
board[::2, 1::2] = 1     # righe pari,   colonne dispari
board[1::2, ::2] = 1     # righe dispari, colonne pari
print(board)
```
*Output:*
```text
[[0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]]
```

### Passo 3 — La cornice

Per il bordo lavoriamo su righe e colonne “estreme”. `frame[0, :]` è la prima riga, `frame[-1, :]` l'ultima; `frame[:, 0]` e `frame[:, -1]` le colonne estreme. L'assegnazione concatenata mette a 1 entrambe in un colpo.

```python
frame = np.zeros((6, 6), dtype=int)
frame[0, :] = frame[-1, :] = 1     # prima e ultima riga
frame[:, 0] = frame[:, -1] = 1     # prima e ultima colonna
print(frame)
```
*Output:*
```text
[[1 1 1 1 1 1]
 [1 0 0 0 0 1]
 [1 0 0 0 0 1]
 [1 0 0 0 0 1]
 [1 0 0 0 0 1]
 [1 1 1 1 1 1]]
```

### Passo 4 — Ribaltare con passo negativo

Uno **slice con passo -1** scorre l'asse al contrario. `board[::-1]` inverte l'ordine delle righe (specchio verticale); `board[:, ::-1]` invertirebbe le colonne (specchio orizzontale). Nessun dato viene copiato: è solo un altro modo di “leggere” lo stesso blocco.

```python
print(board[::-1])       # righe in ordine inverso (specchio verticale)
```
*Output:*
```text
[[1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]]
```

### Passo 5 — Vista contro copia

Ed eccoci al punto delicato. `board[0]` non è una nuova riga indipendente: è una **vista** sulla prima riga dell'originale. Modificarla modifica `board`. Se invece vuoi una riga separata da poter alterare senza effetti collaterali, devi chiedere esplicitamente `.copy()`.

```python
riga = board[0]          # VISTA della prima riga
riga[:] = 9              # modifico la vista...
print(board[0])          # ...e la prima riga dell'originale e' cambiata!

board2 = np.zeros((8, 8), dtype=int)
riga_c = board2[0].copy()    # COPIA indipendente
riga_c[:] = 9
print(board2[0])             # invariata: tutti 0
```
*Output:*
```text
[9 9 9 9 9 9 9 9]
[0 0 0 0 0 0 0 0]
```
Il primo `print` mostra `9` ovunque: la modifica alla vista si è propagata a `board`. Il secondo mostra ancora `0`: la copia ha protetto `board2`. Tieni a mente che lo slicing di base restituisce viste, mentre boolean masking e fancy indexing restituiscono copie.

## Soluzione completa

```python
import numpy as np

# 1) Scacchiera 8x8
board = np.zeros((8, 8), dtype=int)
board[::2, 1::2] = 1
board[1::2, ::2] = 1

# 2) Cornice 6x6
frame = np.zeros((6, 6), dtype=int)
frame[0, :] = frame[-1, :] = 1
frame[:, 0] = frame[:, -1] = 1

# 3) Ribaltamenti (sono viste, non copie)
capovolta  = board[::-1]      # specchio verticale
specchiata = board[:, ::-1]   # specchio orizzontale

# 4) Vista vs copia
riga = board[0]; riga[:] = 9          # cambia anche board
riga_c = board[0].copy(); riga_c[:] = 7   # board NON cambia
```
> **ATTENZIONE — ERRORI COMUNI**  
> Credere che `board[0]` sia indipendente. È la trappola numero uno: è una vista. Se ti serve modificarla senza toccare l'originale, usa .copy().  
> Sbagliare il passo dello slice. 1::2 parte da 1; ::2 parte da 0. Invertirli sposta la scacchiera di una cella (parte da una casella diversa).  
> Usare `=` al posto di `[:] =` sulla vista. riga = 9 ribattezza la variabile riga e non tocca l'array; riga[:] = 9 scrive dentro l'array. Per modificare i dati serve la seconda forma.
> **VARIANTI ED ESTENSIONI**  
> Genera un motivo a righe (intere righe alterne a 1) con board[::2] = 1, oppure a colonne con board[:, ::2] = 1. Prova una cornice “spessa” due celle. Per capire davvero le viste, usa np.shares_memory(board, board[::-1]): scoprirai che anche il ribaltamento condivide la memoria con l'originale.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

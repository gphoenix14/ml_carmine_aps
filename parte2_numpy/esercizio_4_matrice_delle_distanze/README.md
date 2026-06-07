# Esercizio 4 — [Avanzato] La matrice delle distanze

Questo esercizio mostra la vera potenza del broadcasting: calcolare la distanza tra **ogni coppia** di punti — un'operazione che “istintivamente” richiederebbe due cicli annidati — con due sole righe vettorizzate. È un mattone che ricorre in moltissimi algoritmi di Machine Learning (k-NN, clustering).

> **OBIETTIVO E CONCETTI ALLENATI**  
> Aggiungere assi con np.newaxis per far incontrare due insiemi di punti via broadcasting su 3 dimensioni — sezione 2.3.  
> Usare le aggregazioni con `axis` per sommare lungo l'asse giusto — sezione 2.3.5.  
> Verificare un risultato vettorizzato confrontandolo con la versione “a cicli” tramite np.allclose, e usare argmin per trovare il vicino più vicino.

## Il problema

Dati 5 punti nel piano (coordinate *x*, *y*), calcola la **matrice delle distanze** `D` 5×5, dove `D[i, j]` è la distanza euclidea tra il punto *i* e il punto *j*. Costruiscila per broadcasting (senza cicli), verifica che coincida con una versione a doppio ciclo, e infine determina, per ciascun punto, qual è il suo **vicino più vicino**.

## Sviluppo passo per passo

### Passo 1 — I punti

Disponiamo i 5 punti in una matrice `P` di forma `(5, 2)`: 5 righe (i punti), 2 colonne (le coordinate). Sono scelti in modo che molte distanze risultino “tonde” (triangoli 3-4-5) e facili da verificare a mano.

```python
import numpy as np

P = np.array([
    [0.0, 0.0],
    [3.0, 0.0],
    [0.0, 4.0],
    [3.0, 4.0],
    [6.0, 8.0],
])
print(P.shape)
```
*Output:*
```text
(5, 2)
```

### Passo 2 — Tutte le differenze, per broadcasting

Il trucco è confrontare `P` con se stesso lungo due assi diversi. `P[:, np.newaxis, :]` ha forma `(5, 1, 2)`: “ogni punto contro una dimensione vuota”. `P[np.newaxis, :, :]` ha forma `(1, 5, 2)`: “una dimensione vuota contro ogni punto”. Sottraendoli, il broadcasting li espande entrambi a `(5, 5, 2)`: per ogni coppia *(i, j)* otteniamo il vettore differenza delle due coordinate.

```python
diff = P[:, np.newaxis, :] - P[np.newaxis, :, :]
print(diff.shape)
```
*Output:*
```text
(5, 5, 2)
```

### Passo 3 — Dalla differenza alla distanza

La distanza euclidea è la radice della somma dei quadrati delle differenze di coordinata. Eleviamo al quadrato (element-wise), sommiamo **sull'ultimo asse** (`axis=2`, quello delle 2 coordinate, che così “sparisce”) e prendiamo la radice. Restano le distanze in forma `(5, 5)`.

```python
D = np.sqrt((diff ** 2).sum(axis=2))
print(np.round(D, 2))
```
*Output:*
```text
[[ 0.    3.    4.    5.   10.  ]
 [ 3.    0.    5.    4.    8.54]
 [ 4.    5.    0.    3.    7.21]
 [ 5.    4.    3.    0.    5.  ]
 [10.    8.54  7.21  5.    0.  ]]
```
Leggi la matrice: la diagonale è tutta `0` (ogni punto dista 0 da sé stesso) ed è **simmetrica** (la distanza da *i* a *j* è uguale a quella da *j* a *i*). Il punto 0 e il punto 1 distano `3`; il punto 0 e il punto 3 distano `5` (il classico triangolo 3-4-5): tutto torna.

### Passo 4 — La verifica con i cicli

Come essere certi che la versione vettorizzata sia corretta? La si confronta con un'implementazione “ingenua” a doppio ciclo, di cui ci fidiamo perché traduce letteralmente la definizione. `np.allclose` confronta due array a meno di minimi errori di arrotondamento (confrontare i `float` con `==` è rischioso).

```python
n = P.shape[0]
D_loop = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        D_loop[i, j] = np.sqrt(((P[i] - P[j]) ** 2).sum())

print(np.allclose(D, D_loop))
```
*Output:*
```text
True
```
`True`: i due metodi danno lo stesso risultato. Questo è l'unico punto del fascicolo in cui scriviamo dei cicli, e lo facciamo solo per *validare* la versione vettorizzata. Su pochi punti la differenza di velocità è invisibile, ma su migliaia di punti la versione broadcasting è enormemente più rapida.

### Passo 5 — Il vicino più vicino

Per ogni punto vogliamo l'indice del punto più vicino, **escluso sé stesso** (altrimenti vincerebbe sempre la distanza 0 sulla diagonale). Il modo pulito: copiare `D`, mettere `+infinito` sulla diagonale, e prendere `argmin` lungo `axis=1` (il minimo di ogni riga). Usiamo `.copy()` per non sfregiare la matrice originale.

```python
D_no_self = D.copy()
np.fill_diagonal(D_no_self, np.inf)   # la distanza da se' non deve vincere
vicino = D_no_self.argmin(axis=1)
print(vicino)
```
*Output:*
```text
[1 0 3 2 3]
```
Lettura: il vicino più vicino del punto 0 è il punto 1; del punto 1 è il punto 0; del punto 2 è il 3; del 3 è il 2; del 4 è il 3. Coerente con la matrice del Passo 3.

## Soluzione completa

```python
import numpy as np

P = np.array([[0., 0.], [3., 0.], [0., 4.], [3., 4.], [6., 8.]])

# Matrice delle distanze in due righe, per broadcasting
diff = P[:, np.newaxis, :] - P[np.newaxis, :, :]   # (5, 5, 2)
D = np.sqrt((diff ** 2).sum(axis=2))               # (5, 5)

# Vicino piu' vicino di ciascun punto (escludendo se stesso)
D_no_self = D.copy()
np.fill_diagonal(D_no_self, np.inf)
vicino = D_no_self.argmin(axis=1)                  # [1 0 3 2 3]
```
> **ATTENZIONE — ERRORI COMUNI**  
> Sommare sull'asse sbagliato. Le coordinate stanno sull'ultimo asse: deve essere sum(axis=2) (equivalente: sum(axis=-1)). Con axis=0 o axis=1 otterresti numeri privi di senso.  
> Aggiungere gli assi in modo errato. Servono (5, 1, 2) e (1, 5, 2). Se metti np.newaxis nella stessa posizione su entrambi, non ottieni tutte le coppie.  
> Dimenticare di neutralizzare la diagonale. Senza fill_diagonal(..., np.inf), argmin restituirebbe sempre il punto stesso (distanza 0). E ricorda .copy(): fill_diagonal modifica sul posto.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Questa “matrice delle distanze” è il cuore di algoritmi che incontrerai nella Parte 5: il k-Nearest Neighbors classifica un punto guardando i vicini più prossimi, e il clustering raggruppa per vicinanza. Averla costruita a mano con il broadcasting ti farà capire cosa fanno, sotto, quegli algoritmi.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

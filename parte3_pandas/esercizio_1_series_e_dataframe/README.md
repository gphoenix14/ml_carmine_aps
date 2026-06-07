# Esercizio 1 — [Base] Series e DataFrame: dal CSV all'ispezione

Il primo passo con qualunque dataset è *capire che cosa hai tra le mani*. In questo esercizio costruisci le due strutture fondamentali di Pandas — la **Series** e il **DataFrame** — le salvi su file, le ricarichi e le ispezioni con i metodi che userai all'inizio di ogni singola analisi della tua vita da data scientist.

> **OBIETTIVO DELL'ESERCIZIO**  
> Distinguere una Series (una colonna etichettata) da un DataFrame (una tabella).  
> Creare un DataFrame da un dizionario, salvarlo in CSV e ricaricarlo con read_csv.  
> Ispezionare un dataset con head, shape, columns, dtypes, info e describe.  
> Selezionare una o più colonne, capendo quando ottieni una Series e quando un DataFrame.

## Concetti Pandas in gioco

- Sezione **3.1** della teoria: il modello dati di Pandas.
- `pd.Series`, `pd.DataFrame`, `to_csv`, `read_csv`.
- Metodi di ispezione: `head`, `tail`, `shape`, `columns`, `dtypes`, `info`, `describe`.

## I dati di partenza

Immagina il registro di una piccola classe: per cinque studenti abbiamo nome, età, voto d'esame e città. Sono dati piccoli apposta, così puoi controllare a occhio ogni risultato.

## Passo 1 — La Series: una colonna etichettata

Partiamo dal mattone più semplice. Una **Series** è un array unidimensionale in cui *ogni valore ha un'etichetta* (l'indice). È, in pratica, una singola colonna. Creiamone una con i voti, usando i nomi come indice.

```python
import pandas as pd

voti = pd.Series([28, 30, 24, 27],
                 index=["Anna", "Bruno", "Carla", "Dario"],
                 name="voto")
print(voti)
```
*Output:*
```text
Anna     28
Bruno    30
Carla    24
Dario    27
Name: voto, dtype: int64
```
Nota tre cose nell'output: a sinistra c'è l'**indice** (i nomi), a destra i **valori**; in fondo compaiono il **nome** della Series (`voto`) e il suo **tipo** (`int64`). L'etichetta è ciò che distingue una Series da un semplice array NumPy: possiamo accedere ai dati *per nome*, non solo per posizione.

```python
print(voti["Bruno"])   # accesso per ETICHETTA
print(voti.iloc[0])    # accesso per POSIZIONE (la prima)
print(voti.mean())     # un'aggregazione: la media
```
*Output:*
```text
30
28
27.25
```

## Passo 2 — Dal dizionario al DataFrame

Un **DataFrame** è un insieme di Series che condividono lo stesso indice di riga: una tabella. Il modo più diretto per crearne uno è da un **dizionario**, dove ogni chiave diventa il nome di una colonna e ogni valore è la lista dei dati di quella colonna.

```python
dati = {
    "nome":  ["Anna", "Bruno", "Carla", "Dario", "Elena"],
    "eta":   [20, 22, 21, 23, 20],
    "voto":  [28, 30, 24, 27, 30],
    "citta": ["Napoli", "Roma", "Napoli", "Milano", "Roma"],
}
df = pd.DataFrame(dati)
print(df)
```
*Output:*
```text
    nome  eta  voto   citta
0   Anna   20    28  Napoli
1  Bruno   22    30    Roma
2  Carla   21    24  Napoli
3  Dario   23    27  Milano
4  Elena   20    30    Roma
```
A sinistra Pandas ha creato in automatico un **indice numerico** (0–4): è l'indice di riga di default. In alto i nomi delle colonne. Ogni colonna può avere un tipo diverso (qui testo e interi): è proprio questo che rende il DataFrame un *foglio di calcolo programmabile*.

## Passo 3 — Salvare i dati su CSV

Il **CSV** (valori separati da virgola) è lo standard de facto per i dati tabellari. Salviamo il DataFrame su disco. L'opzione `index=False` evita di scrivere anche la colonna dell'indice numerico, che qui non porta informazione.

```python
df.to_csv("studenti.csv", index=False)
```
> **NOTA**  
> Se ometti index=False, nel file compare una prima colonna senza nome con i numeri 0,1,2…: ricaricandolo ti ritroveresti una colonna spuria chiamata Unnamed: 0. È l'errore da principiante numero uno con i CSV.

## Passo 4 — Ricaricare con read_csv

Nella vita reale i dati arrivano già come file. La funzione `read_csv` legge il CSV e restituisce un DataFrame. Con `head(n)` guardiamo solo le **prime n righe**: indispensabile quando il file ha migliaia di righe e non vuoi stamparle tutte.

```python
df = pd.read_csv("studenti.csv")
print(df.head(3))
```
*Output:*
```text
    nome  eta  voto   citta
0   Anna   20    28  Napoli
1  Bruno   22    30    Roma
2  Carla   21    24  Napoli
```

## Passo 5 — Ispezionare il dataset

Prima di analizzare, *guarda i dati*. Quattro comandi rispondono alle domande essenziali: quanto è grande, come si chiamano le colonne, di che tipo sono, mancano dei valori?

```python
print(df.shape)            # (righe, colonne)
print(list(df.columns))    # nomi delle colonne
print(df.dtypes)           # tipo di ciascuna colonna
```
*Output:*
```text
(5, 4)
['nome', 'eta', 'voto', 'citta']
nome     object
eta       int64
voto      int64
citta    object
dtype: object
```
Il tipo `object` indica testo (stringhe); `int64` sono numeri interi. Conoscere i tipi è cruciale: molte operazioni dipendono dal `dtype` della colonna, e un numero letto per sbaglio come testo è una fonte classica di bug (lo vedremo nell'Esercizio 3).

Il metodo `info()` riassume tutto in un colpo solo — numero di righe, colonne, valori non nulli e tipi — ed è il primo che si lancia su un dataset nuovo:

```python
df.info()
```
*Output:*
```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 5 entries, 0 to 4
Data columns (total 4 columns):
 #   Column  Non-Null Count  Dtype
---  ------  --------------  -----
 0   nome    5 non-null      object
 1   eta     5 non-null      int64
 2   voto    5 non-null      int64
 3   citta   5 non-null      object
dtypes: int64(2), object(2)
memory usage: 292.0+ bytes
```
La colonna **Non-Null Count** è preziosa: «5 non-null» su 5 righe significa nessun valore mancante. Quando qui vedrai un numero più basso del totale, saprai subito che quella colonna ha dei buchi da gestire.

Infine `describe()` calcola le statistiche descrittive delle sole colonne numeriche: conteggio, media, deviazione standard, minimo, quartili e massimo.

```python
print(df.describe())
```
*Output:*
```text
            eta      voto
count   5.00000   5.00000
mean   21.20000  27.80000
std     1.30384   2.48998
min    20.00000  24.00000
25%    20.00000  27.00000
50%    21.00000  28.00000
75%    22.00000  30.00000
max    23.00000  30.00000
```
In quattro righe di output hai già un identikit del dataset: la media dei voti è 27.8, il minimo 24, il massimo 30. La riga `50%` è la **mediana**. Le colonne di testo (`nome`, `citta`) sono escluse perché su di esse media e deviazione standard non avrebbero senso.

## Passo 6 — Selezionare le colonne: Series o DataFrame?

Per estrarre una colonna si usa la sintassi a parentesi quadre. Attenzione a una differenza che confonde tutti i principianti: una **stringa** restituisce una *Series*, una **lista di stringhe** restituisce un *DataFrame* (anche se contiene una sola colonna).

```python
print(df["voto"])            # stringa  -> Series (una colonna)
```
*Output:*
```text
0    28
1    30
2    24
3    27
4    30
Name: voto, dtype: int64
```
```python
print(df[["nome", "voto"]])  # lista    -> DataFrame (più colonne)
```
*Output:*
```text
    nome  voto
0   Anna    28
1  Bruno    30
2  Carla    24
3  Dario    27
4  Elena    30
```
La distinzione non è pedanteria: una *Series* ha metodi e una forma diversi da un *DataFrame*. Molti messaggi d'errore incomprensibili nascono dall'aver passato una Series dove serviva un DataFrame o viceversa. Regola mnemonica: **doppie parentesi quadre = tabella**.

## Errori comuni

> **ATTENZIONE**  
> Dimenticare `index=False` in `to_csv` genera, alla rilettura, una colonna fantasma Unnamed: 0.  
> Confondere `df["voto"]` con `df[["voto"]]`: la prima è una Series, la seconda un DataFrame.  
> Separatori e decimali diversi. Molti CSV italiani usano ; come separatore e la virgola come decimale: in quel caso serve pd.read_csv("file.csv", sep=";", decimal=","). Se le colonne risultano tutte schiacciate in una sola, è quasi sempre questo il motivo.

## Mettiti alla prova

> **METTITI ALLA PROVA**  
> 1. Ricarica studenti.csv e stampa le ultime due righe con tail(2).  
> 2. Aggiungi una colonna promosso che valga True quando voto >= 27 (suggerimento: df["promosso"] = df["voto"] >= 27).  
> 3. Calcola il voto medio per città (anticipazione dell'Esercizio 4): df.groupby("citta")["voto"].mean().

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

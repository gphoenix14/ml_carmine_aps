# Esercizio 4 — [Intermedio] Aggregazioni con groupby

Quando i dati sono puliti arrivano le **domande di business**: «quanto fattura ogni regione?», «qual è l'ordine medio per categoria?». La risposta passa quasi sempre da `groupby` e dal pattern **split-apply-combine**: si *divide* il dataset in gruppi, si *applica* una funzione a ciascuno, si *ricombinano* i risultati in una tabella. È lo stesso concetto del `GROUP BY` di SQL, qui più flessibile.

> **OBIETTIVO DELL'ESERCIZIO**  
> Raggruppare per una o più colonne con groupby.  
> Applicare una o più aggregazioni insieme con agg.  
> Dare nomi parlanti ai risultati con le named aggregation e ordinarli.  
> Conoscere pivot_table e la differenza tra aggregate e transform.

## Concetti Pandas in gioco

- Sezione **3.4** della teoria: aggregazioni con groupby.
- `groupby`, `agg`, `sort_values`, `pivot_table`, `transform`.

## I dati di partenza

Otto ordini, ciascuno con la regione, la categoria di prodotto, il totale in euro e il numero di pezzi. È volutamente piccolo così puoi verificare a mano le somme dei gruppi.

```python
import pandas as pd

ordini = pd.DataFrame({
    "regione":   ["Sud", "Nord", "Nord", "Sud", "Centro", "Nord", "Sud", "Centro"],
    "categoria": ["A", "B", "A", "A", "B", "B", "B", "A"],
    "totale":    [120, 300, 250, 90, 180, 220, 130, 160],
    "pezzi":     [2, 5, 3, 1, 4, 3, 2, 2],
})
print(ordini)
```
*Output:*
```text
  regione categoria  totale  pezzi
0     Sud         A     120      2
1    Nord         B     300      5
2    Nord         A     250      3
3     Sud         A      90      1
4  Centro         B     180      4
5    Nord         B     220      3
6     Sud         B     130      2
7  Centro         A     160      2
```

## Passo 1 — Il groupby più semplice

Cominciamo dalla domanda «quanto fattura ogni regione?». Si raggruppa per `regione`, si sceglie la colonna `totale` e si applica la somma. Il risultato è una Series indicizzata per regione.

```python
print(ordini.groupby("regione")["totale"].sum())
```
*Output:*
```text
regione
Centro    340
Nord      770
Sud       340
Name: totale, dtype: int64
```
Leggiamo i tre passi *split-apply-combine* nel codice: `groupby("regione")` divide (split), `["totale"]` sceglie su cosa lavorare, `.sum()` applica (apply) e Pandas ricombina (combine) in una tabella indicizzata per regione. Le regioni in output sono ordinate alfabeticamente: è il comportamento di default.

## Passo 2 — Più aggregazioni in un colpo solo

Spesso vuoi più statistiche per gruppo. Il metodo `agg` accetta una *lista* di funzioni e le calcola tutte insieme, restituendo un DataFrame con una colonna per funzione.

```python
print(ordini.groupby("regione")["totale"].agg(["sum", "mean", "count"]))
```
*Output:*
```text
         sum        mean  count
regione
Centro   340  170.000000      2
Nord     770  256.666667      3
Sud      340  113.333333      3
```
In una riga ottieni fatturato totale, ordine medio e numero di ordini per ogni regione. `count` conta le righe del gruppo: utile per capire se una media è affidabile (una media su 2 ordini pesa meno di una su 200).

## Passo 3 — Risultati con nomi parlanti: named aggregation

Le colonne `sum`/`mean` sono poco descrittive e, se aggreghi colonne diverse, diventano ambigue. Le **named aggregation** risolvono: per ogni colonna di output indichi *nome di output = (colonna di partenza, funzione)*. Ne approfittiamo per ordinare il risultato dal fatturato più alto.

```python
ris = ordini.groupby("regione").agg(
    fatturato=("totale", "sum"),
    ordine_medio=("totale", "mean"),
    pezzi_tot=("pezzi", "sum"),
).sort_values("fatturato", ascending=False)
print(ris)
```
*Output:*
```text
         fatturato  ordine_medio  pezzi_tot
regione
Nord           770    256.666667         11
Centro         340    170.000000          6
Sud            340    113.333333          5
```
Ora le colonne hanno nomi sensati e puoi aggregare colonne diverse con funzioni diverse nella stessa chiamata. `sort_values("fatturato", ascending=False)` mette in cima il gruppo più importante: il Nord guida con 770 euro. È la forma che useresti in un report.

## Passo 4 — Raggruppare per più colonne

Puoi passare una *lista* di colonne a `groupby` per incrociare due dimensioni, per esempio regione **e** categoria. Il risultato ha un indice «a due livelli» (un MultiIndex).

```python
print(ordini.groupby(["regione", "categoria"])["totale"].sum())
```
*Output:*
```text
regione  categoria
Centro   A            160
         B            180
Nord     A            250
         B            520
Sud      A            210
         B            130
Name: totale, dtype: int64
```
Si legge a livelli: dentro `Nord`, la categoria `B` ha fatturato 520 e la `A` 250. È un'analisi a due dimensioni in una sola istruzione.

## Passo 5 — La stessa cosa come tabella: pivot_table

Quando incroci due dimensioni, spesso una **tabella a doppia entrata** è più leggibile dell'elenco a livelli. `pivot_table` mette una dimensione sulle righe e l'altra sulle colonne. `fill_value=0` riempie le combinazioni assenti.

```python
print(pd.pivot_table(ordini, values="totale", index="regione",
                     columns="categoria", aggfunc="sum", fill_value=0))
```
*Output:*
```text
categoria    A    B
regione
Centro     160  180
Nord       250  520
Sud        210  130
```
Stessi numeri del passo precedente, ma disposti come una matrice regione × categoria: il formato ideale per un colpo d'occhio o per un grafico a barre raggruppate (Parte 4). `pivot_table` è semplicemente un `groupby` su due dimensioni «aperto» in tabella.

## Passo 6 — aggregate contro transform

`agg` *riduce* ogni gruppo a una riga. A volte invece vuoi riportare il risultato del gruppo *accanto a ogni riga originale*, per esempio per calcolare quanto pesa ciascun ordine sul totale della sua regione. È ciò che fa `transform`: restituisce una Series **della stessa lunghezza** dell'originale.

```python
o2 = ordini.copy()
o2["tot_regione"] = o2.groupby("regione")["totale"].transform("sum")
o2["quota_%"] = (o2["totale"] / o2["tot_regione"] * 100).round(1)
print(o2)
```
*Output:*
```text
  regione categoria  totale  pezzi  tot_regione  quota_%
0     Sud         A     120      2          340     35.3
1    Nord         B     300      5          770     39.0
2    Nord         A     250      3          770     32.5
3     Sud         A      90      1          340     26.5
4  Centro         B     180      4          340     52.9
5    Nord         B     220      3          770     28.6
6     Sud         B     130      2          340     38.2
7  Centro         A     160      2          340     47.1
```
Ogni ordine ora porta accanto il totale della sua regione e la propria quota percentuale. La differenza chiave: `sum()` (aggregate) avrebbe dato 3 righe (una per regione); `transform("sum")` ne dà 8, *riallineando* a ogni riga il valore del suo gruppo. È lo strumento giusto per creare feature «relative al gruppo», frequentissime nel Machine Learning.

## Errori comuni

> **ATTENZIONE**  
> Aspettarsi un DataFrame quando si ottiene una Series: groupby(c)["x"].sum() torna una Series; per un DataFrame usa agg([...]) o reset_index().  
> Confondere `transform` e `aggregate`: il primo conserva la lunghezza originale, il secondo la riduce a una riga per gruppo.  
> Dimenticare di ordinare il risultato: per un report quasi sempre serve sort_values.  
> Valori `NaN` nelle chiavi di raggruppamento vengono esclusi di default: se non te lo aspetti, mancano dei dati nel totale.

## Mettiti alla prova

> **METTITI ALLA PROVA**  
> 1. Calcola il numero di pezzi medi per categoria (groupby("categoria")["pezzi"].mean()).  
> 2. Trova, per ogni regione, l'ordine singolo più alto usando agg con la funzione "max".  
> 3. Costruisci una pivot_table che mostri il numero di ordini (non la somma) per regione e categoria: cambia solo aggfunc="count".

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

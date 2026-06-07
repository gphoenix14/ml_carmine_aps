# Esercizio 2 — [Base] Selezione e filtraggio: loc, iloc e maschere

Saper *isolare le righe e le colonne che ti interessano* è l'operazione più frequente in assoluto nell'analisi dei dati: è l'equivalente della clausola `WHERE` di SQL. In questo esercizio padroneggi i due selettori di Pandas — `loc` (per etichetta) e `iloc` (per posizione) — e il **boolean indexing**, cioè il filtraggio con condizioni.

> **OBIETTIVO DELL'ESERCIZIO**  
> Selezionare righe e colonne per posizione con iloc e per etichetta con loc.  
> Filtrare le righe con una maschera booleana (una condizione vero/falso).  
> Combinare più condizioni con gli operatori & e |, usando correttamente le parentesi.  
> Usare isin, query e l'assegnazione condizionata con loc.

## Concetti Pandas in gioco

- Sezione **3.2** della teoria: selezione e filtraggio.
- `iloc` (posizione), `loc` (etichetta), `set_index`.
- Boolean indexing, operatori `&` / `|` / `~`, `isin`, `query`.

## I dati di partenza

Lavoriamo sul listino vendite di un negozio di informatica: sei prodotti, ciascuno con categoria, prezzo, quantità venduta e regione. Calcoliamo subito una colonna derivata `totale` (`prezzo` × `quantita`), così avremo qualcosa da filtrare.

```python
import pandas as pd

vendite = pd.DataFrame({
    "prodotto":  ["Mouse", "Tastiera", "Monitor", "Cuffie", "Webcam", "SSD"],
    "categoria": ["Accessori", "Accessori", "Video", "Audio", "Video", "Storage"],
    "prezzo":    [15.0, 45.0, 220.0, 80.0, 60.0, 95.0],
    "quantita":  [40, 25, 8, 18, 12, 30],
    "regione":   ["Sud", "Nord", "Nord", "Sud", "Centro", "Nord"],
})
vendite["totale"] = vendite["prezzo"] * vendite["quantita"]
print(vendite)
```
*Output:*
```text
   prodotto  categoria  prezzo  quantita regione  totale
0     Mouse  Accessori    15.0        40     Sud   600.0
1  Tastiera  Accessori    45.0        25    Nord  1125.0
2   Monitor      Video   220.0         8    Nord  1760.0
3    Cuffie      Audio    80.0        18     Sud  1440.0
4    Webcam      Video    60.0        12  Centro   720.0
5       SSD    Storage    95.0        30    Nord  2850.0
```
Osserva come `vendite["prezzo"] * vendite["quantita"]` moltiplichi le due colonne *elemento per elemento*, senza alcun ciclo: è la vettorizzazione ereditata da NumPy (Parte 2), che in Pandas ritrovi su ogni colonna.

## Passo 1 — Selezione per posizione con iloc

`iloc` (*integer location*) seleziona per **posizione numerica**, esattamente come negli array: prima le righe, poi le colonne. Gli intervalli con `:` funzionano come nelle liste Python (l'estremo destro è escluso).

```python
print(vendite.iloc[0])          # la prima RIGA (come Series)
```
*Output:*
```text
prodotto         Mouse
categoria    Accessori
prezzo            15.0
quantita            40
regione            Sud
totale           600.0
Name: 0, dtype: object
```
```python
print(vendite.iloc[0:3, 0:2])   # righe 0,1,2  e  colonne 0,1
```
*Output:*
```text
   prodotto  categoria
0     Mouse  Accessori
1  Tastiera  Accessori
2   Monitor      Video
```
Una singola riga torna come *Series* (i nomi di colonna diventano l'indice). Specificando anche le colonne con la virgola, `iloc[righe, colonne]`, ottieni un ritaglio rettangolare della tabella.

## Passo 2 — Selezione per etichetta con loc

`loc` seleziona per **etichetta**. Diventa potente quando l'indice è significativo: portiamo i nomi dei prodotti come indice con `set_index`, così potremo chiamare le righe per nome invece che per numero.

```python
vp = vendite.set_index("prodotto")
print(vp.loc["Monitor"])              # la riga etichettata "Monitor"
```
*Output:*
```text
categoria     Video
prezzo        220.0
quantita          8
regione        Nord
totale       1760.0
Name: Monitor, dtype: object
```
```python
print(vp.loc[["Mouse", "SSD"], ["prezzo", "totale"]])
```
*Output:*
```text
          prezzo  totale
prodotto
Mouse       15.0   600.0
SSD         95.0  2850.0
```
Con `loc` indichi *quali* righe e *quali* colonne vuoi, per nome. È più leggibile e più robusto di `iloc`: se domani l'ordine delle colonne cambia, il codice basato sui nomi continua a funzionare, quello basato sulle posizioni no.

> **NOTA**  
> Differenza da ricordare: in loc l'intervallo include entrambi gli estremi (loc["a":"c"] prende anche c), mentre in iloc, come nelle liste, l'estremo destro è escluso. È la sorgente di parecchi errori «manca l'ultima riga».

## Passo 3 — Il filtro fondamentale: la maschera booleana

Qui sta il cuore dell'analisi. Una **condizione** su una colonna produce una *Series di valori vero/falso* (la maschera); usandola tra parentesi quadre, Pandas tiene solo le righe in cui la maschera è `True`. È l'erede diretto del boolean masking di NumPy.

```python
maschera = vendite["prezzo"] > 50
print(maschera)               # la maschera: una Series di True/False
```
*Output:*
```text
0    False
1    False
2     True
3     True
4     True
5     True
Name: prezzo, dtype: bool
```
```python
print(vendite[vendite["prezzo"] > 50])   # solo le righe dove e' True
```
*Output:*
```text
  prodotto categoria  prezzo  quantita regione  totale
2  Monitor     Video   220.0         8    Nord  1760.0
3   Cuffie     Audio    80.0        18     Sud  1440.0
4   Webcam     Video    60.0        12  Centro   720.0
5      SSD   Storage    95.0        30    Nord  2850.0
```

## Passo 4 — Combinare più condizioni

Raramente basta una sola condizione. Per combinarle si usano `&` (and), `|` (or) e `~` (not). **Ogni condizione va racchiusa tra parentesi**, perché questi operatori hanno una precedenza più alta del confronto: dimenticarle è l'errore più frequente in assoluto in Pandas.

```python
# regione Nord  E  totale superiore a 1000
filtro = (vendite["regione"] == "Nord") & (vendite["totale"] > 1000)
print(vendite[filtro])
```
*Output:*
```text
   prodotto  categoria  prezzo  quantita regione  totale
1  Tastiera  Accessori    45.0        25    Nord  1125.0
2   Monitor      Video   220.0         8    Nord  1760.0
5       SSD    Storage    95.0        30    Nord  2850.0
```
> **ATTENZIONE**  
> Usa & | ~, non le parole and or not: queste ultime lavorano su un singolo valore booleano, non su una Series, e sollevano l'errore «The truth value of a Series is ambiguous».  
> Metti sempre ogni condizione tra parentesi: (a > 1) & (b < 2). Senza, a > 1 & b < 2 viene interpretato come a > (1 & b) < 2 e il risultato è sbagliato o esplode in errore.

## Passo 5 — isin e query: filtri più leggibili

Per controllare se un valore appartiene a un *insieme* di possibilità, `isin` è più chiaro di una catena di `|`. E per chi viene da SQL, `query` permette di scrivere la condizione come una stringa, spesso più leggibile.

```python
# categoria fra Video o Audio
print(vendite[vendite["categoria"].isin(["Video", "Audio"])])
```
*Output:*
```text
  prodotto categoria  prezzo  quantita regione  totale
2  Monitor     Video   220.0         8    Nord  1760.0
3   Cuffie     Audio    80.0        18     Sud  1440.0
4   Webcam     Video    60.0        12  Centro   720.0
```
```python
# la stessa logica del Passo 4, in stile SQL
print(vendite.query("prezzo < 100 and quantita >= 20"))
```
*Output:*
```text
   prodotto  categoria  prezzo  quantita regione  totale
0     Mouse  Accessori    15.0        40     Sud   600.0
1  Tastiera  Accessori    45.0        25    Nord  1125.0
5       SSD    Storage    95.0        30    Nord  2850.0
```
Curiosità utile: dentro `query` si usano proprio `and`/`or` (è una mini-sintassi a parte), mentre nel boolean indexing classico servono `&`/`|`. Sono due mondi diversi, non confonderli.

## Passo 6 — Modificare i dati selezionati con loc

`loc` non serve solo a leggere: è anche il modo **corretto** per *scrivere* in modo condizionato. Applichiamo uno sconto del 10% solo agli ordini sopra i 1000 euro.

```python
v2 = vendite.copy()
v2["scontato"] = v2["totale"]                     # copia di partenza
v2.loc[v2["totale"] > 1000, "scontato"] *= 0.9    # sconto dove totale > 1000
print(v2[["prodotto", "totale", "scontato"]])
```
*Output:*
```text
   prodotto  totale  scontato
0     Mouse   600.0     600.0
1  Tastiera  1125.0    1012.5
2   Monitor  1760.0    1584.0
3    Cuffie  1440.0    1296.0
4    Webcam   720.0     720.0
5       SSD  2850.0    2565.0
```
La sintassi `df.loc[condizione, colonna] = valore` seleziona righe *e* colonna in un'unica operazione, ed è quella che Pandas raccomanda per gli assegnamenti. Scrivere invece `df[condizione]["colonna"] = ...` (doppia indicizzazione «a catena») spesso non modifica l'originale e fa comparire il famigerato `SettingWithCopyWarning`.

> **NOTA**  
> Abbiamo usato vendite.copy() per non alterare il DataFrame originale. Quando vuoi un DataFrame indipendente, copy() è la garanzia: senza, potresti modificare per sbaglio i dati di partenza tramite una vista.

## Errori comuni

> **ATTENZIONE**  
> `and`/`or` al posto di `&`/`|` nelle maschere → errore «truth value ambiguous».  
> Parentesi mancanti attorno alle condizioni combinate.  
> Indicizzazione a catena (df[...][...] = ...) per assegnare: usa sempre df.loc[righe, colonne] = ....  
> Confondere `loc` e `iloc`: loc vuole etichette, iloc vuole numeri di posizione.

## Mettiti alla prova

> **METTITI ALLA PROVA**  
> 1. Estrai tutti i prodotti della regione Nord mostrando solo prodotto e totale.  
> 2. Trova i prodotti con prezzo compreso fra 50 e 100 (suggerimento: vendite["prezzo"].between(50, 100)).  
> 3. Crea una colonna fascia che valga "alta" dove totale > 1500 e "normale" altrove (suggerimento: parti da vendite["fascia"] = "normale" e poi usa loc con la condizione).

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

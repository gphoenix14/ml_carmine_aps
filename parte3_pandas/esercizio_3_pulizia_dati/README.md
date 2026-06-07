# Esercizio 3 — [Intermedio] Pulizia dei dati: mancanti, formati e duplicati

I dati reali sono *sporchi*: valori assenti, numeri scritti come testo, maiuscole incoerenti, date in formati diversi, righe duplicate. La **pulizia** è spesso il 70–80% del lavoro di un data scientist e ne determina la qualità: un modello addestrato su dati sporchi produce risultati inaffidabili (*garbage in, garbage out*). In questo esercizio ripulisci un piccolo dataset deliberatamente disordinato, dalla A alla Z.

> **OBIETTIVO DELL'ESERCIZIO**  
> Individuare i valori mancanti con isna e decidere se eliminarli o imputarli.  
> Convertire una colonna numerica scritta come testo (formati incoerenti) in numeri veri.  
> Normalizzare il testo (spazi e maiuscole) e le date in tipo datetime.  
> Rimuovere i duplicati e verificare i tipi finali.

## Concetti Pandas in gioco

- Sezione **3.3** della teoria: valori mancanti e pulizia dei dati.
- `isna`, `fillna`, `dropna`, `drop_duplicates`, `astype`.
- Metodi su stringhe (`str.strip`, `str.title`, `str.replace`), `pd.to_numeric`, `pd.to_datetime`.

## I dati di partenza

Simuliamo un estratto di ordini battuto a mano, con tutti i difetti tipici: spazi di troppo e maiuscole ballerine nei nomi, un'età mancante, il fatturato scritto col punto come separatore delle migliaia (`"1.200"` = milleduecento), date in formato italiano `gg/mm/aaaa` e una riga duplicata.

```python
import pandas as pd

sporco = pd.DataFrame({
    "cliente":     ["  Mario Rossi", "luisa bianchi", "Anna Verdi", "luisa bianchi", "Marco Neri"],
    "citta":       ["Napoli", "ROMA", "Milano", "ROMA", "Napoli"],
    "eta":         [34, 41, None, 41, 29],
    "fatturato":   ["1.200", "3.450", "980", "3.450", "2.100"],
    "data_ordine": ["15/01/2025", "03/02/2025", "20/03/2025", "03/02/2025", "11/04/2025"],
})
print(sporco)
```
*Output:*
```text
         cliente   citta   eta fatturato data_ordine
0    Mario Rossi  Napoli  34.0     1.200  15/01/2025
1  luisa bianchi    ROMA  41.0     3.450  03/02/2025
2     Anna Verdi  Milano   NaN       980  20/03/2025
3  luisa bianchi    ROMA  41.0     3.450  03/02/2025
4     Marco Neri  Napoli  29.0     2.100  11/04/2025
```
Già l'output rivela i problemi: in `eta` c'è un `NaN` (Not a Number, il marcatore dei mancanti); le righe 1 e 3 sono identiche; il nome ha spazi iniziali e minuscole. Confermiamolo guardando i tipi:

```python
print(sporco.dtypes)
```
*Output:*
```text
cliente         object
citta           object
eta            float64
fatturato       object
data_ordine     object
dtype: object
```
Due campanelli d'allarme: `fatturato` è `object` (testo!) anche se dovrebbe essere numerico — colpa del punto nei valori; e `data_ordine` è testo, non una data. Nota anche che `eta`, pur contenendo interi, è diventata `float64`: è Pandas che converte automaticamente a decimale per poter rappresentare il `NaN`.

## Passo 1 — Misurare il problema: quanti mancanti?

Prima di agire, quantifica. `isna()` produce una maschera vero/falso dei valori mancanti; sommandola per colonna ottieni il *conteggio* dei buchi (i `True` valgono 1).

```python
print(sporco.isna().sum())
```
*Output:*
```text
cliente        0
citta          0
eta            1
fatturato      0
data_ordine    0
dtype: int64
```
Un solo mancante, nella colonna `eta`. Sembra poco, ma la *strategia* per gestirlo è una decisione metodologica importante, non solo tecnica: la affrontiamo all'ultimo passo, dopo aver sistemato il resto. Da qui in poi lavoriamo su una copia, `df`, per non toccare i dati originali.

```python
df = sporco.copy()
```

## Passo 2 — Normalizzare il testo

Nomi e città vanno uniformati, altrimenti `"ROMA"` e `"Roma"` verrebbero contati come due città diverse. L'accessor `.str` applica i metodi delle stringhe a *tutta la colonna* in una volta: `strip` toglie gli spazi ai bordi, `title` mette l'iniziale maiuscola a ogni parola.

```python
df["cliente"] = df["cliente"].str.strip().str.title()
df["citta"]   = df["citta"].str.strip().str.title()
print(df[["cliente", "citta"]])
```
*Output:*
```text
         cliente   citta
0    Mario Rossi  Napoli
1  Luisa Bianchi    Roma
2     Anna Verdi  Milano
3  Luisa Bianchi    Roma
4     Marco Neri  Napoli
```
Ora `Roma` è scritta in un solo modo e «  Mario Rossi» ha perso gli spazi iniziali. Questa normalizzazione *prima* di cercare i duplicati è essenziale: è ciò che farà combaciare le due righe di Luisa Bianchi.

## Passo 3 — Da testo a numero: i formati incoerenti

La colonna `fatturato` contiene stringhe come `"1.200"`, dove il punto è il separatore delle migliaia all'italiana. Per ottenere numeri veri bisogna prima **togliere il punto** e poi convertire. `str.replace` rimuove il punto; `pd.to_numeric` trasforma il testo ripulito in numero.

```python
df["fatturato"] = pd.to_numeric(df["fatturato"].str.replace(".", "", regex=False))
print(df["fatturato"])
```
*Output:*
```text
0    1200
1    3450
2     980
3    3450
4    2100
Name: fatturato, dtype: int64
```
Adesso il `dtype` è `int64`: numeri veri, su cui puoi finalmente fare somme e medie. L'argomento `regex=False` dice a Pandas di trattare il punto come carattere letterale e non come simbolo delle espressioni regolari (dove `.` significa «un carattere qualsiasi»): senza, cancelleresti per sbaglio tutte le cifre.

> **NOTA**  
> Se in un dataset alcuni valori non fossero convertibili (per esempio "n.d."), pd.to_numeric(..., errors="coerce") li trasforma in NaN invece di sollevare un errore, così puoi gestirli come mancanti.

## Passo 4 — Normalizzare le date

Le date sono testo nel formato `gg/mm/aaaa`. `pd.to_datetime` le converte nel tipo `datetime`, che sblocca operazioni come differenze tra date ed estrazione di anno/mese. L'opzione `dayfirst=True` dice a Pandas che il **giorno** viene prima del mese (convenzione europea).

```python
df["data_ordine"] = pd.to_datetime(df["data_ordine"], dayfirst=True)
print(df["data_ordine"])
```
*Output:*
```text
0   2025-01-15
1   2025-02-03
2   2025-03-20
3   2025-02-03
4   2025-04-11
Name: data_ordine, dtype: datetime64[ns]
```
Pandas mostra ora le date in formato standard ISO (`aaaa-mm-gg`) e il tipo è `datetime64[ns]`. Senza `dayfirst=True`, `03/02/2025` sarebbe stato interpretato come 2 marzo invece che 3 febbraio: un errore subdolo, perché non genera alcun avviso.

## Passo 5 — Eliminare i duplicati

Ora che il testo è normalizzato, le righe 1 e 3 sono *davvero* identiche. `duplicated().sum()` le conta; `drop_duplicates()` le rimuove tenendo la prima occorrenza. Con `reset_index(drop=True)` rinumeriamo le righe rimaste.

```python
print("Righe duplicate:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Righe rimaste:", len(df))
```
*Output:*
```text
Righe duplicate: 1
Righe rimaste: 4
```

## Passo 6 — Gestire il valore mancante: imputare

Resta l'età mancante di Anna Verdi. Due strade: **eliminare** la riga (`dropna`) o **imputare**, cioè sostituire il buco con un valore sensato. Eliminare butterebbe via anche fatturato, città e data, informazioni valide: meglio imputare. Per una variabile numerica con possibili valori anomali, la **mediana** è più robusta della media.

```python
mediana = df["eta"].median()
df["eta"] = df["eta"].fillna(mediana).astype("int64")
print("Mediana usata:", mediana)
print(df)
```
*Output:*
```text
Mediana usata: 34.0
         cliente   citta  eta  fatturato data_ordine
0    Mario Rossi  Napoli   34       1200  2025-01-15
1  Luisa Bianchi    Roma   41       3450  2025-02-03
2     Anna Verdi  Milano   34        980  2025-03-20
3     Marco Neri  Napoli   29       2100  2025-04-11
```
`fillna(mediana)` riempie il buco; `astype("int64")` riporta la colonna a intero (non serve più il `float` che ospitava il `NaN`). La scelta tra eliminare e imputare è metodologica: imputare conserva i dati ma introduce un valore «inventato»; eliminare è più onesto ma riduce il campione. Dichiara sempre cosa hai scelto e perché.

## Passo 7 — La verifica finale

Chiudiamo sempre una pulizia ricontrollando i tipi: ogni colonna deve avere il `dtype` corretto. È la prova che il lavoro è andato a buon fine.

```python
print(df.dtypes)
print("Mancanti residui:", df.isna().sum().sum())
```
*Output:*
```text
cliente                object
citta                  object
eta                     int64
fatturato               int64
data_ordine    datetime64[ns]
dtype: object
Mancanti residui: 0
```
Tutto a posto: `fatturato` è numerico, `data_ordine` è una data, nessun mancante residuo. Una finezza di **riproducibilità**: abbiamo scritto `astype("int64")` e non il generico `astype(int)`, perché quest'ultimo dà `int64` su Linux/macOS ma `int32` su Windows. Fissare il tipo in modo esplicito garantisce lo stesso risultato sul tuo PC, in un container Docker e in produzione. Da dati inutilizzabili siamo arrivati a una tabella pronta per l'analisi.

> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Questa sequenza — ispeziona, normalizza testo, sistema i tipi, deduplica, imputa — è esattamente il preludio di ogni progetto di Machine Learning (Parte 5). Un modello non può addestrarsi su "1.200" o su un NaN: la pulizia che hai appena fatto è ciò che rende i dati «digeribili» dagli algoritmi.

## Errori comuni

> **ATTENZIONE**  
> `str.replace(".", "")` senza `regex=False`: il punto è un metacarattere e cancellerebbe ogni cifra. Usa regex=False per il punto letterale.  
> Dimenticare `dayfirst=True` sulle date europee inverte giorno e mese senza avvisare.  
> Deduplicare prima di normalizzare il testo: "ROMA" e "Roma" non verrebbero riconosciute come uguali.  
> Imputare con la media quando ci sono valori anomali: la media ne risente, la mediana no.

## Mettiti alla prova

> **METTITI ALLA PROVA**  
> 1. Conta quanti ordini ha ciascuna città dopo la pulizia (df["citta"].value_counts()).  
> 2. Aggiungi una colonna mese estraendola dalla data (df["data_ordine"].dt.month).  
> 3. Prova la strategia alternativa: invece di imputare, elimina le righe con età mancante con dropna(subset=["eta"]) sui dati originali e confronta quante righe restano.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

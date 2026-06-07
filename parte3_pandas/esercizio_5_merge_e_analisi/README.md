# Esercizio 5 — [Avanzato] Merge di due dataset e mini-analisi esplorativa

Nella realtà i dati non stanno mai in un'unica tabella. Qui metti insieme tutto: **unisci** due fonti (ordini e anagrafica clienti) con `merge`, controlli la qualità dell'unione, poi rispondi a vere domande di business con `groupby`. È un'**analisi esplorativa (EDA)** in miniatura, dalla A alla Z, che integra i quattro esercizi precedenti.

> **OBIETTIVO DELL'ESERCIZIO**  
> Unire due DataFrame con merge e scegliere il tipo di join (left, inner, outer).  
> Verificare la qualità dell'unione e individuare le righe senza corrispondenza.  
> Rispondere a domande di business con groupby, sort_values e nlargest.  
> Estrarre informazioni temporali dalle date (dt) per analizzare l'andamento nel tempo.

## Concetti Pandas in gioco

- Sezione **3.5** della teoria: combinare più fonti con merge e concat.
- `merge` (`how`, `on`, `indicator`), `nlargest`, `groupby`, accessor `.dt`.

## I dati di partenza

Abbiamo due tabelle, come in un vero database. `clienti` è l'anagrafica (chi sono e dove stanno); `ordini` registra gli acquisti, collegati al cliente tramite `id_cliente`. La chiave che le lega è proprio `id_cliente`. Nota che il cliente 107 esiste in anagrafica ma non ha ordini.

```python
import pandas as pd

clienti = pd.DataFrame({
    "id_cliente": [101, 102, 103, 104, 105, 106, 107],
    "nome": ["Mario Rossi", "Luisa Bianchi", "Anna Verdi", "Marco Neri",
             "Sara Gialli", "Paolo Blu", "Elena Viola"],
    "regione": ["Campania", "Lazio", "Lombardia", "Campania",
                "Lazio", "Lombardia", "Campania"],
})

ordini = pd.DataFrame({
    "id_ordine":  list(range(1, 13)),
    "id_cliente": [101, 102, 101, 103, 104, 101, 105, 103, 102, 106, 101, 104],
    "totale":     [250.0, 90.0, 140.0, 500.0, 75.0, 320.0, 60.0, 210.0, 130.0, 410.0, 95.0, 180.0],
    "data":       ["2025-01-05", "2025-01-07", "2025-02-02", "2025-02-15", "2025-03-01",
                   "2025-03-10", "2025-03-22", "2025-04-01", "2025-04-09", "2025-04-18",
                   "2025-05-02", "2025-05-20"],
})
print(clienti)
```
*Output:*
```text
   id_cliente           nome    regione
0         101    Mario Rossi   Campania
1         102  Luisa Bianchi      Lazio
2         103     Anna Verdi  Lombardia
3         104     Marco Neri   Campania
4         105    Sara Gialli      Lazio
5         106      Paolo Blu  Lombardia
6         107    Elena Viola   Campania
```
```python
print(ordini.head())
```
*Output:*
```text
   id_ordine  id_cliente  totale        data
0          1         101   250.0  2025-01-05
1          2         102    90.0  2025-01-07
2          3         101   140.0  2025-02-02
3          4         103   500.0  2025-02-15
4          5         104    75.0  2025-03-01
```

## Passo 1 — Unire le due tabelle con merge

`merge` unisce due DataFrame in base a una colonna comune (la *chiave*), replicando le JOIN dei database. Partiamo dagli ordini e «agganciamo» i dati anagrafici: `on="id_cliente"` indica la chiave, `how="left"` tiene *tutte* le righe di sinistra (gli ordini) aggiungendo nome e regione del cliente corrispondente. Ne approfittiamo per convertire subito la data in `datetime`.

```python
completo = ordini.merge(clienti, on="id_cliente", how="left")
completo["data"] = pd.to_datetime(completo["data"])
print(completo.head())
```
*Output:*
```text
   id_ordine  id_cliente  totale       data           nome    regione
0          1         101   250.0 2025-01-05    Mario Rossi   Campania
1          2         102    90.0 2025-01-07  Luisa Bianchi      Lazio
2          3         101   140.0 2025-02-02    Mario Rossi   Campania
3          4         103   500.0 2025-02-15     Anna Verdi  Lombardia
4          5         104    75.0 2025-03-01     Marco Neri   Campania
```
Ogni ordine ha ora accanto il nome e la regione del cliente. Mario Rossi (101) compare su più righe perché ha fatto più ordini: `merge` ha *ripetuto* i suoi dati anagrafici per ogni acquisto. Questa tabella «larga» è la forma con cui si analizzano i dati.

## Passo 2 — Scegliere il tipo di join

Il parametro `how` decide quali righe sopravvivono. `inner` tiene solo le corrispondenze presenti in *entrambe* le tabelle; `left` tiene tutte le righe di sinistra; `outer` tiene *tutto*, riempiendo con `NaN` dove manca. Confrontiamo il numero di righe risultanti.

```python
for tipo in ["left", "inner", "outer"]:
    n = len(ordini.merge(clienti, on="id_cliente", how=tipo))
    print(tipo, "->", n, "righe")
```
*Output:*
```text
left -> 12 righe
inner -> 12 righe
outer -> 13 righe
```
`left` e `inner` danno 12 (tutti gli ordini hanno un cliente valido). L'`outer` dà 13: una riga in più, perché include anche il cliente 107 che *non ha ordini*. Capire `how` è fondamentale: un `inner` al posto di un `left` può farti perdere righe silenziosamente.

## Passo 3 — Controllare la qualità dell'unione

Dopo un merge, chiediti sempre: tutte le chiavi hanno trovato corrispondenza? L'opzione `indicator=True` aggiunge una colonna `_merge` che dice, per ogni riga, da dove proviene. La usiamo per trovare i clienti **senza ordini**.

```python
chk = ordini.merge(clienti, on="id_cliente", how="outer", indicator=True)
senza_ordini = chk.loc[chk["_merge"] == "right_only", ["id_cliente", "nome"]]
print(senza_ordini)
```
*Output:*
```text
    id_cliente         nome
12         107  Elena Viola
```
Elena Viola (107) è in anagrafica ma non ha mai ordinato: `right_only` significa «presente solo nella tabella di destra». Questo controllo intercetta i problemi di integrità — chiavi scritte male, anagrafiche incomplete — *prima* che falsino l'analisi.

## Passo 4 — La domanda chiave: i migliori clienti per fatturato

Ora l'analisi vera. Per trovare i clienti che fatturano di più, raggruppiamo per `nome`, sommiamo il `totale` e prendiamo i primi. `nlargest(n)` fa in un colpo ciò che `sort_values(...).head(n)` fa in due: restituisce gli *n* valori più grandi, già ordinati.

```python
top = completo.groupby("nome")["totale"].sum().nlargest(5)
print(top)
```
*Output:*
```text
nome
Mario Rossi      805.0
Anna Verdi       710.0
Paolo Blu        410.0
Marco Neri       255.0
Luisa Bianchi    220.0
Name: totale, dtype: float64
```
Mario Rossi è il cliente più prezioso con 805 euro complessivi. Con dataset più grandi useresti `nlargest(10)` per la classica «top 10»: qui i clienti con ordini sono solo cinque, quindi compaiono tutti. Questa classifica è il tipo di risultato che finisce dritto in una slide per il management.

## Passo 5 — Tre domande di business

Una mini-EDA risponde a più domande. Vediamone tre, tutte con lo stesso schema `groupby` + aggregazione.

**Domanda A — Qual è il fatturato per regione?** Si raggruppa per la colonna `regione` (arrivata dal merge) e si somma.

```python
print(completo.groupby("regione")["totale"].sum().sort_values(ascending=False))
```
*Output:*
```text
regione
Lombardia    1120.0
Campania     1060.0
Lazio         280.0
Name: totale, dtype: float64
```
**Domanda B — Quanti ordini e che scontrino medio per regione?** Due aggregazioni insieme: `count` per il numero di ordini, `mean` per il valore medio.

```python
print(completo.groupby("regione")["totale"].agg(["count", "mean"]).round(2))
```
*Output:*
```text
           count    mean
regione
Campania       6  176.67
Lazio          3   93.33
Lombardia      3  373.33
```
La Lombardia fattura di più pur avendo solo 3 ordini: il suo scontrino medio (373) è il più alto. La Campania fa più ordini ma di importo minore. Sono letture che un singolo totale nasconderebbe — ecco perché si guardano più metriche insieme.

**Domanda C — Come va il fatturato nel tempo?** Estraiamo il mese dalla data con l'accessor `.dt` e raggruppiamo per mese.

```python
completo["mese"] = completo["data"].dt.to_period("M")
print(completo.groupby("mese")["totale"].sum())
```
*Output:*
```text
mese
2025-01    340.0
2025-02    640.0
2025-03    455.0
2025-04    750.0
2025-05    275.0
Freq: M, Name: totale, dtype: float64
```
`to_period("M")` raggruppa per mese-calendario; aprile è stato il mese migliore con 750 euro. L'accessor `.dt` (analogo a `.str` per il testo) dà accesso a giorno, mese, anno, giorno della settimana e molto altro: è la chiave dell'analisi delle serie temporali.

## Passo 6 — Il colpo d'occhio finale

Chiudiamo con un paio di numeri sintetici sull'intero periodo, il tipo di riepilogo con cui si apre una presentazione.

```python
print("Ordini totali:   ", len(completo))
print("Fatturato totale:", completo["totale"].sum())
print("Scontrino medio: ", round(completo["totale"].mean(), 2))
```
*Output:*
```text
Ordini totali:    12
Fatturato totale: 2460.0
Scontrino medio:  205.0
```
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Quello che hai costruito — una tabella unica, pulita e arricchita, con una riga per evento e colonne descrittive — è esattamente la matrice delle feature (X) che darai in pasto ai modelli nella Parte 5. Il merge che hai appena fatto è il modo in cui, nella pratica, si mettono insieme le informazioni sparse in più tabelle per costruire il dataset di addestramento.

## Errori comuni

> **ATTENZIONE**  
> Usare `inner` quando serve `left` (o viceversa): si perdono o si aggiungono righe senza accorgersene. Controlla sempre il numero di righe prima e dopo.  
> Chiavi di tipo diverso: se id_cliente è intero in una tabella e testo nell'altra, il merge non trova corrispondenze. Allinea i dtype prima.  
> Colonne omonime non chiave: se entrambe le tabelle hanno una colonna nome, Pandas aggiunge i suffissi _x e _y. Gestiscili con l'argomento suffixes.  
> Dimenticare di convertire la data prima di usare .dt: su una colonna di testo l'accessor non funziona.

## Mettiti alla prova

> **METTITI ALLA PROVA**  
> 1. Aggiungi al riepilogo per cliente anche il numero di ordini (suggerimento: groupby("nome").agg(fatturato=("totale","sum"), n_ordini=("id_ordine","count"))).  
> 2. Trova la regione con lo scontrino medio più alto in una sola espressione (suggerimento: ...mean().idxmax()).  
> 3. Esporta la tabella unita e pulita in report_vendite.csv con completo.to_csv("report_vendite.csv", index=False): è il deliverable finale dell'analisi.
Riepilogo: la cassetta degli attrezzi di Pandas

Una pagina di consultazione rapida con le operazioni viste nei cinque esercizi.

## Caricare e ispezionare

> Operazione

## Selezionare e filtrare

> Operazione

## Pulire

> Operazione

## Aggregare e combinare

> Operazione
*Fine degli esercizi della Parte 3. Prossima tappa: Parte 4 — Visualizzazione, dove i risultati di queste analisi diventano grafici che raccontano una storia.*

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

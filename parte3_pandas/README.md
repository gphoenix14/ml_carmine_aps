# Parte 3 — Pandas

**PROGRAMMA DIDATTICO  ·  PYTHON, MACHINE LEARNING E LLM**

**Parte 3 — Pandas**

**Esercizi guidati**

*Cinque esercizi svolti passo per passo, dalla A alla Z*

Series e DataFrame · selezione e filtraggio · pulizia dei dati · groupby · merge e analisi

> **CHE COSA TROVERAI IN QUESTO DOCUMENTO**  
> Questo fascicolo contiene cinque esercizi guidati sulla Parte 3 (Pandas) del corso. Ogni esercizio è risolto passo per passo: parte dai dati grezzi, mostra ogni singola riga di codice, ne spiega il perché e riporta l'output reale prodotto dall'esecuzione.  
> I cinque esercizi coprono in modo ordinato tutti gli argomenti del modulo: Series e DataFrame (3.1), selezione e filtraggio (3.2), pulizia dei dati (3.3), aggregazioni con groupby (3.4) e unione di più fonti (3.5), fino a una piccola analisi esplorativa completa.  
> Tutti i dataset vengono generati dal codice stesso: non devi scaricare nulla. Ti basta copiare i blocchi in un notebook ed eseguirli in sequenza. Gli esempi sono stati eseguiti con Python 3.12 e pandas 2.2.
**Indice**

Come usare questi esercizi

Questi esercizi accompagnano l'approfondimento teorico della **Parte 3 — Pandas: manipolazione dei dati**. Mentre il fascicolo teorico spiega *come funziona* la libreria, qui la metti in pratica: ogni esercizio è un piccolo problema realistico, risolto dalla A alla Z. L'approccio è quello del corso, *learn by doing*: prova prima da solo, poi confronta con la soluzione commentata.

## La struttura di ogni esercizio

Tutti e cinque gli esercizi seguono lo stesso schema, pensato per non lasciare nulla di implicito:

- **Obiettivo e concetti.** Che cosa imparerai e a quali sezioni della teoria corrisponde.
- **I dati di partenza.** Il dataset, generato direttamente dal codice (nessun download).
- **Soluzione passo per passo.** Ogni passo ha il suo blocco di codice, l'output reale e la spiegazione del *perché* si fa così.
- **Errori comuni.** Le trappole tipiche, per riconoscerle prima di caderci.
- **Mettiti alla prova.** Una piccola variante da risolvere in autonomia, con un suggerimento.

## Mappa degli esercizi

I cinque esercizi seguono l'ordine della teoria e crescono per difficoltà. L'ultimo integra tutto ciò che hai visto nei precedenti.

> Esercizio

## Preparazione dell'ambiente

Serve solo Python con pandas installato. Se hai seguito la **Parte 0**, hai già un ambiente virtuale: attivalo e installa la libreria. L'importazione avviene per convenzione universale con l'alias `pd`.

```python
# Installazione (una sola volta, da terminale, con l'ambiente attivo)
# pip install pandas

import pandas as pd
print(pd.__version__)   # es. 2.2.3
```
> **NOTA**  
> Lavora in un notebook Jupyter: esegui i blocchi di codice in sequenza, una cella alla volta. Lo stato (le variabili come df) resta in memoria tra una cella e l'altra, quindi i passi successivi di ogni esercizio riusano le variabili definite nei precedenti.


## Esercizi

1. [Esercizio 1 — (Base) Series e DataFrame: dal CSV all'ispezione](esercizio_1_series_e_dataframe/)
2. [Esercizio 2 — (Base) Selezione e filtraggio: loc, iloc e maschere](esercizio_2_selezione_e_filtri/)
3. [Esercizio 3 — (Intermedio) Pulizia dei dati: mancanti, formati e duplicati](esercizio_3_pulizia_dati/)
4. [Esercizio 4 — (Intermedio) Aggregazioni con groupby](esercizio_4_groupby/)
5. [Esercizio 5 — (Avanzato) Merge di due dataset e mini-analisi esplorativa](esercizio_5_merge_e_analisi/)

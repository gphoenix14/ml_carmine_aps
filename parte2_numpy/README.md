# Parte 2 — NumPy

**PROGRAMMA DIDATTICO  ·  PYTHON, MACHINE LEARNING E LLM**

**Parte 2 · NumPy**

**5 Esercizi Guidati**

*Guida pratica passo per passo, dalla A alla Z*

Creazione e ispezione · slicing e viste · boolean masking · broadcasting · aggregazioni e algebra vettoriale

> **CHE COSA TROVERAI IN QUESTO DOCUMENTO**  
> Questo fascicolo contiene 5 esercizi guidati sulla Parte 2 (NumPy) del corso, pensati come laboratorio learn by doing. Ogni esercizio è sviluppato passo per passo: prima il problema, poi la costruzione della soluzione un pezzo alla volta — con codice eseguibile, output reale e spiegazione — infine la soluzione completa, gli errori da evitare e le varianti per andare oltre.  
> Tutto il codice è stato eseguito con Python 3.12 e NumPy 1.26: gli output nei riquadri azzurri sono quelli realmente prodotti. Gli esempi usano un seme casuale fisso o dati costanti, così riproducendoli otterrai esattamente gli stessi numeri.  
> Gli esercizi sono in difficoltà crescente e, insieme, ripassano l'intera Parte 2. Affrontali in ordine: ognuno riusa qualcosa del precedente.
**Indice**

Introduzione: come usare questi esercizi

Saper leggere il codice NumPy non basta: la competenza si costruisce *scrivendolo*. Questi cinque esercizi servono proprio a questo. Non limitarti a leggere la soluzione: tieni aperto un notebook o un file Python, prova prima da solo a partire dal testo del problema, e solo dopo confronta con lo svolgimento guidato.

## Com'è strutturato ogni esercizio

- **Obiettivo e concetti allenati** — un riquadro che dice in anticipo che cosa eserciterai e a quali sezioni della teoria (2.1, 2.2, 2.3) fa riferimento.
- **Il problema** — la consegna, formulata come la troveresti in un compito reale.
- **Sviluppo passo per passo** — la soluzione costruita un mattone alla volta: ogni passo ha la sua spiegazione, il suo codice e il suo output reale.
- **Soluzione completa** — lo stesso codice riunito e pulito, pronto da copiare ed eseguire.
- **Errori comuni** e **Varianti ed estensioni** — le trappole tipiche e qualche idea per spingerti oltre.

## La regola d'oro: niente cicli

L'obiettivo *trasversale* di tutti gli esercizi è uno solo: pensare in modo **vettorizzato**. Ogni volta che ti viene la tentazione di scrivere un ciclo `for` per scorrere gli elementi di un array, fermati e chiediti se esiste l'espressione NumPy equivalente. Quasi sempre esiste, ed è più corta, più chiara e molto più veloce. Useremo i cicli solo una volta, di proposito, per *dimostrare* quanto la versione vettorizzata sia migliore (Esercizio 4).

## Legenda della difficoltà

- **[Base]** verifica la comprensione di un singolo concetto.
- **[Intermedio]** combina più concetti della stessa Parte.
- **[Avanzato]** richiede ragionamento, ottimizzazione o l'uso di più tecniche insieme.

## Preparazione dell'ambiente

Tutti gli esercizi richiedono solo NumPy. Assicurati che sia installato e importalo con l'alias convenzionale `np`. Dove servono numeri casuali useremo un **generatore con seme fisso**, lo standard moderno per ottenere risultati riproducibili.

```python
# da terminale, una volta sola:  pip install numpy
import numpy as np
print(np.__version__)              # 1.26.4 (o versione simile)

rng = np.random.default_rng(42)    # generatore riproducibile (quando serve)
```
> **NOTA**  
> Lavori su Windows: qui il tipo intero di default di NumPy 1.x è int32 (su Linux/macOS è int64). Per questo nell'Esercizio 1 vedrai stampato int32. È normale e non cambia il senso degli esercizi; se ti servisse l'ampiezza a 64 bit, basta specificare dtype=np.int64.


## Esercizi

1. [Esercizio 1 — (Base) La tavola pitagorica](esercizio_1_tavola_pitagorica/)
2. [Esercizio 2 — (Intermedio) Disegnare con lo slicing](esercizio_2_disegnare_con_lo_slicing/)
3. [Esercizio 3 — (Intermedio) Pulire le letture di un sensore](esercizio_3_letture_sensore/)
4. [Esercizio 4 — (Avanzato) La matrice delle distanze](esercizio_4_matrice_delle_distanze/)
5. [Esercizio 5 — (Avanzato) Il registro dei voti vettorizzato](esercizio_5_registro_voti_vettorizzato/)

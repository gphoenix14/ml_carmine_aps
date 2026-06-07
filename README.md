# Corso di Python per Machine Learning e LLM — Esercizi

Raccolta completa degli **esercizi guidati** del corso: una cartella per esercizio,
pronta da clonare ed eseguire. Sette parti, **35 esercizi**, dalla sintassi di base
di Python fino agli agenti LLM con LangChain.

Ogni cartella-esercizio contiene:

- **`README.md`** — la consegna, lo svolgimento passo per passo e l'output atteso;
- **`soluzione.py`** — la soluzione completa ed eseguibile (alcuni esercizi hanno più file);
- gli eventuali **dati** necessari, già pronti nella cartella.

> 💡 **Consiglio**: leggi la consegna, prova a risolvere da solo, e *solo dopo*
> confronta con la soluzione.

## Struttura del repository

```
corso-python-esercizi/
├── parte1_python_base/
│   ├── README.md                     ← introduzione e indice della parte
│   ├── requirements.txt
│   ├── esercizio_1_analizzatore_testo/
│   │   ├── README.md                 ← consegna + svolgimento + output atteso
│   │   └── soluzione.py              ← soluzione completa ed eseguibile
│   └── ... (5 esercizi)
├── parte2_numpy/
├── parte3_pandas/
├── parte4_visualizzazione/           (ogni esercizio include i dati .csv e output_atteso.png)
├── parte5_scikit_learn/
├── parte6_tensorflow_keras/
└── parte7_langchain_llm/             (l'esercizio 4 è una pipeline RAG in più file)
```


## Le sette parti

| # | Parte | Argomento | Esercizi |
|---|---|---|---|
| 1 | [Python di base](parte1_python_base/) | Sintassi, strutture dati, file I/O, OOP | 5 |
| 2 | [NumPy](parte2_numpy/) | Array, slicing, broadcasting, vettorizzazione | 5 |
| 3 | [Pandas](parte3_pandas/) | Series/DataFrame, selezione, pulizia, groupby, merge | 5 |
| 4 | [Visualizzazione dei dati](parte4_visualizzazione/) | Matplotlib e seaborn: istogrammi, scatter, heatmap, cruscotti | 5 |
| 5 | [scikit-learn](parte5_scikit_learn/) | Regressione, classificazione, clustering, pipeline, progetto | 5 |
| 6 | [TensorFlow e Keras (Deep Learning)](parte6_tensorflow_keras/) | Reti dense e CNN, overfitting, transfer learning | 5 |
| 7 | [LangChain e LLM](parte7_langchain_llm/) | Catene, memoria, ricerca semantica, RAG, agenti | 5 |

## Requisiti e installazione

- **Python 3.10+** (i materiali sono stati prodotti con Python 3.12).
- Ogni parte ha il proprio `requirements.txt` con le **versioni bloccate** usate per
  generare gli output mostrati. La Parte 1 usa solo la libreria standard.

```bash
# esempio: lavorare sulla Parte 2
cd parte2_numpy
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cd esercizio_1_tavola_pitagorica
python soluzione.py
```

- **Parte 6** richiede TensorFlow (download di dataset al primo avvio).
- **Parte 7** richiede una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`);
  gli embedding sono locali e multilingue (nessun costo per la ricerca semantica).

## Indice completo degli esercizi

### Parte 1 — Python di base

- [Esercizio 1 — Analizzatore di testo](parte1_python_base/esercizio_1_analizzatore_testo/)
- [Esercizio 2 — Indovina il numero](parte1_python_base/esercizio_2_indovina_il_numero/)
- [Esercizio 3 — Registro voti della classe](parte1_python_base/esercizio_3_registro_voti/)
- [Esercizio 4 — Gestore spese da file (CSV → JSON)](parte1_python_base/esercizio_4_gestore_spese_csv_json/)
- [Esercizio 5 — Mini-gestionale di magazzino (OOP)](parte1_python_base/esercizio_5_magazzino_oop/)

### Parte 2 — NumPy

- [Esercizio 1 — (Base) La tavola pitagorica](parte2_numpy/esercizio_1_tavola_pitagorica/)
- [Esercizio 2 — (Intermedio) Disegnare con lo slicing](parte2_numpy/esercizio_2_disegnare_con_lo_slicing/)
- [Esercizio 3 — (Intermedio) Pulire le letture di un sensore](parte2_numpy/esercizio_3_letture_sensore/)
- [Esercizio 4 — (Avanzato) La matrice delle distanze](parte2_numpy/esercizio_4_matrice_delle_distanze/)
- [Esercizio 5 — (Avanzato) Il registro dei voti vettorizzato](parte2_numpy/esercizio_5_registro_voti_vettorizzato/)

### Parte 3 — Pandas

- [Esercizio 1 — (Base) Series e DataFrame: dal CSV all'ispezione](parte3_pandas/esercizio_1_series_e_dataframe/)
- [Esercizio 2 — (Base) Selezione e filtraggio: loc, iloc e maschere](parte3_pandas/esercizio_2_selezione_e_filtri/)
- [Esercizio 3 — (Intermedio) Pulizia dei dati: mancanti, formati e duplicati](parte3_pandas/esercizio_3_pulizia_dati/)
- [Esercizio 4 — (Intermedio) Aggregazioni con groupby](parte3_pandas/esercizio_4_groupby/)
- [Esercizio 5 — (Avanzato) Merge di due dataset e mini-analisi esplorativa](parte3_pandas/esercizio_5_merge_e_analisi/)

### Parte 4 — Visualizzazione dei dati

- [Esercizio 1 - Istogramma e boxplot di una variabile numerica](parte4_visualizzazione/esercizio_1_istogramma_e_boxplot/)
- [Esercizio 2 - Confronti e andamenti: grafico a barre e a linee](parte4_visualizzazione/esercizio_2_barre_e_linee/)
- [Esercizio 3 - Grafico a dispersione con colore per categoria](parte4_visualizzazione/esercizio_3_grafico_dispersione/)
- [Esercizio 4 - Heatmap delle correlazioni](parte4_visualizzazione/esercizio_4_heatmap_correlazioni/)
- [Esercizio 5 - Un cruscotto: la storia dei dati in quattro grafici](parte4_visualizzazione/esercizio_5_cruscotto/)

### Parte 5 — scikit-learn

- [Esercizio 1 — Regressione: prevedere il prezzo delle case](parte5_scikit_learn/esercizio_1_regressione/)
- [Esercizio 2 — Classificazione binaria con matrice di confusione](parte5_scikit_learn/esercizio_2_classificazione/)
- [Esercizio 3 — Clustering: segmentare i clienti con K-Means](parte5_scikit_learn/esercizio_3_clustering/)
- [Esercizio 4 — Pipeline, ColumnTransformer e GridSearchCV](parte5_scikit_learn/esercizio_4_pipeline_e_gridsearch/)
- [Esercizio 5 — Progetto: churn dei clienti end-to-end](parte5_scikit_learn/esercizio_5_progetto_churn/)

### Parte 6 — TensorFlow e Keras (Deep Learning)

- [Esercizio 1 — Rete densa per classificazione binaria su dati tabellari](parte6_tensorflow_keras/esercizio_1_rete_densa_tabellare/)
- [Esercizio 2 — Riconoscere cifre scritte a mano (MNIST) oltre il 97%](parte6_tensorflow_keras/esercizio_2_mnist/)
- [Esercizio 3 — Diagnosticare e curare l'overfitting con Dropout ed early stopping](parte6_tensorflow_keras/esercizio_3_overfitting_dropout/)
- [Esercizio 4 — CNN su Fashion-MNIST con data augmentation e analisi degli errori](parte6_tensorflow_keras/esercizio_4_cnn_fashion_mnist/)
- [Esercizio 5 (Progetto) — Classificatore di immagini con transfer learning](parte6_tensorflow_keras/esercizio_5_transfer_learning/)

### Parte 7 — LangChain e LLM

- [Esercizio 1 — Catena multi-stile (Base)](parte7_langchain_llm/esercizio_1_catena_multistile/)
- [Esercizio 2 — Chatbot con memoria (Intermedio)](parte7_langchain_llm/esercizio_2_chatbot_con_memoria/)
- [Esercizio 3 — Ricerca semantica (Intermedio)](parte7_langchain_llm/esercizio_3_ricerca_semantica/)
- [Esercizio 4 — Assistente RAG su PDF (Avanzato)](parte7_langchain_llm/esercizio_4_rag_su_pdf/)
- [Esercizio 5 — Agente con strumenti (Avanzato)](parte7_langchain_llm/esercizio_5_agente_con_strumenti/)

## Note

- Testi e soluzioni sono generati dai materiali ufficiali del corso (i fascicoli DOCX
  degli esercizi guidati): gli output nei README sono quelli realmente prodotti.
- Gli esercizi interattivi della Parte 1 (Indovina il numero, Magazzino) si eseguono
  da terminale e attendono input dall'utente.

## Licenza

Distribuito con licenza **MIT** — vedi [LICENSE](LICENSE).
*(Ricorda di inserire il tuo nome nel file LICENSE.)*

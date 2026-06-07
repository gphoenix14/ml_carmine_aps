# Parte 5 — scikit-learn

**PROGRAMMA DIDATTICO  ·  PYTHON, MACHINE LEARNING E LLM**

**Parte 5  ·  scikit-learn**

**Guida agli esercizi**

*Cinque esercitazioni di Machine Learning, passo per passo dalla A alla Z*

Regressione · Classificazione · Clustering · Pipeline e tuning · Progetto end-to-end

> **CHE COSA TROVERAI IN QUESTO DOCUMENTO**  
> Questo fascicolo contiene cinque esercizi guidati sulla Parte 5 del corso (Machine Learning con scikit-learn). Ogni esercizio è una guida passo per passo: parte dal problema e dal perché, mostra il codice riga per riga, riporta l'output reale dell'esecuzione e ne spiega l'interpretazione.  
> Tutti gli script sono stati eseguiti davvero con Python 3.12 e scikit-learn 1.5: i numeri nei riquadri azzurri sono quelli che otterrai tu, perché ogni esercizio fissa il seme casuale (random_state=42). Trovi i file pronti da eseguire nella cartella esercizi/, accanto a questo documento.
**Indice**

Introduzione: come usare questa guida

La **Parte 5** del corso introduce il *Machine Learning classico* con **scikit-learn**: regressione, classificazione, clustering, preprocessing, pipeline e ottimizzazione. La teoria la trovi nel fascicolo dedicato; qui la **metti in pratica** con cinque esercizi che, insieme, coprono l'intero flusso di un progetto di ML.

Ogni esercizio segue sempre la stessa struttura, così sai già cosa aspettarti:

- **Scheda esercizio** — livello, concetti della Parte 5 coperti, dataset usato e obiettivi.
- **Soluzione passo per passo** — ogni passo ha una spiegazione del *perché*, il codice da eseguire e l'**output reale** commentato.
- **Errori comuni** — le trappole tipiche su quel tema e come evitarle.
- **Cosa hai imparato** e **Prova tu** — il riassunto e alcune estensioni per consolidare.

## I cinque esercizi in breve

> #
L'ordine è pensato per essere svolto **in sequenza**: ogni esercizio riusa e amplia ciò che hai visto nel precedente, fino al progetto finale che li integra tutti.

## Come preparare l'ambiente e far girare il codice

Ti serve Python 3.10 o superiore. Conviene lavorare in un **ambiente virtuale** isolato (come nella Parte 0), così le librerie di questo corso non interferiscono con altri progetti:

```python
# 1) crea e attiva un ambiente virtuale
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell)
# source .venv/bin/activate       # Linux / macOS

# 2) installa le librerie usate negli esercizi
pip install scikit-learn pandas numpy matplotlib

# 3) esegui un esercizio (dalla cartella 'esercizi')
python esercizio_1_regressione.py
```
> **NOTA**  
> Gli esercizi 1 e 2 usano dataset inclusi in scikit-learn (fetch_california_housing, load_breast_cancer); il primo li scarica una volta e li mette in cache. Gli esercizi 3, 4 e 5 generano i dati al volo in modo deterministico: nessun file esterno, risultati identici a ogni esecuzione.  
> Se vuoi vedere i grafici (esercizio 3) serve anche matplotlib; gli esercizi sono comunque completi anche solo da terminale.

## Richiamo lampo: il flusso ML in sei mosse

Prima di iniziare, tieni a mente lo schema che ritroverai in *ogni* esercizio. È la spina dorsale di qualsiasi progetto scikit-learn:

- **Dati**: caricare la matrice delle feature `X` e il target `y` (quando c'è).
- **Split**: separare *subito* training e test con `train_test_split`. Il test è “sacro”: non lo si guarda fino alla fine.
- **Preprocessing**: scaling delle numeriche, encoding delle categoriche. Si **impara solo sul training** (`fit`) e si **applica** anche al test (`transform`).
- **Addestramento**: `modello.fit(X_train, y_train)`.
- **Previsione**: `modello.predict(X_test)` (o `predict_proba` per le probabilità).
- **Valutazione**: confrontare le previsioni con la verità usando la **metrica adatta al problema**.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> L'API di scikit-learn è uniforme: ogni modello ha fit e predict, ogni trasformatore ha fit e transform. Imparato lo schema su un algoritmo, lo conosci per tutti. È lo stesso principio a oggetti visto nella Parte 1 (OOP) e lo StandardScaler non fa che automatizzare la standardizzazione che hai calcolato a mano in NumPy nella Parte 2.
> **ATTENZIONE**  
> Il peccato capitale del ML si chiama data leakage: lasciare che informazione del test “trapeli” nell'addestramento (per esempio facendo lo scaling su tutti i dati prima dello split). Gonfia i risultati e crea modelli che in produzione deludono. Le Pipeline dell'esercizio 4 e 5 lo prevengono per costruzione.


## Esercizi

1. [Esercizio 1 — Regressione: prevedere il prezzo delle case](esercizio_1_regressione/)
2. [Esercizio 2 — Classificazione binaria con matrice di confusione](esercizio_2_classificazione/)
3. [Esercizio 3 — Clustering: segmentare i clienti con K-Means](esercizio_3_clustering/)
4. [Esercizio 4 — Pipeline, ColumnTransformer e GridSearchCV](esercizio_4_pipeline_e_gridsearch/)
5. [Esercizio 5 — Progetto: churn dei clienti end-to-end](esercizio_5_progetto_churn/)

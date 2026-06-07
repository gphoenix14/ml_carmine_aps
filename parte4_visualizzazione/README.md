# Parte 4 — Visualizzazione dei dati

> **ESERCIZI GUIDATI**  
> Parte 4 - Visualizzazione dei dati  
> Cinque esercizi risolti passo dopo passo con Matplotlib e Seaborn
*Guida step by step dalla A alla Z - dal primo grafico al cruscotto completo*

**CyberMagister S.r.l.**

Formazione in Cybersecurity, AI/LLM e Sviluppo Software

Da Zero a Machine Learning e LLM con Python  -  Eserciziario della Parte 4

Indice

Come usare questo eserciziario

Questo fascicolo accompagna la **Parte 4 - Visualizzazione dei dati** del programma. Contiene **cinque esercizi** a difficoltà crescente, ciascuno risolto come una **guida passo dopo passo**: dal problema iniziale al codice finale, fino alla lettura critica del grafico ottenuto. L’obiettivo non è collezionare ricette, ma imparare a *scegliere il grafico giusto* e a *farlo parlare*.

I cinque esercizi coprono insieme tutto il modulo: i grafici fondamentali di Matplotlib (istogramma, boxplot, barre, linee, dispersione) e gli strumenti statistici di Seaborn (heatmap delle correlazioni), per culminare in un cruscotto che integra il tutto in una storia coerente.

**Com’è fatto ogni esercizio**

- **Obiettivo** e **Cosa imparerai**: in due righe, il traguardo e le competenze in gioco.
- **Passi numerati**: si parte da poche righe che funzionano e si raffina un pezzo alla volta. Ogni passo aggiunge *una* idea.
- **Soluzione completa**: lo script finale, pronto da copiare ed eseguire.
- **Output atteso**: l’immagine del grafico che devi ottenere, così puoi confrontarla con il tuo risultato.
- **Come leggere il grafico**: l’interpretazione, perché un grafico senza lettura è solo un disegno.
- **Sfide extra**: varianti per chi vuole spingersi oltre.
**Convenzioni grafiche**

> **Teoria.** Barra blu: i concetti da capire prima di scrivere codice.
> **Nota.** Barra arancione: note operative, scorciatoie e buone abitudini.
> **Attenzione.** Barra rossa: errori in cui si cade quasi sempre la prima volta.
> **Collegamento.** Barra verde: collegamenti al resto del corso (Pandas, scikit-learn, LLM).
> **Suggerimento.** Barra viola: suggerimenti per migliorare estetica e leggibilità dei grafici.
I riquadri grigi monospaziati contengono **codice eseguibile**: i commenti in verde spiegano cosa fa ogni riga.

**Come lavorare**

- Apri un **Jupyter Notebook** nella cartella di questo eserciziario (vedi *Strumenti* qui sotto).
- Per ogni esercizio, **prova a risolverlo da solo** seguendo i passi, *prima* di guardare la soluzione completa.
- Esegui, osserva, confronta con l’output atteso, poi leggi l’interpretazione.
- Solo alla fine, affronta le sfide extra. Sbagliare e correggere è parte essenziale dell’apprendimento.
**Strumenti necessari**

- **Python 3.12+** con le librerie del modulo. Installale (meglio in un ambiente virtuale, vedi Parte 0) con:
```python
pip install numpy pandas matplotlib seaborn jupyter
```
- I **dati** di lavoro: i file `dati_clienti.csv` e `vendite_mensili.csv` inclusi nella cartella. Se mancano, li rigeneri eseguendo lo script `genera_figure_esercizi.py` (vedi *Setup*).
> **Nota.** Le immagini di output atteso di questa dispensa sono prodotte dallo script genera_figure_esercizi.py incluso nella cartella, con lo stile grafico del corso. Il codice di ciascun esercizio è la versione didattica passo-passo: produce lo stesso grafico, con piccole differenze estetiche (colori, titolo) ininfluenti.
Setup: il dataset di lavoro

Tutti gli esercizi usano **lo stesso dataset**: i dati di **300 clienti** di un negozio (età, regione, canale di acquisto, reddito, spesa, ordini, soddisfazione) più una piccola serie delle **vendite mensili** dell’ultimo anno. Riutilizzare un unico dataset è didatticamente prezioso: vedrai come *gli stessi dati* rispondono a *domande diverse* con *grafici diversi*, esattamente come in una vera analisi esplorativa.

> **Teoria.** Useremo dati sintetici generati con NumPy, non scaricati dalla rete. Due vantaggi: sono riproducibili (un seed fisso garantisce che tu ottenga i nostri stessi numeri) e funzionano offline. La generazione richiama NumPy (Parte 2) e Pandas (Parte 3): un buon ripasso.
**1) Generare i dati (una sola volta)**

Esegui questo script una volta: crea i due file CSV nella cartella corrente. Non è necessario capirne ogni riga: il punto è *avere dati realistici* su cui disegnare. Concentrati pure sui grafici.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # seed fisso: dati sempre identici
N = 300

regione = rng.choice(["Nord", "Centro", "Sud", "Isole"], size=N, p=[0.40, 0.25, 0.25, 0.10])
canale  = rng.choice(["Negozio", "Online", "App"],        size=N, p=[0.45, 0.35, 0.20])

eta = rng.normal(42, 13, N).clip(18, 80).round().astype(int)             # distribuzione a campana
reddito = (18 + 0.45 * eta + rng.normal(0, 6, N)).clip(12, 90).round(1)   # migliaia di euro/anno

# ogni regione ha una capacità di spesa media diversa
offset = {"Nord": 1.20, "Centro": 1.05, "Sud": 0.88, "Isole": 0.82}
fattore = np.array([offset[r] for r in regione])

# spesa mensile: cresce col reddito, con una coda a destra (pochi grandi spenditori)
spesa = 50 + 4.0 * reddito * fattore + rng.normal(0, 35, N)
spesa = (spesa.clip(15, None) * rng.lognormal(0, 0.18, N)).round(2)

num_ordini = (1 + spesa / 55 + rng.normal(0, 1.1, N)).clip(1, None).round().astype(int)
soddisfazione = (5.5 + 0.011 * (spesa - spesa.mean()) + rng.normal(0, 1.3, N)).clip(1, 10).round(1)

df = pd.DataFrame({
    "eta": eta, "regione": regione, "canale": canale, "reddito": reddito,
    "spesa_mensile": spesa, "num_ordini": num_ordini, "soddisfazione": soddisfazione,
})
df.to_csv("dati_clienti.csv", index=False)
print(df.shape)        # (300, 7)

# piccola serie delle vendite totali per mese (in migliaia di euro)
mesi = ["Gen","Feb","Mar","Apr","Mag","Giu","Lug","Ago","Set","Ott","Nov","Dic"]
rng2 = np.random.default_rng(7)
vendite = (np.linspace(100, 140, 12)
           + np.array([0,-6,2,6,3,-2,-10,-18,5,10,20,42])
           + rng2.normal(0, 3.5, 12)).round(0)
pd.DataFrame({"mese": mesi, "vendite_k": vendite}).to_csv("vendite_mensili.csv", index=False)
```
**2) Caricare i dati negli esercizi**

Da qui in poi, ogni esercizio inizia caricando i dati già pronti. È il flusso tipico di Pandas (Parte 3):

```python
import pandas as pd
df = pd.read_csv("dati_clienti.csv")
df.head()
```
Le prime cinque righe del dataset:

> eta
**Le colonne in breve**

> Colonna
Promemoria: l’anatomia di un grafico

> **Teoria.** Matplotlib distingue due oggetti che useremo di continuo. La figure è l’intera area di disegno (il foglio). Gli axes sono il singolo grafico al suo interno, con i suoi assi, titolo ed etichette. Una figure può contenere più axes: è così che si costruiscono i cruscotti (Esercizio 5).
Il modo moderno e raccomandato di iniziare è `plt.subplots()`, che crea insieme la figure e uno o più axes e li restituisce:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))   # fig = il foglio,  ax = il grafico
ax.plot([1, 2, 3], [2, 4, 1])            # si disegna sull'oggetto ax
ax.set_title("Un grafico")               # titolo dell'ax
ax.set_xlabel("asse x"); ax.set_ylabel("asse y")
plt.show()                               # in un notebook la figura compare da sola
```
> **Nota.** Lavora sempre sugli oggetti (ax.plot, ax.set_title...) invece che sulle scorciatoie globali (plt.plot, plt.title). È più verboso ma molto più chiaro, e diventa indispensabile appena hai più di un grafico nella stessa figura.
> **Suggerimento.** Per salvare un grafico su file usa fig.savefig("nome.png", dpi=150, bbox_inches="tight"). Il parametro bbox_inches="tight" ritaglia i bordi bianchi in eccesso; dpi=150 dà una risoluzione adatta a slide e documenti.
**ESERCIZIO 1**     ** Base **


## Esercizi

1. [Esercizio 1 - Istogramma e boxplot di una variabile numerica](esercizio_1_istogramma_e_boxplot/)
2. [Esercizio 2 - Confronti e andamenti: grafico a barre e a linee](esercizio_2_barre_e_linee/)
3. [Esercizio 3 - Grafico a dispersione con colore per categoria](esercizio_3_grafico_dispersione/)
4. [Esercizio 4 - Heatmap delle correlazioni](esercizio_4_heatmap_correlazioni/)
5. [Esercizio 5 - Un cruscotto: la storia dei dati in quattro grafici](esercizio_5_cruscotto/)

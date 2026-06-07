# Esercizio 4 - Heatmap delle correlazioni

*Concetti: matrice di correlazione, coefficiente di Pearson, heatmap, mappe di colore divergenti, selezione delle feature.*

**Obiettivo**

Misurare *tutte* le relazioni lineari fra le variabili numeriche in un colpo solo, con una **mappa di calore** (heatmap) della matrice di correlazione, e individuare le coppie più legate.

**Cosa imparerai**

- Calcolare la matrice di correlazione con `df.corr()`.
- Visualizzarla con `sns.heatmap`, scegliendo una mappa di colore adatta e annotando i valori.
- Nascondere il triangolo ridondante con una **maschera**.
- Interpretare i valori e capire perché guidano la **selezione delle variabili** per un modello.
> **Teoria.** Il coefficiente di correlazione (di Pearson) misura quanto due variabili si muovono insieme in modo lineare: vale +1 (salgono insieme in perfetta retta), −1 (una sale, l’altra scende) o 0 (nessuna relazione lineare). La matrice di correlazione raccoglie il coefficiente di ogni coppia di variabili. La heatmap la traduce in colori, così le relazioni forti saltano all’occhio senza leggere numero per numero.

## Passo 1 - Calcolare la matrice di correlazione

Si selezionano solo le colonne numeriche (la correlazione non ha senso sulle categorie testuali) e si chiama `corr()`.

```python
import pandas as pd

df = pd.read_csv("dati_clienti.csv")
num = df[["eta", "reddito", "spesa_mensile", "num_ordini", "soddisfazione"]]
corr = num.corr()
print(corr.round(2))
```
> **Nota.** In alternativa, df.corr(numeric_only=True) calcola la correlazione su tutte le colonne numeriche del DataFrame, ignorando da solo quelle testuali.

## Passo 2 - La heatmap base

```python
import seaborn as sns
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, ax=ax)   # annot=True scrive i numeri nelle celle
plt.show()
```
È leggibile, ma migliorabile: la scala di colori di default non distingue bene i valori positivi dai negativi, e metà tabella è ridondante (è simmetrica).

## Passo 3 - Raffinare: colori divergenti, centro a zero, maschera

> **Teoria.** Per le correlazioni serve una mappa divergente (per esempio coolwarm): un colore per i valori positivi, un altro per i negativi, neutro intorno allo zero. Fissando center=0, vmin=-1, vmax=1 la scala diventa coerente e confrontabile. Poiché la matrice è simmetrica (la correlazione fra A e B è uguale a quella fra B e A), si nasconde metà tabella con una maschera per ridurre il rumore visivo.
```python
import numpy as np

mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # nasconde il triangolo superiore

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Matrice di correlazione")
plt.show()
```
**Soluzione completa**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dati_clienti.csv")
num = df[["eta", "reddito", "spesa_mensile", "num_ordini", "soddisfazione"]]
corr = num.corr()

mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # nasconde metà tabella (simmetrica)

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Matrice di correlazione delle variabili numeriche")

fig.tight_layout()
fig.savefig("ex4_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Output atteso**

![Output atteso](output_atteso.png)


*Più il colore è caldo, più la correlazione è positiva e forte.*

**Come leggere il grafico**

- **spesa_mensile e num_ordini: 0,75** — la correlazione più forte. Quasi ovvia: chi spende di più fa più ordini. Le relazioni evidenti sono un utile *controllo di coerenza* dei dati.
- **eta e reddito: 0,71** — i clienti più maturi tendono ad avere redditi più alti. Relazione forte.
- **reddito e spesa_mensile: 0,50** — la relazione moderata già osservata nello scatter dell’Esercizio 3.
- **soddisfazione**: correlata debolmente con tutto (0,15-0,39). Dipende evidentemente da fattori non presenti in tabella (qualità del servizio, resi...).
> **Attenzione.** Due avvertenze fondamentali. (1) La correlazione misura solo le relazioni lineari: due variabili legate da una curva a U possono avere correlazione ~0 pur essendo fortemente legate (è il monito del quartetto di Anscombe). (2) Correlazione non implica causalità. La heatmap è una guida che suggerisce dove guardare, non una conclusione.
> **Collegamento.** Questa mappa è il primo passo della selezione delle feature per il Machine Learning (Parte 5). Variabili molto correlate fra loro portano informazione ridondante; variabili correlate con il bersaglio da prevedere sono invece promettenti. La heatmap orienta queste scelte.
**Sfide extra**

**[Intermedio]  **Cambia mappa di colore in `cmap="vlag"` o `"RdBu_r"` e confronta la leggibilità. Quale distingue meglio positivi e negativi?

**[Avanzato]  **Usa `sns.clustermap(corr)` al posto di `heatmap`: raggruppa automaticamente le variabili simili. Quali finiscono vicine?

**[Avanzato]  **Calcola la correlazione **solo sui clienti del Nord** e confrontala con quella globale: le relazioni cambiano per sottogruppo?

**ESERCIZIO 5**     ** Progetto **

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> I dati (`dati_clienti.csv`) sono già presenti in questa cartella.

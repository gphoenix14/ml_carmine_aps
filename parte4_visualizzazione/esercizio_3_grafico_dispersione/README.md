# Esercizio 3 - Grafico a dispersione con colore per categoria

*Concetti: relazione fra due variabili, dispersione, codifica del colore (hue), Seaborn, retta di tendenza.*

**Obiettivo**

Verificare se chi guadagna di più spende di più: un grafico a **dispersione** (scatter) di `reddito` contro `spesa_mensile`. In più, **coloriamo** ogni punto in base alla regione per vedere se i gruppi si comportano diversamente. Faremo prima la versione Matplotlib, poi quella Seaborn in una riga.

**Cosa imparerai**

- Usare lo scatter per studiare la **relazione** tra due variabili numeriche.
- Codificare una **terza variabile** (la categoria) con il **colore** (`hue`).
- Confrontare l’approccio Matplotlib (un ciclo sui gruppi) con la concisione di Seaborn.
- Sovrapporre una **retta di tendenza** e leggere il coefficiente di correlazione.
> **Teoria.** Lo scatter disegna un punto per ogni osservazione, con una variabile sull’asse x e una sull’asse y. Serve a vedere se due grandezze sono legate: una nuvola che sale da sinistra a destra indica una relazione positiva, una che scende una negativa, una nuvola informe nessuna relazione. Il colore (hue) aggiunge una terza dimensione categorica senza un terzo asse.

## Passo 1 - Scatter base con Matplotlib

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dati_clienti.csv")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["reddito"], df["spesa_mensile"], alpha=0.6)
ax.set_xlabel("Reddito annuo (migliaia di euro)")
ax.set_ylabel("Spesa mensile (euro)")
plt.show()
```
> **Nota.** alpha=0.6 rende i punti semitrasparenti. Con tanti punti sovrapposti (overplotting) la trasparenza fa emergere le zone più dense, dove molti punti si accumulano.

## Passo 2 - Colorare per categoria: il modo Matplotlib

Matplotlib non sa colorare automaticamente per categoria: bisogna fare un ciclo sui gruppi e disegnare uno `scatter` per ciascuno. Funziona, ma è verboso.

```python
fig, ax = plt.subplots(figsize=(8, 5))
for regione, gruppo in df.groupby("regione"):
    ax.scatter(gruppo["reddito"], gruppo["spesa_mensile"], label=regione, alpha=0.7)
ax.legend(title="Regione")
ax.set_xlabel("Reddito annuo (migliaia di euro)"); ax.set_ylabel("Spesa mensile (euro)")
plt.show()
```

## Passo 3 - Lo stesso, in una riga con Seaborn

> **Teoria.** Seaborn lavora sopra Matplotlib e parla direttamente con i DataFrame di Pandas. Indichi il DataFrame (data), quali colonne sull’asse x e y, e quale colonna usare per il colore (hue): la legenda e i colori sono automatici. Una riga al posto di un ciclo.
```python
import seaborn as sns

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="reddito", y="spesa_mensile",
                hue="regione", hue_order=["Nord", "Centro", "Sud", "Isole"],
                alpha=0.85, ax=ax)
ax.set_xlabel("Reddito annuo (migliaia di euro)"); ax.set_ylabel("Spesa mensile (euro)")
plt.show()
```

## Passo 4 - Aggiungere la retta di tendenza e la correlazione

Per quantificare la relazione complessiva tracciamo la **retta di tendenza** (la retta che meglio segue la nuvola) e calcoliamo il **coefficiente di correlazione** r, che va da −1 a +1.

```python
import numpy as np

# coefficienti della retta che meglio approssima i punti (grado 1)
b, a = np.polyfit(df["reddito"], df["spesa_mensile"], 1)
xs = np.array([df["reddito"].min(), df["reddito"].max()])
ax.plot(xs, a + b * xs, color="black", ls="--", lw=2, label="tendenza")

r = df["reddito"].corr(df["spesa_mensile"])
ax.set_title(f"Reddito vs spesa mensile (r = {r:.2f})")
ax.legend(title="Regione")
```
**Soluzione completa**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dati_clienti.csv")

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="reddito", y="spesa_mensile",
                hue="regione", hue_order=["Nord", "Centro", "Sud", "Isole"],
                alpha=0.85, s=55, edgecolor="white", ax=ax)

# retta di tendenza globale
b, a = np.polyfit(df["reddito"], df["spesa_mensile"], 1)
xs = np.array([df["reddito"].min(), df["reddito"].max()])
ax.plot(xs, a + b * xs, color="black", ls="--", lw=2, label="tendenza globale")

r = df["reddito"].corr(df["spesa_mensile"])
ax.set_title(f"Reddito vs spesa mensile per regione (r = {r:.2f})")
ax.set_xlabel("Reddito annuo (migliaia di euro)"); ax.set_ylabel("Spesa mensile (euro)")
ax.legend(title="Regione")

fig.tight_layout()
fig.savefig("ex3_dispersione.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Output atteso**

![Output atteso](output_atteso.png)


*Reddito vs spesa, ogni colore una regione, con la retta di tendenza globale.*

**Come leggere il grafico**

- La nuvola **sale da sinistra a destra**: chi ha reddito più alto tende a spendere di più. La retta di tendenza conferma la direzione; il coefficiente **r = 0,50** indica una relazione positiva *moderata* (non perfetta: la spesa dipende anche da altro).
- I colori mostrano che i punti del **Nord** (in alto) e del **Sud** tendono a stare su livelli di spesa diversi anche a parità di reddito: è la stessa differenza vista a barre nell’Esercizio 2, qui letta cliente per cliente.
> **Attenzione.** Correlazione non è causalità. Che reddito e spesa salgano insieme non dimostra che l’uno causi l’altra: potrebbero dipendere entrambi da un terzo fattore (per esempio l’età). Lo scatter segnala una relazione; spiegarla richiede ragionamento, non solo il grafico.
> **Attenzione.** Con molti punti sovrapposti il grafico diventa una macchia indistinta (overplotting). Rimedi: trasparenza (alpha), punti più piccoli (s), oppure un grafico a densità (sns.kdeplot, hexbin).
> **Collegamento.** La forza di questa relazione la misureremo in modo sistematico nell’Esercizio 4 (heatmap). E relazioni come questa sono esattamente ciò che un modello di regressione (Parte 5) imparerà a sfruttare per prevedere la spesa dal reddito.
**Sfide extra**

**[Intermedio]  **Aggiungi una *quarta* dimensione: fai variare la **dimensione** dei punti in base a `num_ordini` con `size="num_ordini"` in `sns.scatterplot`.

**[Intermedio]  **Usa `sns.lmplot` per ottenere scatter e retta di regressione *separati per regione* (una retta per colore). Le pendenze sono simili?

**[Avanzato]  **Crea un `sns.pairplot(df, hue="regione")` su tre o quattro colonne numeriche: incrocia automaticamente tutte le coppie di variabili. Quali coppie mostrano la relazione più netta?

**ESERCIZIO 4**     ** Intermedio **

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> I dati (`dati_clienti.csv`) sono già presenti in questa cartella.

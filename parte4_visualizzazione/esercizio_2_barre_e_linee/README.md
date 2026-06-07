# Esercizio 2 - Confronti e andamenti: grafico a barre e a linee

*Concetti: barre per categorie, linee per il tempo, groupby, etichette sui valori, annotazioni.*

**Obiettivo**

Rispondere a due domande di business con i due grafici giusti: **dove** si spende di più (confronto fra le regioni, con un grafico a **barre**) e **quando** si vende di più (andamento nei dodici mesi, con un grafico a **linee**).

**Cosa imparerai**

- Quando usare le **barre** (categorie) e quando le **linee** (qualcosa che evolve in ordine, tipicamente il tempo).
- Aggregare i dati per categoria con `groupby()` di Pandas.
- Etichettare le barre con i valori (`bar_label`) e annotare un punto notevole (`annotate`).
> **Teoria.** Barre o linee? Le barre confrontano valori fra categorie distinte e senza ordine intrinseco (regioni, prodotti, canali): l’altezza è il confronto. Le linee mostrano come una quantità evolve lungo un asse continuo o ordinato, di solito il tempo: la pendenza è il messaggio. Usare la linea per categorie non ordinate suggerisce una continuità che non esiste: un errore concettuale.

## Passo 1 - Preparare i dati per le barre (groupby)

Per il grafico a barre ci serve **un valore per regione**: la spesa media. Lo otteniamo con `groupby`. Con `reindex` fissiamo l’ordine delle regioni (da Nord a Isole) invece di quello alfabetico.

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dati_clienti.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)
print(media_reg.round(0))
# Nord 222 | Centro 212 | Sud 168 | Isole 180
```

## Passo 2 - Il grafico a barre

```python
fig, ax = plt.subplots(figsize=(7, 4.5))
barre = ax.bar(media_reg.index, media_reg.values, color="steelblue", edgecolor="#1F4E79")
ax.bar_label(barre, fmt="%.0f", padding=3)        # scrive il valore sopra ogni barra
ax.set_title("Spesa media mensile per regione")
ax.set_xlabel("Regione"); ax.set_ylabel("Spesa media (euro)")
ax.margins(y=0.15)                                # un po' di spazio sopra le barre
plt.show()
```
> **Suggerimento.** Scrivere il valore sopra ogni barra con bar_label evita al lettore di stimare l’altezza a occhio sull’asse: il numero esatto è lì. Per i confronti, valuta anche di ordinare le barre dalla più alta alla più bassa (media_reg.sort_values(ascending=False)): rende il ranking immediato.

## Passo 3 - Preparare i dati per le linee (la serie mensile)

Il secondo grafico usa la serie delle vendite per mese, già pronta nel CSV. I mesi hanno un **ordine naturale** (Gen, Feb, ...): è il caso tipico della linea.

```python
dfm = pd.read_csv("vendite_mensili.csv")
print(dfm.head())
# mese vendite_k:  Gen 100 | Feb 99 | Mar 108 | Apr 114 | ...
```

## Passo 4 - Il grafico a linee, con un punto annotato

```python
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)

# evidenziamo il mese di picco
i_picco = dfm["vendite_k"].idxmax()
ax.annotate("picco di dicembre",
            xy=(i_picco, dfm["vendite_k"].iloc[i_picco]),
            xytext=(i_picco - 4.5, dfm["vendite_k"].iloc[i_picco] + 2),
            arrowprops=dict(arrowstyle="->", color="crimson"), color="crimson")

ax.set_title("Vendite totali per mese")
ax.set_xlabel("Mese"); ax.set_ylabel("Vendite (migliaia di euro)")
plt.show()
```
> **Nota.** I marker="o" mettono un pallino su ogni mese: utile quando i punti sono pochi e ben distinti. Con annotate si punta una freccia (xy) e si scrive un testo (in xytext): serve a guidare l’occhio sul dettaglio che conta.
**Soluzione completa**

```python
import pandas as pd
import matplotlib.pyplot as plt

df  = pd.read_csv("dati_clienti.csv")
dfm = pd.read_csv("vendite_mensili.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# --- barre: confronto fra categorie ---
barre = ax1.bar(media_reg.index, media_reg.values, color="steelblue", edgecolor="#1F4E79")
ax1.bar_label(barre, fmt="%.0f", padding=3)
ax1.set_title("Spesa media mensile per regione")
ax1.set_xlabel("Regione"); ax1.set_ylabel("Spesa media (euro)")
ax1.margins(y=0.15)

# --- linee: andamento nel tempo ---
ax2.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)
i_picco = dfm["vendite_k"].idxmax()
ax2.annotate("picco di dicembre",
             xy=(i_picco, dfm["vendite_k"].iloc[i_picco]),
             xytext=(i_picco - 4.5, dfm["vendite_k"].iloc[i_picco] + 2),
             arrowprops=dict(arrowstyle="->", color="crimson"), color="crimson")
ax2.set_title("Vendite totali per mese")
ax2.set_xlabel("Mese"); ax2.set_ylabel("Vendite (migliaia di euro)")

fig.tight_layout()
fig.savefig("ex2_barre_linee.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Output atteso**

![Output atteso](output_atteso.png)


*A sinistra il confronto fra regioni (barre); a destra l’andamento mensile (linee).*

**Come leggere il grafico**

- **Barre**: il Nord guida la spesa media (~222 euro), seguito dal Centro (~212). Sud (~168) e Isole (~180) restano sotto. È un confronto immediato fra categorie.
- **Linee**: le vendite partono piatte a inizio anno, hanno una leggera flessione estiva (luglio-agosto) e poi crescono con decisione verso fine anno, fino al **picco di dicembre** (~183 mila euro). È una stagionalità tipica del commercio al dettaglio.
> **Attenzione.** Quando l’asse y di un grafico a barre non parte da zero, le differenze appaiono esagerate: una barra alta il doppio di un’altra non significa il doppio del valore. Per le barre, parti sempre da zero (Matplotlib lo fa di default: non disabilitarlo).
> **Collegamento.** groupby(...).mean() è lo split-apply-combine della Parte 3: qui il suo risultato diventa direttamente l’altezza delle barre. Pandas e Matplotlib lavorano in coppia di continuo.
**Sfide extra**

**[Base]  **Ordina le barre dalla regione che spende di più a quella che spende di meno con `sort_values(ascending=False)`.

**[Intermedio]  **Trasforma le barre in **barre orizzontali** con `ax.barh()`: utile quando le etichette delle categorie sono lunghe. Cosa cambia negli assi?

**[Intermedio]  **Aggiungi al grafico a linee una seconda linea (es. una media mobile a 3 mesi con `dfm["vendite_k"].rolling(3).mean()`) e una `legend` per distinguerle.

**ESERCIZIO 3**     ** Intermedio **

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> I dati (`dati_clienti.csv`, `vendite_mensili.csv`) sono già presenti in questa cartella.

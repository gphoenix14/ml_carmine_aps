# Esercizio 5 - Un cruscotto: la storia dei dati in quattro grafici

*Concetti: composizione di più grafici, subplots, titolo generale, layout, narrazione dei dati.*

**Obiettivo**

Mettere insieme quanto imparato in un unico **cruscotto** (dashboard) di quattro grafici che, letti in sequenza, raccontano una **storia coerente** sui clienti. È il mini-progetto del modulo: non quattro grafici a caso, ma quattro risposte che si concatenano.

**Cosa imparerai**

- Disporre più grafici in una griglia con `plt.subplots(2, 2)`.
- Dare a ciascun riquadro un compito preciso dentro una narrazione.
- Curare la coerenza visiva: titolo generale, spaziatura, leggibilità.
- Esportare una figura composita pronta per una relazione.
> **Teoria.** Un cruscotto efficace non è una raccolta di grafici, ma un percorso di lettura. Si parte dalla domanda generale e si scende nel dettaglio, oppure si seguono le tappe di un ragionamento. Ogni riquadro deve avere uno scopo e un titolo che lo dichiari. La regola d’oro: se togliendo un grafico la storia non cambia, quel grafico è di troppo.

## Passo 1 - Progettare la storia

Prima il contenuto, poi il codice. Le nostre quattro domande, in ordine:

- **Come si distribuisce la spesa?** → istogramma (Esercizio 1).
- **Dove si spende di più?** → barre per regione (Esercizio 2).
- **Chi guadagna di più spende di più?** → dispersione reddito/spesa (Esercizio 3).
- **Quando si vende di più?** → linea dei mesi (Esercizio 2).
Quattro riquadri, una griglia 2×2: dal profilo del cliente tipico (1), al territorio (2), al legame reddito-spesa (3), fino alla stagionalità (4).

## Passo 2 - Creare la griglia 2×2

> **Teoria.** plt.subplots(2, 2) restituisce la figure e un array 2×2 di axes. Lo si può spacchettare in quattro nomi comodi. Poi si disegna su ciascun ax come negli esercizi precedenti: il codice è lo stesso, cambia solo l’oggetto su cui lo applichi.
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df  = pd.read_csv("dati_clienti.csv")
dfm = pd.read_csv("vendite_mensili.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
(ax1, ax2), (ax3, ax4) = axes      # spacchetto i quattro riquadri
```

## Passo 3 - Riempire i quattro riquadri

Si riusa il codice degli esercizi 1-3, applicato di volta in volta all’`ax` giusto.

```python
# 1) distribuzione della spesa
ax1.hist(df["spesa_mensile"], bins=25, color="steelblue", edgecolor="white")
ax1.axvline(df["spesa_mensile"].median(), color="crimson", ls="--", lw=2)
ax1.set_title("1. Come si distribuisce la spesa")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("N. clienti")

# 2) spesa media per regione
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)
b2 = ax2.bar(media_reg.index, media_reg.values, color="seagreen", edgecolor="#145A23")
ax2.bar_label(b2, fmt="%.0f", padding=2)
ax2.set_title("2. Dove si spende di più")
ax2.set_xlabel("Regione"); ax2.set_ylabel("Spesa media (euro)")
ax2.margins(y=0.18)

# 3) reddito vs spesa, colorato per regione
sns.scatterplot(data=df, x="reddito", y="spesa_mensile", hue="regione",
                hue_order=ordine, alpha=0.8, legend=False, ax=ax3)
ax3.set_title("3. Chi guadagna di più spende di più")
ax3.set_xlabel("Reddito (migliaia di euro)"); ax3.set_ylabel("Spesa mensile (euro)")

# 4) andamento mensile
ax4.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)
ax4.set_title("4. Quando si vende di più")
ax4.set_xlabel("Mese"); ax4.set_ylabel("Vendite (migliaia euro)")
ax4.tick_params(axis="x", labelrotation=45)
```

## Passo 4 - Titolo generale, layout, salvataggio

> **Teoria.** Un titolo generale (suptitle) tiene insieme i quattro riquadri sotto un unico messaggio. tight_layout (oppure constrained_layout=True alla creazione) sistema gli spazi evitando che titoli ed etichette si sovrappongano. Il parametro rect lascia in alto il posto per il titolo generale.
```python
fig.suptitle("Cruscotto clienti - una storia in quattro grafici",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])     # spazio in alto per il suptitle
fig.savefig("ex5_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Soluzione completa**

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df  = pd.read_csv("dati_clienti.csv")
dfm = pd.read_csv("vendite_mensili.csv")
ordine = ["Nord", "Centro", "Sud", "Isole"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
(ax1, ax2), (ax3, ax4) = axes

# 1) distribuzione della spesa (istogramma)
ax1.hist(df["spesa_mensile"], bins=25, color="steelblue", edgecolor="white")
ax1.axvline(df["spesa_mensile"].median(), color="crimson", ls="--", lw=2)
ax1.set_title("1. Come si distribuisce la spesa")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("N. clienti")

# 2) spesa media per regione (barre)
media_reg = df.groupby("regione")["spesa_mensile"].mean().reindex(ordine)
b2 = ax2.bar(media_reg.index, media_reg.values, color="seagreen", edgecolor="#145A23")
ax2.bar_label(b2, fmt="%.0f", padding=2)
ax2.set_title("2. Dove si spende di più")
ax2.set_xlabel("Regione"); ax2.set_ylabel("Spesa media (euro)")
ax2.margins(y=0.18)

# 3) reddito vs spesa (dispersione con colore)
sns.scatterplot(data=df, x="reddito", y="spesa_mensile", hue="regione",
                hue_order=ordine, alpha=0.8, legend=False, ax=ax3)
ax3.set_title("3. Chi guadagna di più spende di più")
ax3.set_xlabel("Reddito (migliaia di euro)"); ax3.set_ylabel("Spesa mensile (euro)")

# 4) andamento mensile (linea)
ax4.plot(dfm["mese"], dfm["vendite_k"], color="darkorange", marker="o", lw=2)
ax4.set_title("4. Quando si vende di più")
ax4.set_xlabel("Mese"); ax4.set_ylabel("Vendite (migliaia euro)")
ax4.tick_params(axis="x", labelrotation=45)

fig.suptitle("Cruscotto clienti - una storia in quattro grafici",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("ex5_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Output atteso**

![Output atteso](output_atteso.png)


*Quattro grafici, una sola storia: profilo, territorio, relazione, stagionalità.*

**La storia che il cruscotto racconta**

Ecco l’interpretazione che accompagna il cruscotto: ogni progetto di visualizzazione deve avere un testo così, perché i grafici *mostrano* ma non *concludono*.

- **(1) Il cliente tipico** spende cifre medie con una coda di grandi spenditori: la spesa tipica (mediana) va letta più della media.
- **(2) Il territorio conta**: Nord e Centro spendono in media più di Sud e Isole. Una leva per decidere dove concentrare promozioni o aperture.
- **(3) Reddito e spesa salgono insieme** (relazione moderata): il reddito è un predittore utile ma non l’unico fattore.
- **(4) La domanda è stagionale**, con un forte picco di dicembre: scorte e campagne vanno pianificate per tempo.
Conclusione: la spesa cresce col reddito ed è più alta al Nord; la fine dell’anno è il momento chiave. Quattro grafici, un messaggio azionabile.

> **Nota.** Per cruscotti più complessi, constrained_layout=True (passato a plt.subplots) gestisce gli spazi meglio di tight_layout. Per griglie irregolari (un grafico largo sopra, due stretti sotto) si usa fig.add_gridspec / GridSpec.
> **Collegamento.** Lo stesso identico cruscotto, reso interattivo e pubblicato come pagina web in poche righe, è ciò che offrono Streamlit e Gradio (Parte 8): il ponte tra l’analisi e l’utente finale.
**Sfide extra**

**[Progetto]  **Aggiungi un **quinto riquadro** con la heatmap dell’Esercizio 4, usando una griglia 2×3 o un `GridSpec` asimmetrico.

**[Progetto]  **Rendi il cruscotto una funzione `crea_cruscotto(df)` che accetta un DataFrame qualsiasi con le stesse colonne: ora puoi rigenerarlo su dati aggiornati con una sola chiamata.

**[Avanzato]  **Esporta il cruscotto anche in **PDF vettoriale** (`fig.savefig("cruscotto.pdf")`): ingrandendolo, il testo resta nitido. Perché, rispetto al PNG?

Hai finito: cosa porti a casa

Hai attraversato l’intera cassetta degli attrezzi della visualizzazione, dal singolo grafico al cruscotto. Facciamo il punto.

**Checklist delle competenze**

- So creare figure e assi con `plt.subplots` e disegnare sugli oggetti `ax`.
- So scegliere il grafico giusto: **istogramma/boxplot** per una distribuzione, **barre** per confronti fra categorie, **linee** per andamenti nel tempo, **dispersione** per relazioni fra due variabili.
- So usare **Seaborn** per colorare per categoria (`hue`) e per la **heatmap** delle correlazioni.
- So rifinire un grafico: titoli, etichette, legende, colori, annotazioni e salvataggio su file.
- So **comporre più grafici** in un cruscotto e, soprattutto, **interpretarli** a parole.
**Il principio da non dimenticare**

> **Teoria.** La visualizzazione non è l’ultimo passo decorativo: è uno strumento di pensiero. Si visualizza per esplorare (capire i dati mentre li si analizza) e per comunicare (convincere un pubblico). Un grafico senza una lettura è un disegno; una lettura senza un grafico è un’opinione. Insieme, sono evidenza.
> **Collegamento.** Prossima tappa, la Parte 5 - scikit-learn. La visualizzazione ti accompagnerà a ogni passo: per scegliere le variabili (le heatmap di oggi), per diagnosticare un modello (curve di apprendimento) e per analizzare i suoi errori. Saper guardare i dati è il presupposto per saperli modellare.
*Fine degli esercizi della Parte 4 - Visualizzazione dei dati*

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> I dati (`dati_clienti.csv`, `vendite_mensili.csv`) sono già presenti in questa cartella.

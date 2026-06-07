# Esercizio 1 - Istogramma e boxplot di una variabile numerica

*Concetti: distribuzione, figure/axes, istogramma, boxplot, media vs mediana, valori anomali.*

**Obiettivo**

Capire come si distribuisce la **spesa mensile** dei 300 clienti: dove si concentra, quanto è dispersa, se ci sono clienti anomali. Lo faremo con due grafici complementari affiancati: un **istogramma** e un **boxplot**.

**Cosa imparerai**

- Creare una figura con più grafici affiancati con `plt.subplots(1, 2)`.
- Disegnare un istogramma con `ax.hist()` e scegliere il numero di intervalli (`bins`).
- Disegnare e *leggere* un boxplot: mediana, quartili, baffi e valori anomali.
- Distinguere **media** e **mediana** e capire cosa ci dice la loro differenza.
> **Teoria.** Un istogramma mostra la forma di una variabile numerica: si divide l’intervallo dei valori in fasce (i bins) e si conta quanti dati cadono in ciascuna. Risponde a: i valori sono concentrati o sparsi? simmetrici o sbilanciati? c’è un solo picco o più di uno?

## Passo 1 - Caricare i dati e dare un’occhiata

Prima di disegnare, si guardano sempre i numeri. Il metodo `describe()` di Pandas riassume la variabile:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dati_clienti.csv")
print(df["spesa_mensile"].describe())
# count 300 | mean ~202 | std ~68 | min ~38 | 25% ~156 | 50% ~193 | 75% ~236 | max ~429
```
Già da qui notiamo qualcosa: la **media (~202)** è più alta della **mediana (~193)**. Quando la media supera la mediana, di solito la distribuzione ha una *coda a destra*: pochi valori molto grandi tirano su la media. L’istogramma ce lo confermerà.

## Passo 2 - Il primo istogramma (versione minima)

Partiamo dal minimo indispensabile: creare un `ax` e chiamare `hist()`.

```python
fig, ax = plt.subplots()
ax.hist(df["spesa_mensile"])
plt.show()
```
Funziona, ma è spoglio: niente titolo, niente etichette, e il numero di barre (default 10) è arbitrario. Raffiniamo.

## Passo 3 - Raffinare: bins, etichette, media e mediana

> **Teoria.** Il parametro bins controlla quante fasce usare. Troppo poche appiattiscono i dettagli; troppe fanno sembrare la distribuzione frastagliata e rumorosa. Per ~300 dati, 20-30 bins sono un buon punto di partenza: prova a cambiarli e osserva.
```python
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(df["spesa_mensile"], bins=25, color="steelblue", edgecolor="white")

# due linee verticali di riferimento
media = df["spesa_mensile"].mean()
mediana = df["spesa_mensile"].median()
ax.axvline(media,   color="crimson",  ls="--", lw=2, label=f"media = {media:.0f} euro")
ax.axvline(mediana, color="seagreen", ls="-",  lw=2, label=f"mediana = {mediana:.0f} euro")

ax.set_title("Distribuzione della spesa mensile")
ax.set_xlabel("Spesa mensile (euro)")
ax.set_ylabel("Numero di clienti")
ax.legend()
plt.show()
```
> **Nota.** edgecolor="white" separa le barre con un sottile bordo bianco: un dettaglio che rende l’istogramma molto più leggibile. axvline traccia una linea verticale; ls è lo stile ("--" tratteggiata), lw lo spessore.

## Passo 4 - Affiancare un boxplot

> **Teoria.** Il boxplot riassume la distribuzione in cinque numeri. La scatola va dal primo quartile Q1 (25% dei dati sotto) al terzo quartile Q3 (75% sotto); la linea interna è la mediana. L’altezza della scatola è lo scarto interquartile (IQR = Q3 − Q1). I baffi si estendono fino a 1,5 volte l’IQR; i punti oltre i baffi sono valori anomali (outlier), candidati a un controllo.
Mettiamo istogramma e boxplot nella stessa figura con `subplots(1, 2)`. Il parametro `width_ratios` rende l’istogramma più largo del boxplot.

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5),
                               gridspec_kw={"width_ratios": [2, 1]})

# istogramma a sinistra
ax1.hist(df["spesa_mensile"], bins=25, color="steelblue", edgecolor="white")
ax1.set_title("Istogramma")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("Numero di clienti")

# boxplot a destra
ax2.boxplot(df["spesa_mensile"], patch_artist=True,
            boxprops=dict(facecolor="#EAF1FB"),
            medianprops=dict(color="crimson", linewidth=2))
ax2.set_title("Boxplot")
ax2.set_ylabel("Spesa mensile (euro)")
ax2.set_xticklabels(["tutti i clienti"])
plt.show()
```

## Passo 5 - Salvare la figura

Per inserire il grafico in una relazione o in una slide, salvalo su file:

```python
fig.savefig("ex1_distribuzione.png", dpi=150, bbox_inches="tight")
```
**Soluzione completa**

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dati_clienti.csv")
spesa = df["spesa_mensile"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5),
                               gridspec_kw={"width_ratios": [2, 1]})

# --- istogramma: la forma della distribuzione ---
ax1.hist(spesa, bins=25, color="steelblue", edgecolor="white")
ax1.axvline(spesa.mean(),   color="crimson",  ls="--", lw=2, label=f"media = {spesa.mean():.0f} euro")
ax1.axvline(spesa.median(), color="seagreen", ls="-",  lw=2, label=f"mediana = {spesa.median():.0f} euro")
ax1.set_title("Distribuzione della spesa mensile")
ax1.set_xlabel("Spesa mensile (euro)"); ax1.set_ylabel("Numero di clienti")
ax1.legend()

# --- boxplot: cinque numeri e valori anomali ---
ax2.boxplot(spesa, patch_artist=True,
            boxprops=dict(facecolor="#EAF1FB"),
            medianprops=dict(color="crimson", linewidth=2))
ax2.set_title("Boxplot")
ax2.set_ylabel("Spesa mensile (euro)")
ax2.set_xticklabels(["tutti i clienti"])

fig.tight_layout()
fig.savefig("ex1_distribuzione.png", dpi=150, bbox_inches="tight")
plt.show()
```
**Output atteso**

![Output atteso](output_atteso.png)


*Istogramma (con media e mediana) e boxplot della spesa mensile.*

**Come leggere il grafico**

- **Forma**: una collina con il picco intorno ai 150-200 euro e una **coda a destra**. La maggior parte dei clienti spende cifre medie; pochi spendono molto.
- **Media vs mediana**: la media (linea rossa, ~202) sta a *destra* della mediana (linea verde, ~193). È la firma tipica della coda a destra: i grandi spenditori alzano la media più della mediana. La mediana è quindi un indicatore più *robusto* della spesa tipica.
- **Boxplot**: la scatola (~156-236 euro) racchiude la metà centrale dei clienti. I pallini oltre il baffo superiore (sopra ~357 euro) sono gli **outlier**: circa 8 clienti che spendono molto più degli altri.
> **Attenzione.** Gli outlier non sono automaticamente errori da buttare: qui sono clienti reali molto preziosi. Prima di eliminarli, chiediti sempre perché esistono. A volte sono lo scopo stesso dell’analisi.
> **Collegamento.** È il senso del modulo (sezione 4.1): le statistiche da sole (media, deviazione) nascondono la forma. Distribuzioni con la stessa media possono essere completamente diverse. Solo il grafico la rivela: è il celebre insegnamento del quartetto di Anscombe.
**Sfide extra**

**[Base]  **Rifai istogramma e boxplot per la colonna `eta`. La distribuzione è simmetrica o sbilanciata? Media e mediana coincidono?

**[Intermedio]  **Disegna nello stesso `ax` due istogrammi sovrapposti della `spesa_mensile`, uno per il canale `Online` e uno per `Negozio`, usando `alpha=0.5` per la trasparenza e una `legend`. Chi spende di più?

**[Intermedio]  **Sostituisci l’istogramma con `ax.hist(..., density=True)` e sovrapponi la curva di densità di Seaborn con `sns.kdeplot`. Cosa cambia sull’asse y?

**ESERCIZIO 2**     ** Base **

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> I dati (`dati_clienti.csv`) sono già presenti in questa cartella.

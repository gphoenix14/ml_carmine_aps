# Esercizio 3 — Clustering: segmentare i clienti con K-Means

> SCHEDA ESERCIZIO  ·  livello INTERMEDIO  
> Concetti Parte 5: 5.1 (non supervisionato), 5.4 (scaling), 5.7 (K-Means, metodo del gomito, PCA)  
> Dataset: Clienti sintetici riproducibili: 360 clienti, 4 variabili (età, reddito, spesa, acquisti)  
> Cosa imparerai: raggruppare senza etichette, scegliere k con gomito e silhouette, visualizzare con la PCA  
> File soluzione: esercizi/esercizio_3_clustering.py
**Il problema.** Un'azienda ha dati sui clienti ma **nessuna etichetta**: non sa a priori in quanti “tipi” si dividano. Vuole scoprirne i **segmenti** per personalizzare le offerte. È **apprendimento non supervisionato**: non prevediamo un target, cerchiamo *struttura* nei dati. Useremo **K-Means**, che partiziona i clienti in `k` gruppi minimizzando la distanza dai centri.

## Soluzione passo per passo

### Passo 1 — Costruire un dataset clienti realistico

Generiamo clienti da **tre profili nascosti** (che fingiamo di non conoscere): giovani attivi, famiglie prudenti, alto reddito. Il seme rende tutto riproducibile. Lo scopo dell'esercizio sarà *riscoprire* questi gruppi senza usarne la conoscenza.

```python
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
def gruppo(n, eta, reddito, spesa, freq):
    out = np.column_stack([rng.normal(*eta, n), rng.normal(*reddito, n),
                           rng.normal(*spesa, n), rng.normal(*freq, n)])
    out[:, 0] = np.clip(np.round(out[:, 0]), 18, 80)   # eta intera
    out[:, 3] = np.clip(np.round(out[:, 3]), 1, None)  # acquisti >= 1
    return out
A = gruppo(120, (26,4), (24000,4000), (4200,600), (28,5))
B = gruppo(150, (45,8), (38000,6000), (1500,400), (8,3))
C = gruppo(90,  (52,7), (95000,12000), (8800,1500), (15,4))
clienti = pd.DataFrame(np.vstack([A,B,C]),
    columns=["eta","reddito","spesa_annua","acquisti_anno"])
print(clienti.describe().round(0).to_string())
```
*Output reale*

*Output:*
```text
         eta   reddito  spesa_annua  acquisti_anno
count  360.0     360.0        360.0          360.0
mean    40.0   47198.0       4217.0           17.0
std     12.0   28749.0       3030.0            9.0
min     18.0   15411.0        431.0            1.0
max     69.0  122380.0      12866.0           41.0
```

### Passo 2 — Scaling (obbligatorio per le distanze)

K-Means ragiona per **distanze**. Senza scaling, il `reddito` (decine di migliaia) schiaccerebbe completamente l'`eta` (decine): la distanza sarebbe di fatto il solo reddito. Lo `StandardScaler` mette tutte le variabili sullo stesso piano.

```python
X = StandardScaler().fit_transform(clienti)
```
> **ATTENZIONE**  
> Dimenticare lo scaling è l'errore numero uno nel clustering. Con variabili su scale diverse, i gruppi trovati rifletteranno solo la variabile con i numeri più grandi, non la struttura reale dei dati.

### Passo 3 — Scegliere k: gomito e silhouette

Quanti gruppi? Proviamo `k` da 2 a 6 e guardiamo due indizi. L'**inertia** (somma delle distanze dai centri) cala sempre all'aumentare di `k`: cerchiamo il “gomito”, il punto oltre cui migliora poco. Il **silhouette score** (da -1 a 1) misura quanto i gruppi sono separati e compatti: più alto è meglio.

```python
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_)
    print(f" k={k} | inertia={km.inertia_:7.1f} | silhouette={sil:.3f}")
```
*Output reale*

*Output:*
```text
k | inertia | silhouette
2 |   734.9 | 0.521
3 |   222.9 | 0.660
4 |   181.2 | 0.533
5 |   159.7 | 0.425
6 |   138.7 | 0.333
```
Da `k=2` a `k=3` l'inertia crolla (da 735 a 223): è il **gomito**. E il **silhouette è massimo proprio a k=3** (0,660). Entrambi gli indizi puntano a **tre gruppi** — esattamente i tre profili che avevamo nascosto. Bel risultato: il metodo ha funzionato.

### Passo 4 — Il clustering finale

```python
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
clienti["segmento"] = km.labels_
print(clienti["segmento"].value_counts().sort_index().to_dict())
```
*Output reale*

*Output:*
```text
{0: 151, 1: 90, 2: 119}
```

### Passo 5 — Interpretare i segmenti

I numeri dei cluster (0, 1, 2) sono **arbitrari**: vanno interpretati guardando il **profilo medio** di ciascuno, tornando ai valori originali (non scalati).

```python
print(clienti.groupby("segmento").mean().round(0).to_string())
```
*Output reale*

*Output:*
```text
           eta  reddito  spesa_annua  acquisti_anno
segmento
0         44.0  37742.0       1487.0            8.0
1         52.0  93909.0       8762.0           15.0
2         26.0  23870.0       4244.0           28.0
```
Ora i segmenti “parlano”: **0** = adulti, reddito medio, spesa bassa, pochi acquisti (prudenti); **1** = maturi, reddito alto, spesa molto alta (clienti **premium**); **2** = giovani, reddito basso ma **tanti acquisti** e spesa discreta (attivi/fedeli). Sono indicazioni azionabili per il marketing.

> **NOTA**  
> Il clustering non dà nomi né verità: dà gruppi. Sei tu, con la conoscenza del dominio, a interpretarli e a decidere se sono utili. Lo stesso K-Means su altri dati potrebbe produrre gruppi privi di senso pratico: è uno strumento esplorativo.

### Passo 6 — Visualizzare in 2D con la PCA

Abbiamo 4 dimensioni: impossibili da disegnare. La **PCA** le comprime in 2 “componenti principali” che conservano più variabilità possibile, così possiamo vedere i gruppi su un piano.

```python
proj = PCA(n_components=2, random_state=42).fit_transform(X)
# con Matplotlib:
# plt.scatter(proj[:, 0], proj[:, 1], c=km.labels_, cmap="viridis")
```
*Output reale*

*Output:*
```text
Varianza spiegata dalle 2 componenti: [0.56 0.36]  (somma 92.1%)
```
Le due componenti trattengono il **92%** dell'informazione: la proiezione è molto fedele. Disegnandola, i tre gruppi appaiono ben separati. La PCA è utilissima sia per *vedere* i cluster sia per *accelerare* i modelli riducendo le dimensioni.

### Passo 7 — Assegnare un nuovo cliente

Un cliente nuovo va prima **scalato con lo stesso scaler**, poi assegnato al cluster più vicino con `predict`. Lo costruiamo come `DataFrame` con le **stesse colonne** del training: così lo scaler non emette avvisi sui nomi delle feature.

```python
colonne = ["eta", "reddito", "spesa_annua", "acquisti_anno"]
nuovo = pd.DataFrame([[24, 23000, 4500, 30]], columns=colonne)
scaler = StandardScaler().fit(clienti[colonne])
print("Segmento:", int(km.predict(scaler.transform(nuovo))[0]))
```
*Output reale*

*Output:*
```text
Segmento: 2
```
Un 24enne con reddito basso e molti acquisti finisce nel segmento **2** (giovani attivi): coerente con il suo profilo.

> **ERRORI COMUNI DA EVITARE**  
> Niente scaling: il clustering rifletterà solo la variabile con i numeri più grandi.  
> Scegliere k a caso: usa gomito + silhouette, non l'intuizione.  
> Dimenticare `n_init`: K-Means parte da centri casuali; con n_init=10 ripete e tiene il risultato migliore, più stabile.  
> Trattare i numeri dei cluster come categorie ordinate: 0,1,2 sono solo etichette, non un ordinamento.  
> Passare un array senza nomi a uno scaler addestrato su un DataFrame: scatena un UserWarning sui nomi delle feature. Usa un DataFrame con le stesse colonne (come nel Passo 7).

## Cosa hai imparato

- La differenza tra apprendimento **supervisionato** e **non supervisionato** in pratica.
- A scegliere il numero di gruppi `k` con **metodo del gomito** e **silhouette**.
- A **interpretare** i cluster dai profili medi e a **visualizzarli** con la **PCA**.
> **PROVA TU (ESTENSIONI)**  
> Genera lo scatter PCA colorato per segmento con Matplotlib e salvalo come immagine.  
> Prova k=4 e k=5: i nuovi gruppi hanno senso o spezzano artificialmente quelli buoni?  
> Sostituisci K-Means con DBSCAN: trova lo stesso numero di gruppi? Come gestisce gli outlier?

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

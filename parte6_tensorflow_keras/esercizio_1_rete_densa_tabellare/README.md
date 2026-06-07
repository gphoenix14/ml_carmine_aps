# Esercizio 1 — Rete densa per classificazione binaria su dati tabellari

> Livello
**Obiettivo. **Costruire la prima rete neurale completa per decidere se una massa mammaria è benigna o maligna a partire da 30 misure numeriche. È il classico problema di classificazione binaria su dati tabellari. Alla fine confronteremo la rete con due modelli di scikit-learn (regressione logistica e random forest) per capire, concretamente, quando il deep learning conviene e quando no.

**Cosa imparerai**

- Il **ciclo completo** di una rete in Keras: dati → split → scaling → costruzione → compilazione → addestramento → valutazione.
- Perché su una rete neurale lo **scaling delle feature** non è opzionale ma quasi obbligatorio.
- Come scegliere **ultimo strato, perdita e metrica** per un problema binario.
- A leggere un `classification_report` e a confrontare onestamente modelli diversi sullo **stesso** insieme di test.

## Il problema e i dati

Il dataset **Breast Cancer Wisconsin** raccoglie 30 caratteristiche numeriche calcolate da immagini di nuclei cellulari (raggio medio, texture, perimetro, area, ...). Ogni riga è un caso clinico; l'etichetta `y` vale **0 = maligno** oppure **1 = benigno**. Le classi non sono perfettamente bilanciate (212 maligni, 357 benigni): ne terremo conto usando uno split stratificato.

**Collegamento. **Questo è lo stesso tipo di dato tabellare della Parte 5: una matrice `X` di feature e un vettore target `y`. L'unica novità è il modello. Riusiamo perciò gli strumenti già noti di scikit-learn (`train_test_split`, `StandardScaler`) e cambiamo solo il «motore» che apprende.

## Procedura passo dopo passo

- **Importa le librerie e fissa il seme casuale.** Caricare tutto in cima rende lo script leggibile; fissare il seme rende i risultati ripetibili.
```python
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)
```
- **Carica e ispeziona i dati.** Prima di modellare, si guarda sempre la forma dei dati e l'equilibrio delle classi.
```python
dati = load_breast_cancer()
X, y = dati.data, dati.target          # X: (569, 30) ; y: 0=maligno, 1=benigno
print("Forma di X:", X.shape)
print("Conteggio classi:", np.bincount(y))      # [212 357]
```
`X.shape` è `(569, 30)`: 569 campioni, 30 feature. Il numero di feature (30) sarà la dimensione dell'ingresso della rete.

- **Separa addestramento e test, in modo stratificato.** Il test è sacro: la rete non lo vedrà mai durante l'addestramento. `stratify=y` mantiene la stessa proporzione di classi nei due insiemi.
```python
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```
- **Standardizza le feature.** Le reti sono molto sensibili alla scala degli ingressi: una feature in migliaia dominerebbe una in decimali. Si impara media e deviazione **solo** dal training e si applicano anche al test.
```python
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)      # impara media/deviazione SOLO dal train
X_te = scaler.transform(X_te)          # applica gli stessi parametri al test
```
**Attenzione. **Fare `fit_transform` anche sul test sarebbe **data leakage**: informazione del test entrerebbe nell'addestramento, gonfiando i risultati. Sul test si chiama solo `transform`.

- **Costruisci la rete densa.** Un ingresso a 30 valori, due strati nascosti con attivazione `relu`, e un singolo neurone di uscita con `sigmoid` che produce la probabilità di appartenere alla classe 1 (benigno).
```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_tr.shape[1],)),   # 30 feature in ingresso
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid'),  # 1 neurone -> probabilita
])
model.summary()
```
`model.summary()` stampa gli strati e il numero di parametri (qui poche centinaia): un'abitudine utile per verificare che la rete abbia la forma attesa.

- **Compila il modello.** Si scelgono l'ottimizzatore (`adam`, ottimo valore di default), la perdita adatta al problema binario (`binary_crossentropy`) e la metrica da monitorare (`accuracy`).
```python
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
```
- **Addestra.** `validation_split=0.2` mette da parte il 20% del training come validazione, per sorvegliare l'overfitting. `history` conserva le curve epoca per epoca.
```python
history = model.fit(X_tr, y_tr,
                    epochs=60, batch_size=16,
                    validation_split=0.2, verbose=0)
```
- **Valuta sul test.** Si misura l'accuratezza sui dati mai visti, poi si trasformano le probabilità in classi con la soglia 0.5 e si stampa il report completo (precision, recall, F1 per classe).
```python
loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f"Accuratezza sul test (Keras): {acc:.3f}")

proba = model.predict(X_te, verbose=0).ravel()    # probabilita in [0, 1]
pred = (proba >= 0.5).astype(int)                  # soglia 0.5 -> classe 0/1
print(classification_report(y_te, pred, target_names=dati.target_names))
```
- **Confronta con due modelli scikit-learn**, addestrati e valutati sugli **stessi** dati già scalati. È l'unico confronto onesto.
```python
logr = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_tr, y_tr)
print("Regressione logistica:", round(logr.score(X_te, y_te), 3))
print("Random forest        :", round(rf.score(X_te, y_te), 3))
```
- **Disegna le curve di apprendimento** per vedere come perdita di training e di validazione evolvono nel tempo.
```python
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='perdita train')
plt.plot(history.history['val_loss'], label='perdita validazione')
plt.xlabel('epoca'); plt.ylabel('perdita (binary crossentropy)')
plt.title('Rete densa su Breast Cancer'); plt.legend(); plt.tight_layout()
plt.show()
```
**Soluzione completa**

Il programma completo, pronto da copiare in un file `es1_breast_cancer.py` ed eseguire dall'inizio alla fine:

```python
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)

# 1-2. Dati
dati = load_breast_cancer()
X, y = dati.data, dati.target
print("Forma di X:", X.shape, "| classi:", np.bincount(y))

# 3. Split stratificato
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scaling (fit solo sul train)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

# 5. Rete densa
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_tr.shape[1],)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid'),
])

# 6. Compilazione
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 7. Addestramento
history = model.fit(X_tr, y_tr, epochs=60, batch_size=16,
                    validation_split=0.2, verbose=0)

# 8. Valutazione
loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f"Accuratezza sul test (Keras): {acc:.3f}")
proba = model.predict(X_te, verbose=0).ravel()
pred = (proba >= 0.5).astype(int)
print(classification_report(y_te, pred, target_names=dati.target_names))

# 9. Confronto con scikit-learn
logr = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_tr, y_tr)
print("Regressione logistica:", round(logr.score(X_te, y_te), 3))
print("Random forest        :", round(rf.score(X_te, y_te), 3))

# 10. Curve
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='perdita train')
plt.plot(history.history['val_loss'], label='perdita validazione')
plt.xlabel('epoca'); plt.ylabel('perdita (binary crossentropy)')
plt.title('Rete densa su Breast Cancer'); plt.legend(); plt.tight_layout()
plt.show()
```
***Output atteso (valori indicativi):***

`Forma di X: (569, 30) | classi: [212 357]`

`Accuratezza sul test (Keras): 0.956        (la rete varia ~0.93-0.97 tra i run)`

`              precision    recall  f1-score   support`

`   malignant       0.93      0.95      0.94        42`

`      benign       0.97      0.96      0.97        72`

`    accuracy                           0.96       114`

`Regressione logistica: 0.982`

`Random forest        : 0.947`

## Cosa osservare e interpretare

- Tutti e tre i modelli si collocano **intorno al 95–98%** di accuratezza: il problema è «facile» e ben separabile, e la rete non vince per distacco. I numeri esatti oscillano di qualche decimo tra un'esecuzione e l'altra (vedi la nota sulla riproducibilità): è normale per una rete neurale.
- La **regressione logistica** spesso pareggia o supera la rete, pur essendo enormemente più semplice e veloce. È la lezione chiave della sezione 6.1.
- Sulle curve, la perdita di training scende dolcemente; se quella di validazione iniziasse a risalire, sarebbe il segnale di overfitting (tema dell'Esercizio 3).
*Output:*
```text
La morale. Su dati tabellari piccoli e strutturati, i metodi classici della Parte 5 (e ancor più il gradient boosting della Parte 8) restano competitivi o superiori al deep learning, a costi molto inferiori. Il deep learning dà il meglio su dati non strutturati e abbondanti (immagini, testo), come vedremo dagli esercizi successivi. «Usare una rete» non è mai di per sé la risposta giusta: lo è solo quando ripaga.
```
**Errori comuni. ****Dimenticare lo scaling**: senza `StandardScaler` la rete converge lentamente o male, mentre gli alberi (random forest) ne sono insensibili. È spesso il motivo di una rete «che non impara».

**Combinazione sbagliata di uscita e perdita**: per un problema binario si usa **1 neurone con **`sigmoid`** e **`binary_crossentropy`. Usare `softmax` con `categorical_crossentropy` qui è un errore concettuale (serve per il multiclasse).

**Forma di y errata**: con un'uscita `sigmoid`, `y` deve essere un vettore `(n,)` di 0 e 1, non una matrice one-hot.

**Valutare sul training**: misurerebbe la memoria, non la capacità di generalizzare. Si valuta sempre sul test messo da parte.

**Sfide extra**

- Aggiungi un `tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)` e osserva a quale epoca si ferma davvero l'addestramento.
- Sostituisci `StandardScaler` con `MinMaxScaler`: cambia qualcosa nelle prestazioni o nella velocità di convergenza?
- Stampa la matrice di confusione con `from sklearn.metrics import ConfusionMatrixDisplay; ConfusionMatrixDisplay.from_predictions(y_te, pred)`.
- Aggiungi o togli uno strato nascosto: la rete migliora o inizia a sovra-adattarsi? Annota le tue osservazioni.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

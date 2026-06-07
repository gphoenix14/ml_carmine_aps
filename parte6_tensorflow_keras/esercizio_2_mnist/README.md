# Esercizio 2 — Riconoscere cifre scritte a mano (MNIST) oltre il 97%

> Livello
**Obiettivo. **Addestrare una rete completamente connessa (densa) che riconosca le cifre manoscritte del celebre dataset MNIST, raggiungendo un'accuratezza sul test **superiore al 97%**. MNIST è il «ciao mondo» del deep learning: piccolo, pulito e sorprendentemente istruttivo.

**Cosa imparerai**

- Come si imposta una **classificazione multiclasse** (10 classi) con `softmax` e `sparse_categorical_crossentropy`.
- Perché e come si **normalizzano** le immagini, e come si **appiattisce** una matrice 28×28 in un vettore di 784 valori con `Flatten`.
- A leggere i risultati con la **matrice di confusione** e a guardare gli esempi sbagliati per capire dove la rete fatica.

## Il problema e i dati

MNIST contiene 60.000 immagini di addestramento e 10.000 di test. Ogni immagine è una matrice 28×28 di interi da 0 (nero) a 255 (bianco); l'etichetta è la cifra rappresentata, un intero da 0 a 9. Avendo **10 classi** mutuamente esclusive, l'uscita della rete avrà **10 neuroni** con attivazione `softmax`, che produce una distribuzione di probabilità sulle dieci cifre.

**Etichette intere, non one-hot. **Le etichette di MNIST sono interi (`3`, `7`, ...), non vettori one-hot. La perdita giusta in questo caso è `sparse_categorical_crossentropy`, che lavora direttamente con gli interi. Se invece convertissimo `y` in one-hot, useremmo `categorical_crossentropy`. Confondere le due è l'errore più frequente del modulo.

## Procedura passo dopo passo

- **Importa le librerie e fissa il seme.**
```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

tf.random.set_seed(42)
np.random.seed(42)
```
- **Carica MNIST.** Keras lo scarica e mette in cache alla prima esecuzione, restituendo già divise le coppie (training) e (test).
```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
print("Train:", x_train.shape, " Test:", x_test.shape)   # (60000,28,28) (10000,28,28)
print("Etichette presenti:", np.unique(y_train))         # [0 1 2 3 4 5 6 7 8 9]
```
- **Dai un'occhiata ai dati.** Visualizzare qualche esempio è il primo controllo di sanità: conferma che immagini ed etichette siano coerenti.
```python
plt.figure(figsize=(8, 2))
for i in range(8):
    plt.subplot(1, 8, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(int(y_train[i])); plt.axis('off')
plt.tight_layout(); plt.show()
```
- **Normalizza i pixel** nell'intervallo [0, 1] dividendo per 255. Valori piccoli e uniformi rendono l'ottimizzazione più stabile e veloce.
```python
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
```
- **Costruisci la rete.** `Flatten` trasforma ogni immagine 28×28 in un vettore di 784 numeri; seguono due strati nascosti `relu` e l'uscita a 10 neuroni `softmax`.
```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),                       # 28x28 -> 784
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax'), # 10 classi
])
model.summary()
```
- **Compila** con la perdita adatta alle etichette intere.
```python
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
```
- **Addestra** per 15 epoche. `validation_split=0.1` tiene il 10% del training per sorvegliare la generalizzazione; `verbose=2` stampa una riga per epoca.
```python
history = model.fit(x_train, y_train,
                    epochs=15, batch_size=128,
                    validation_split=0.1, verbose=2)
```
- **Valuta sul test.** Qui si verifica l'obiettivo: accuratezza oltre il 97%.
```python
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Accuratezza sul test: {acc:.4f}")
```
- **Analizza gli errori.** Si calcolano le previsioni (la classe è l'indice di probabilità massima), si contano gli sbagli, si guardano alcuni esempi e si disegna la matrice di confusione.
```python
pred = model.predict(x_test, verbose=0).argmax(axis=1)
sbagliate = np.where(pred != y_test)[0]
print("Esempi sbagliati:", len(sbagliate), "su", len(y_test))

plt.figure(figsize=(8, 2))
for i, idx in enumerate(sbagliate[:8]):
    plt.subplot(1, 8, i + 1)
    plt.imshow(x_test[idx], cmap='gray')
    plt.title(f"v{y_test[idx]} p{pred[idx]}"); plt.axis('off')
plt.tight_layout(); plt.show()

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title('Matrice di confusione - MNIST'); plt.show()
```
**Soluzione completa**

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

tf.random.set_seed(42)
np.random.seed(42)

# 1-2. Dati
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
print("Train:", x_train.shape, " Test:", x_test.shape)

# 4. Normalizzazione
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 5. Rete densa
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax'),
])

# 6. Compilazione (etichette intere -> sparse_categorical_crossentropy)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 7. Addestramento
history = model.fit(x_train, y_train, epochs=15, batch_size=128,
                    validation_split=0.1, verbose=2)

# 8. Valutazione
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Accuratezza sul test: {acc:.4f}")

# 9. Analisi degli errori
pred = model.predict(x_test, verbose=0).argmax(axis=1)
sbagliate = np.where(pred != y_test)[0]
print("Esempi sbagliati:", len(sbagliate), "su", len(y_test))
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title('Matrice di confusione - MNIST'); plt.show()
```
***Output atteso (valori indicativi):***

`Train: (60000, 28, 28)  Test: (10000, 28, 28)`

`Epoch 15/15 - val_accuracy: 0.978 - val_loss: 0.090`

`Accuratezza sul test: 0.9803`

`Esempi sbagliati: 197 su 10000`

## Cosa osservare e interpretare

- L'accuratezza supera il **97%** (tipicamente ~98%): obiettivo raggiunto con una rete densa, senza convoluzioni.
- Gli **esempi sbagliati** sono quasi sempre cifre scritte in modo ambiguo: 4 che sembrano 9, 5 che sembrano 3, 7 che sembrano 1. Spesso sbaglierebbe anche un umano.
- Nella **matrice di confusione** i valori fuori diagonale si concentrano su poche coppie (4↔9, 3↔5, 7↔2): la rete confonde ciò che è davvero simile.
*Output:*
```text
Limite della rete densa. Appiattendo l'immagine con Flatten, la rete perde la struttura spaziale: per lei i 784 pixel sono un elenco senza geometria. È sorprendente che arrivi comunque al 98%. Per andare oltre (e generalizzare meglio su immagini più complesse) servono le reti convoluzionali dell'Esercizio 4, che la struttura spaziale la sfruttano.
```
**Errori comuni. ****Perdita sbagliata per il tipo di etichetta**: con `y` intero serve `sparse_categorical_crossentropy`; `categorical_crossentropy` richiederebbe `y` in one-hot e darebbe errore di forma.

**Saltare la normalizzazione**: con pixel 0–255 l'addestramento è lento e instabile. Dividere per 255 è quasi sempre il primo passo con le immagini.

**Attivazione finale sbagliata**: per il multiclasse serve `softmax` su 10 neuroni, non `sigmoid`.

**Confondere probabilità e classe**: `predict` restituisce una matrice `(n, 10)` di probabilità; la classe prevista è l'`argmax` sull'asse 1.

**Sfide extra**

- Allarga la rete (`Dense(512)` + `Dense(256)`) o aumenta le epoche: di quanto sale l'accuratezza? C'è un punto in cui smette di migliorare?
- Inserisci uno strato `tf.keras.layers.BatchNormalization()` dopo ogni `Dense` e osserva l'effetto sulla velocità di convergenza.
- Salva il modello addestrato con `model.save('mnist.keras')` e ricaricalo con `tf.keras.models.load_model(...)` per usarlo senza riaddestrare.
- Misura il tempo di addestramento con e senza normalizzazione dei pixel: quanto incide?

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

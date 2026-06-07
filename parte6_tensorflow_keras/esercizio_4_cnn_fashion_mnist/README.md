# Esercizio 4 — CNN su Fashion-MNIST con data augmentation e analisi degli errori

> Livello
**Obiettivo. **Costruire una **rete convoluzionale (CNN)** per classificare immagini di capi d'abbigliamento, aggiungere la **data augmentation** per migliorarne la generalizzazione e infine condurre un'**analisi degli errori per classe** con matrice di confusione e report dettagliato. Fashion-MNIST ha la stessa forma di MNIST ma è molto più difficile: capi simili (camicie, pullover, cappotti) si confondono facilmente.

**Cosa imparerai**

- Come una **CNN** sfrutta la struttura spaziale delle immagini con filtri convoluzionali e `pooling`, a differenza della rete densa dell'Esercizio 2.
- Come applicare la **data augmentation** con i layer di Keras per ottenere «più dati» gratis e ridurre l'overfitting.
- A leggere `precision`, `recall` e `F1` **classe per classe** e a individuare quali categorie il modello confonde, e perché.

## Il problema e i dati

Fashion-MNIST sostituisce le cifre di MNIST con 10 categorie di abbigliamento. Ogni immagine resta 28×28 in scala di grigi. Le classi, nell'ordine 0–9, sono: T-shirt/top, Trouser (pantaloni), Pullover, Dress (vestito), Coat (cappotto), Sandal (sandalo), Shirt (camicia), Sneaker, Bag (borsa), Ankle boot (stivaletto).

Rispetto a una rete densa, una **CNN** non appiattisce subito l'immagine: applica piccoli **filtri** che scorrono sulla griglia di pixel e rilevano pattern locali (bordi, texture) ovunque essi compaiano; il **pooling** riduce progressivamente la dimensione mantenendo l'informazione saliente. Impilando questi blocchi la rete costruisce, dai bordi alle forme agli oggetti, una rappresentazione gerarchica.

**La dimensione del canale. **Le CNN si aspettano immagini con un asse esplicito per i **canali** colore. Fashion-MNIST è in scala di grigi (1 canale), quindi da `(28, 28)` si passa a `(28, 28, 1)` con un `reshape`. Per immagini a colori il canale sarebbe 3 (RGB).

## Procedura passo dopo passo

- **Importa, fissa il seme e carica Fashion-MNIST.** Definiamo anche i nomi delle classi, indispensabili per leggere i risultati.
```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

tf.random.set_seed(42)
np.random.seed(42)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
classi = ['T-shirt', 'Pantaloni', 'Pullover', 'Vestito', 'Cappotto',
          'Sandalo', 'Camicia', 'Sneaker', 'Borsa', 'Stivaletto']
print(x_train.shape, "classi:", len(classi))
```
- **Normalizza e aggiungi la dimensione del canale.** Da `(N, 28, 28)` si passa a `(N, 28, 28, 1)`, la forma che la `Conv2D` si aspetta.
```python
x_train = (x_train.astype('float32') / 255.0)[..., np.newaxis]   # (60000,28,28,1)
x_test = (x_test.astype('float32') / 255.0)[..., np.newaxis]
print("Nuova forma:", x_train.shape)
```
- **Costruisci una CNN di base** (senza augmentation): due blocchi convoluzione + pooling, poi `Flatten` e strati densi con un `Dropout` finale.
```python
def costruisci_cnn(augment=None):
    ingresso = tf.keras.layers.Input(shape=(28, 28, 1))
    x = augment(ingresso) if augment else ingresso
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    uscita = tf.keras.layers.Dense(10, activation='softmax')(x)
    m = tf.keras.Model(ingresso, uscita)
    m.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

cnn = costruisci_cnn()
cnn.summary()
```
- **Addestra la CNN di base** e valutala: è il nostro punto di riferimento.
```python
storia = cnn.fit(x_train, y_train, epochs=15, batch_size=128,
                 validation_split=0.1, verbose=2)
acc_base = cnn.evaluate(x_test, y_test, verbose=0)[1]
print(f"Accuratezza CNN di base: {acc_base:.3f}")
```
- **Definisci la data augmentation** come piccola pipeline di layer. Per i capi d'abbigliamento sono sensate rotazioni lievi, zoom e traslazioni; questi layer agiscono **solo durante l'addestramento**.
```python
aug = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
], name='data_augmentation')
```
**Attenzione al significato. **L'augmentation deve produrre immagini **ancora realistiche**. Una rotazione di pochi gradi va bene; capovolgere verticalmente un capo no. Per questo evitiamo `RandomFlip('vertical')`: uno stivaletto a testa in giù non esiste nel test e confonderebbe la rete.

- **Costruisci e addestra la CNN con augmentation**, per **più epoche** (30 contro 15): i dati «variati» sono più difficili da imparare, quindi il modello ha bisogno di più passaggi per convergere.
```python
cnn_aug = costruisci_cnn(augment=aug)
storia_aug = cnn_aug.fit(x_train, y_train, epochs=30, batch_size=128,
                         validation_split=0.1, verbose=2)
acc_aug = cnn_aug.evaluate(x_test, y_test, verbose=0)[1]
print(f"Accuratezza CNN + augmentation: {acc_aug:.3f}")
```
- **Analizza gli errori per classe.** Il `classification_report` mostra precision, recall e F1 di ogni categoria; la matrice di confusione rivela quali capi vengono scambiati tra loro.
```python
pred = cnn_aug.predict(x_test, verbose=0).argmax(axis=1)
print(classification_report(y_test, pred, target_names=classi))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=classi, xticks_rotation=45)
plt.title('Matrice di confusione - Fashion-MNIST'); plt.tight_layout(); plt.show()
```
**Soluzione completa**

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

tf.random.set_seed(42)
np.random.seed(42)

# Dati
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
classi = ['T-shirt', 'Pantaloni', 'Pullover', 'Vestito', 'Cappotto',
          'Sandalo', 'Camicia', 'Sneaker', 'Borsa', 'Stivaletto']
x_train = (x_train.astype('float32') / 255.0)[..., np.newaxis]
x_test = (x_test.astype('float32') / 255.0)[..., np.newaxis]

def costruisci_cnn(augment=None):
    ingresso = tf.keras.layers.Input(shape=(28, 28, 1))
    x = augment(ingresso) if augment else ingresso
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    uscita = tf.keras.layers.Dense(10, activation='softmax')(x)
    m = tf.keras.Model(ingresso, uscita)
    m.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

# CNN di base
cnn = costruisci_cnn()
h = cnn.fit(x_train, y_train, epochs=15, batch_size=128, validation_split=0.1, verbose=2)
test_base = cnn.evaluate(x_test, y_test, verbose=0)[1]
trb, vlb = h.history['accuracy'][-1], h.history['val_accuracy'][-1]
print(f"Base test={test_base:.3f}  train={trb:.3f} val={vlb:.3f}")

# CNN con data augmentation
aug = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
], name='data_augmentation')
cnn_aug = costruisci_cnn(augment=aug)
ha = cnn_aug.fit(x_train, y_train, epochs=30, batch_size=128, validation_split=0.1, verbose=2)
test_aug = cnn_aug.evaluate(x_test, y_test, verbose=0)[1]
tra, vla = ha.history['accuracy'][-1], ha.history['val_accuracy'][-1]
print(f"Augment test={test_aug:.3f}  train={tra:.3f} val={vla:.3f}")

# Analisi degli errori
pred = cnn_aug.predict(x_test, verbose=0).argmax(axis=1)
print(classification_report(y_test, pred, target_names=classi))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=classi, xticks_rotation=45)
plt.title('Matrice di confusione - Fashion-MNIST'); plt.tight_layout(); plt.show()
```
***Output atteso (valori indicativi):***

`Base test=0.916  train=0.954 val=0.920     # divario +0.03: overfitting`

`Augment test=0.898  train=0.904 val=0.907  # divario ~0: niente overfitting`

`              precision  recall  f1-score  support`

`   Pantaloni      0.99    0.98     0.99     1000`

`    Pullover      0.84    0.83     0.84     1000`

`     Camicia      0.71    0.55     0.62     1000   <- la classe piu difficile`

`       Borsa      0.97    0.98     0.97     1000`

`    accuracy                       0.90    10000`

## Cosa osservare e interpretare

- La **CNN supera la rete densa** dell'Esercizio 2 a parità di compito perché sfrutta la geometria dell'immagine: i filtri trovano i pattern ovunque si trovino.
- La **data augmentation** qui **elimina l'overfitting**: la CNN di base ha un divario train/validazione di circa **+0.03** (memorizza un po'), mentre con l'augmentation train e validazione quasi coincidono (divario ≈ 0). Su Fashion-MNIST «pieno» (60.000 immagini) però i dati bastano già, quindi l'accuratezza di test **non sale** (anzi cala di poco): come per il Dropout dell'Esercizio 3, il guadagno in accuratezza si vede soprattutto quando i dati sono **scarsi**. Il modello con augmentation va inoltre addestrato per **più epoche**, perché i dati variati sono più difficili.
- Nel report, **Camicia (Shirt)** è quasi sempre la classe peggiore: viene confusa con T-shirt, Pullover e Cappotto, capi dalla silhouette simile. **Pantaloni** e **Borsa**, molto distintivi, hanno F1 altissimo.
*Output:*
```text
L'analisi per classe è azione, non contemplazione. Sapere *quali* classi si confondono indica *come* intervenire: raccogliere più esempi delle classi difficili, usare class_weight per pesarle di più, o progettare feature/aug specifiche. Una singola accuratezza globale nasconde tutto questo: la matrice di confusione lo rende visibile.
```
**Errori comuni. ****Dimenticare la dimensione del canale**: `Conv2D` richiede input 4D `(batch, alt, largh, canali)`. Senza il `reshape` a `(28,28,1)` si ottiene un errore di forma.

**Applicare l'augmentation al test**: i layer di augmentation vanno messi **dentro** il modello (agiscono solo in training) o applicati solo al training set. Il test non si «aumenta» mai.

**Augmentation troppo aggressiva o non realistica** (rotazioni ampie, flip verticali): peggiora i risultati invece di migliorarli.

**Ordine dei nomi di classe sbagliato**: `display_labels` deve seguire l'ordine degli interi 0–9, altrimenti le etichette del grafico saranno fuorvianti.

**Sfide extra**

- Aggiungi un terzo blocco convoluzionale o inserisci `BatchNormalization` dopo ogni `Conv2D`: quanto guadagni?
- Usa `class_weight` nel `fit` per dare più peso alla classe «Camicia» e verifica se la sua `recall` migliora.
- Visualizza 9 immagini di «Camicia» classificate male: che cosa hanno in comune con le classi in cui vengono scambiate?
- Confronta tempo di addestramento e accuratezza tra la rete densa dell'Esercizio 2 (adattata a Fashion-MNIST) e questa CNN.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

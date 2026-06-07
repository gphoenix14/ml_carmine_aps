# Esercizio 3 — Diagnosticare e curare l'overfitting con Dropout ed early stopping

> Livello
**Obiettivo. **Provocare deliberatamente l'overfitting addestrando una rete «troppo grande» su pochi dati, imparare a riconoscerlo dalle curve di perdita e poi curarlo con due strumenti fondamentali: il **Dropout** e l'**early stopping**. È l'esercizio più importante del modulo, perché leggere le curve di apprendimento è la competenza diagnostica centrale del deep learning.

**Cosa imparerai**

- A **riconoscere l'overfitting** dal divario tra la curva di perdita di training e quella di validazione.
- Come il **Dropout** riduce questo divario spegnendo casualmente alcuni neuroni durante l'addestramento.
- Come l'**early stopping** ferma l'addestramento al momento giusto e recupera i pesi migliori.

## L'idea dell'esperimento

Per vedere l'overfitting «in laboratorio» lo forziamo: usiamo **solo 2.000** immagini di MNIST (poche) e una rete relativamente capiente. Addestriamo prima un **Modello A** senza alcuna difesa: vedremo la perdita di training crollare verso zero mentre quella di validazione, dopo un minimo, **risale** — la firma inconfondibile della memorizzazione. Poi un **Modello B**, identico ma con `Dropout` ed `EarlyStopping`: le due curve resteranno vicine e la perdita di validazione resterà molto più bassa (mentre l'accuratezza sul test, su un dataset facile come MNIST, cambierà poco).

*Output:*
```text
Come leggere le curve. Si confrontano loss (training) e val_loss (validazione) epoca per epoca. Sane: scendono insieme e si stabilizzano. Overfitting: loss continua a scendere ma val_loss risale, e il divario tra le due si allarga. Underfitting: entrambe restano alte (il modello è troppo semplice o addestrato troppo poco).
```

## Procedura passo dopo passo

- **Importa le librerie, fissa il seme e prepara un sottoinsieme piccolo** di MNIST: 2.000 immagini per il training, le 10.000 di test invariate.
```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Sottoinsieme ridotto: poche immagini -> overfitting facile da osservare
x_small, y_small = x_train[:2000], y_train[:2000]
print("Training ridotto a:", x_small.shape[0], "immagini")
```
- **Definisci una funzione che costruisce la rete**, con un parametro per attivare o meno il Dropout. Così i due modelli sono identici tranne che per la difesa.
```python
def costruisci(dropout=0.0):
    strati = [tf.keras.layers.Input(shape=(28, 28)),
              tf.keras.layers.Flatten(),
              tf.keras.layers.Dense(512, activation='relu')]
    if dropout > 0:
        strati.append(tf.keras.layers.Dropout(dropout))
    strati.append(tf.keras.layers.Dense(256, activation='relu'))
    if dropout > 0:
        strati.append(tf.keras.layers.Dropout(dropout))
    strati.append(tf.keras.layers.Dense(10, activation='softmax'))
    m = tf.keras.Sequential(strati)
    m.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m
```
- **Addestra il Modello A (senza difese)** per molte epoche e senza fermarlo: serve proprio a far emergere l'overfitting.
```python
modello_A = costruisci(dropout=0.0)
storia_A = modello_A.fit(x_small, y_small,
                         epochs=60, batch_size=32,
                         validation_split=0.2, verbose=0)
```
- **Disegna le curve del Modello A.** Cerca il punto in cui `val_loss` smette di scendere e inizia a risalire: da lì in poi la rete sta memorizzando.
```python
plt.figure(figsize=(7, 4))
plt.plot(storia_A.history['loss'], label='train')
plt.plot(storia_A.history['val_loss'], label='validazione')
plt.title('Modello A (senza Dropout): overfitting')
plt.xlabel('epoca'); plt.ylabel('perdita'); plt.legend(); plt.tight_layout(); plt.show()
```
- **Costruisci il Modello B con Dropout 0.4** e definisci il callback di early stopping: sorveglia `val_loss`, attende 8 epoche senza miglioramenti (`patience`) e poi ripristina i pesi della migliore epoca.
```python
modello_B = costruisci(dropout=0.4)
stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=8, restore_best_weights=True)
```
- **Addestra il Modello B** con lo stesso budget di epoche, ma stavolta l'early stopping lo fermerà prima quando la validazione smette di migliorare.
```python
storia_B = modello_B.fit(x_small, y_small,
                         epochs=60, batch_size=32,
                         validation_split=0.2, callbacks=[stop], verbose=0)
print("Epoche effettivamente eseguite:", len(storia_B.history['loss']))
```
- **Confronta i due modelli**: le curve di `val_loss`, il divario train/test e l'accuratezza finale. La prova dell'overfitting di A è la sua `val_loss` che resta alta (non l'accuratezza, che su MNIST resta simile).
```python
plt.figure(figsize=(7, 4))
plt.plot(storia_A.history['val_loss'], label='A senza Dropout')
plt.plot(storia_B.history['val_loss'], label='B con Dropout + early stop')
plt.title('Perdita di validazione: A vs B')
plt.xlabel('epoca'); plt.ylabel('val_loss'); plt.legend(); plt.tight_layout(); plt.show()

acc_A = modello_A.evaluate(x_test, y_test, verbose=0)[1]
acc_B = modello_B.evaluate(x_test, y_test, verbose=0)[1]
print(f"A - train acc: {storia_A.history['accuracy'][-1]:.3f} | val_loss finale: {storia_A.history['val_loss'][-1]:.3f}")
print(f"B - train acc: {storia_B.history['accuracy'][-1]:.3f} | val_loss minima: {min(storia_B.history['val_loss']):.3f}")
print(f"Accuratezza test - Modello A: {acc_A:.3f}")
print(f"Accuratezza test - Modello B: {acc_B:.3f}")
```
**Soluzione completa**

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)

# Dati ridotti per indurre overfitting
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_small, y_small = x_train[:2000], y_train[:2000]

def costruisci(dropout=0.0):
    strati = [tf.keras.layers.Input(shape=(28, 28)),
              tf.keras.layers.Flatten(),
              tf.keras.layers.Dense(512, activation='relu')]
    if dropout > 0:
        strati.append(tf.keras.layers.Dropout(dropout))
    strati.append(tf.keras.layers.Dense(256, activation='relu'))
    if dropout > 0:
        strati.append(tf.keras.layers.Dropout(dropout))
    strati.append(tf.keras.layers.Dense(10, activation='softmax'))
    m = tf.keras.Sequential(strati)
    m.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

# Modello A: nessuna difesa
modello_A = costruisci(dropout=0.0)
storia_A = modello_A.fit(x_small, y_small, epochs=60, batch_size=32,
                         validation_split=0.2, verbose=0)

# Modello B: Dropout + early stopping
modello_B = costruisci(dropout=0.4)
stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=8, restore_best_weights=True)
storia_B = modello_B.fit(x_small, y_small, epochs=60, batch_size=32,
                         validation_split=0.2, callbacks=[stop], verbose=0)
print("Epoche eseguite da B:", len(storia_B.history['loss']))

# Confronto curve di validazione
plt.figure(figsize=(7, 4))
plt.plot(storia_A.history['val_loss'], label='A senza Dropout')
plt.plot(storia_B.history['val_loss'], label='B con Dropout + early stop')
plt.title('Perdita di validazione: A vs B')
plt.xlabel('epoca'); plt.ylabel('val_loss'); plt.legend(); plt.tight_layout(); plt.show()

acc_A = modello_A.evaluate(x_test, y_test, verbose=0)[1]
acc_B = modello_B.evaluate(x_test, y_test, verbose=0)[1]
print(f"A - train acc: {storia_A.history['accuracy'][-1]:.3f} | val_loss finale: {storia_A.history['val_loss'][-1]:.3f}")
print(f"B - train acc: {storia_B.history['accuracy'][-1]:.3f} | val_loss minima: {min(storia_B.history['val_loss']):.3f}")
print(f"Accuratezza test - Modello A: {acc_A:.3f}")
print(f"Accuratezza test - Modello B: {acc_B:.3f}")
```
***Output atteso (valori indicativi):***

`Epoche eseguite da B: 22`

`A - train acc: 1.000 | val_loss finale: 0.264`

`B - train acc: 0.990 | val_loss minima: 0.181`

`Accuratezza test - Modello A: 0.920`

`Accuratezza test - Modello B: 0.918`

## Cosa osservare e interpretare

- Nel **Modello A** la `val_loss` raggiunge un minimo dopo poche epoche e poi **risale**, mentre la `loss` di training continua a scendere: overfitting da manuale.
- Il **Modello B** si ferma da solo (per esempio intorno alla 20ª–25ª epoca) e mantiene una `val_loss` più bassa e stabile: il Dropout riduce il divario, l'early stopping evita le epoche dannose.
- Sul **test** le due accuratezze sono **quasi identiche** (~0.92): su un dataset facile come MNIST l'overfitting di A si paga soprattutto in `val_loss` (≈0.26 contro ≈0.18 di B) e nel **divario**, non ancora in accuratezza. La spia è chiara: A **memorizza** il training (accuratezza ~1.000) mentre la sua perdita di validazione peggiora. Le difese non «rallentano» la rete: la rendono più robusta.
*Output:*
```text
Perché funziona. Il Dropout spegne a caso una frazione di neuroni a ogni passo di addestramento, impedendo alla rete di dipendere da pochi di essi: è come allenare tante sotto-reti e mediarle. L'early stopping sfrutta la validazione come «giudice esterno» e congela i pesi nel loro momento migliore. Con più dati reali (le 60.000 immagini intere) l'overfitting sarebbe molto più lieve: spesso più dati è il rimedio più potente di tutti. Un'avvertenza onesta: qui l'accuratezza di test cambia poco perché MNIST è facile; su problemi più difficili lo stesso divario di val_loss si traduce in un divario di accuratezza a favore del modello regolarizzato.
```
**Errori comuni. ****Dropout troppo alto** (es. 0.8): la rete fatica perfino ad addestrarsi e va in underfitting. Valori tipici: 0.2–0.5.

**Dimenticare **`restore_best_weights=True`**: senza, al termine la rete tiene i pesi dell'ultima epoca (peggiore), non della migliore.**

**Monitorare la metrica sbagliata**: di solito si sorveglia `val_loss`; se si usa `val_accuracy` ricordarsi di impostare `mode='max'`.

**Credere che il Dropout agisca anche in previsione**: Keras lo disattiva automaticamente in fase di `predict`/`evaluate`. Non va rimosso a mano.

**Sfide extra**

- Prova diversi tassi di Dropout (0.2, 0.3, 0.5) e annota come cambiano le curve e l'accuratezza.
- Aggiungi la regolarizzazione L2 agli strati densi (`kernel_regularizer=tf.keras.regularizers.l2(1e-4)`) e confronta con il Dropout.
- Ripeti l'esperimento con 10.000 immagini di training invece di 2.000: l'overfitting si attenua? Di quanto?
- Aggiungi anche `ModelCheckpoint` per salvare automaticamente su disco la migliore versione del modello.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

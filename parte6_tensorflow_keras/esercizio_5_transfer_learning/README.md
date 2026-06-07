# Esercizio 5 (Progetto) — Classificatore di immagini con transfer learning

> Livello
**Obiettivo. **Costruire un classificatore di immagini di **fiori** (5 categorie) sfruttando il **transfer learning**: invece di addestrare una rete da zero, si parte da `MobileNetV2`, già addestrata su milioni di immagini (ImageNet), e la si adatta al nostro problema con pochi dati e poche epoche. È il progetto di fine modulo: integra dati, CNN, regolarizzazione e diagnosi, e collega la Parte 6 al lavoro sui modelli preaddestrati.

**Cosa imparerai**

- A caricare immagini da cartelle con `image_dataset_from_directory` (con suddivisione automatica train/validazione) e a preparare le pipeline `tf.data` in modo efficiente.
- La strategia in **due fasi** del transfer learning: prima **feature extraction** (base congelata), poi **fine-tuning** (sblocco parziale con learning rate bassissimo).
- Perché il preprocessing specifico del modello base e un learning rate prudente nel fine-tuning sono **decisivi**.

## L'idea del transfer learning

Una rete come MobileNetV2, addestrata su ImageNet, ha già imparato a riconoscere bordi, texture, forme e parti di oggetti: conoscenze **generali** e riutilizzabili. Nel transfer learning si conserva questa «base» e si sostituisce solo la «testa» finale con una adatta al nuovo compito (qui: riconoscere 5 tipi di fiori).

*Output:*
```text
Due fasi. 1) Feature extraction: si congela la base (trainable = False) e si addestra solo la nuova testa. La base funge da estrattore di caratteristiche fisso: veloce e stabile anche con pochi dati. 2) Fine-tuning: si sbloccano gli ultimi strati della base e si continua l'addestramento con un learning rate molto più basso, per adattare con delicatezza le feature di alto livello al nuovo dominio senza distruggere ciò che la rete già sa.
```
**Preprocessing del modello. **Ogni rete preaddestrata si aspetta gli input in un formato preciso. MobileNetV2 vuole i pixel riscalati nell'intervallo [-1, 1]: per questo usiamo la sua funzione ufficiale `mobilenet_v2.preprocess_input`. Saltare questo passo è uno degli errori più frequenti e fa crollare le prestazioni.

**Multiclasse. **Le 5 classi sono mutuamente esclusive e le etichette sono **interi** (0–4): la testa avrà 5 neuroni di uscita e la perdita sarà `SparseCategoricalCrossentropy`. Per stabilità numerica produciamo **logit** (`Dense(5)` senza attivazione) e impostiamo `from_logits=True`, come nella tabella del promemoria iniziale.

## Procedura passo dopo passo

- **Scarica ed estrai il dataset.** `get_file` lo mette in cache: il download avviene una sola volta. Individuiamo in modo robusto la cartella `flower_photos`, che contiene le 5 sottocartelle (una per classe).
```python
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.random.set_seed(42)

URL = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
percorso = tf.keras.utils.get_file('flower_photos', origin=URL, extract=True)

def trova_base(start):
    # individua la cartella 'flower_photos' che contiene le sottocartelle di classe
    for radice, dirs, _ in os.walk(os.path.dirname(start)):
        if os.path.basename(radice) == 'flower_photos' and len(dirs) >= 5:
            return radice
    raise FileNotFoundError('Cartella flower_photos non trovata')

base = trova_base(percorso)
print('Dataset in:', base)
```
- **Crea le pipeline di immagini** a 160×160, con suddivisione automatica 80/20 train/validazione (`validation_split` + `seed`). `image_dataset_from_directory` deduce le 5 classi dai nomi delle cartelle.
```python
IMG, BATCH = (160, 160), 32
train_ds = tf.keras.utils.image_dataset_from_directory(
    base, validation_split=0.2, subset='training', seed=42,
    image_size=IMG, batch_size=BATCH)
val_ds = tf.keras.utils.image_dataset_from_directory(
    base, validation_split=0.2, subset='validation', seed=42,
    image_size=IMG, batch_size=BATCH)

classi = train_ds.class_names          # ['daisy','dandelion','roses','sunflowers','tulips']
n_classi = len(classi)
print('Classi:', classi)

# tieni da parte una parte della validazione come test finale «mai visto»
n_test = int(val_ds.cardinality()) // 5
test_ds = val_ds.take(n_test)
val_ds = val_ds.skip(n_test)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)
```
- **Definisci data augmentation e preprocessing.** Per foto naturali ha senso il ribaltamento orizzontale e una lieve rotazione. `preprocess_input` porterà i pixel nell'intervallo atteso da MobileNetV2.
```python
aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.1),
], name='augmentation')

preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
```
- **Carica la base preaddestrata e CONGELALA.** `include_top=False` rimuove la testa di classificazione originale di ImageNet; `trainable = False` blocca i pesi per la prima fase.
```python
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG + (3,), include_top=False, weights='imagenet')
base_model.trainable = False
print('Strati nella base:', len(base_model.layers))
```
- **Assembla il modello** con l'API funzionale: ingresso → augmentation → preprocessing → base congelata → pooling → dropout → strato finale a `n_classi` neuroni. L'uscita sono **logit** (nessuna attivazione), abbinati a `SparseCategoricalCrossentropy(from_logits=True)`.
```python
ingresso = tf.keras.layers.Input(shape=IMG + (3,))
x = aug(ingresso)
x = preprocess(x)
x = base_model(x, training=False)            # base congelata: BatchNorm in modalita inferenza
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
uscita = tf.keras.layers.Dense(n_classi)(x)  # n_classi logit (uno per classe)
model = tf.keras.Model(ingresso, uscita)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
```
- **Fase 1 — feature extraction.** Si addestra solo la testa per ~10 epoche. Già qui l'accuratezza è alta, perché la base estrae feature eccellenti.
```python
storia = model.fit(train_ds, validation_data=val_ds, epochs=10)
```
- **Fase 2 — fine-tuning.** Si sblocca la base, ma si **ricongelano** i primi ~100 strati (le feature generali) lasciando adattabili solo gli ultimi. Fondamentale: si **ricompila** con un learning rate molto più basso (1e-5).
```python
base_model.trainable = True
for layer in base_model.layers[:100]:        # ricongela le feature generali
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),   # LR molto basso!
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

storia_fine = model.fit(train_ds, validation_data=val_ds,
                        epochs=20, initial_epoch=len(storia.history['loss']))
```
- **Valuta sul test** e disegna le curve unendo le due fasi: si nota tipicamente un piccolo «scalino» di miglioramento all'inizio del fine-tuning.
```python
loss, acc = model.evaluate(test_ds)
print(f'Accuratezza sul test: {acc:.3f}')

acc_tot = storia.history['accuracy'] + storia_fine.history['accuracy']
val_tot = storia.history['val_accuracy'] + storia_fine.history['val_accuracy']
plt.figure(figsize=(7, 4))
plt.plot(acc_tot, label='train')
plt.plot(val_tot, label='validazione')
plt.axvline(len(storia.history['accuracy']) - 1, color='gray',
            linestyle='--', label='inizio fine-tuning')
plt.title('Accuratezza: feature extraction + fine-tuning')
plt.xlabel('epoca'); plt.ylabel('accuratezza'); plt.legend(); plt.tight_layout(); plt.show()
```
**Soluzione completa**

```python
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.random.set_seed(42)

# 1. Dati: dataset "flowers" (5 categorie), ospitato da TensorFlow
URL = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
percorso = tf.keras.utils.get_file('flower_photos', origin=URL, extract=True)
def trova_base(start):
    for radice, dirs, _ in os.walk(os.path.dirname(start)):
        if os.path.basename(radice) == 'flower_photos' and len(dirs) >= 5:
            return radice
    raise FileNotFoundError('Cartella flower_photos non trovata')
base = trova_base(percorso)

IMG, BATCH = (160, 160), 32
train_ds = tf.keras.utils.image_dataset_from_directory(
    base, validation_split=0.2, subset='training', seed=42, image_size=IMG, batch_size=BATCH)
val_ds = tf.keras.utils.image_dataset_from_directory(
    base, validation_split=0.2, subset='validation', seed=42, image_size=IMG, batch_size=BATCH)
classi = train_ds.class_names
n_classi = len(classi)
print('Classi:', classi)
n_test = int(val_ds.cardinality()) // 5
test_ds = val_ds.take(n_test)
val_ds = val_ds.skip(n_test)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# 2. Augmentation + preprocessing + base congelata
aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.1),
])
preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG + (3,), include_top=False, weights='imagenet')
base_model.trainable = False

# 3. Modello (testa nuova multiclasse)
ingresso = tf.keras.layers.Input(shape=IMG + (3,))
x = aug(ingresso)
x = preprocess(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
uscita = tf.keras.layers.Dense(n_classi)(x)
model = tf.keras.Model(ingresso, uscita)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# 4. Fase 1: feature extraction
storia = model.fit(train_ds, validation_data=val_ds, epochs=10)

# 5. Fase 2: fine-tuning con LR basso
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
storia_fine = model.fit(train_ds, validation_data=val_ds,
                        epochs=20, initial_epoch=len(storia.history['loss']))

# 6. Valutazione e curve
print('Test:', round(model.evaluate(test_ds, verbose=0)[1], 3))
acc_tot = storia.history['accuracy'] + storia_fine.history['accuracy']
val_tot = storia.history['val_accuracy'] + storia_fine.history['val_accuracy']
plt.plot(acc_tot, label='train'); plt.plot(val_tot, label='validazione')
plt.axvline(len(storia.history['accuracy']) - 1, color='gray', linestyle='--')
plt.title('Transfer learning (flowers): feature extraction + fine-tuning')
plt.xlabel('epoca'); plt.ylabel('accuratezza'); plt.legend(); plt.show()
```
***Output atteso (valori indicativi):***

`Classi: ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']`

`Epoch 10/10 - val_accuracy: 0.83     # fine della feature extraction`

`Epoch 20/20 - val_accuracy: 0.90     # fine del fine-tuning`

`Test: 0.89`

## Cosa osservare e interpretare

- Con **pochi dati** (≈2.900 immagini) e **poche epoche** si arriva intorno al **90%** su 5 classi: impensabile addestrando una rete da zero. È la potenza del transfer learning (sezione 6.6).
- La **feature extraction** porta rapidamente a ~0.83; il **fine-tuning** aggiunge un balzo netto (verso ~0.90), visibile come uno scalino nelle curve all'epoca di sblocco.
- Le curve di train e validazione restano vicine: augmentation e Dropout tengono sotto controllo l'overfitting nonostante i dati limitati.
*Output:*
```text
Il valore del learning rate basso. Nel fine-tuning i pesi della base sono già ottimi: aggiornamenti troppo grandi (learning rate alto) li «scuoterebbero» rovinando la conoscenza preappresa. Un learning rate molto basso li ritocca con delicatezza. È per questo che si ricompila sempre il modello prima del fine-tuning, con un ottimizzatore più cauto.
```
**Errori comuni. ****Saltare **`preprocess_input`**: MobileNetV2 vuole input in [-1, 1]. Senza, l'accuratezza resta bassa pur «sembrando» tutto corretto.**

**Learning rate alto nel fine-tuning**: distrugge i pesi preaddestrati e l'accuratezza crolla. Usare 1e-5 o anche meno.

**Non passare **`training=False` alla base** durante la feature extraction: gli strati di BatchNormalization si aggiornerebbero, destabilizzando l'addestramento.**

**Combinazione uscita/perdita incoerente**: con `Dense(n_classi)` logit serve `SparseCategoricalCrossentropy(from_logits=True)`; in alternativa `softmax` + `from_logits=False`. Per un problema **binario** si userebbe invece `Dense(1, sigmoid)` + `BinaryCrossentropy`.

**Sbloccare l'intera base subito**: meglio sbloccarne solo la parte alta, altrimenti con pochi dati si torna all'overfitting.

**Sfide extra e consegna**

- **Matrice di confusione** sul test (5 classi) e visualizzazione di alcune immagini classificate male: quali fiori si confondono di più?
- Aggiungi un `EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)` al fine-tuning, per fermarti automaticamente prima dell'overfitting.
- Sostituisci la base con `EfficientNetB0` o `ResNet50V2` (ricordando il rispettivo `preprocess_input`) e confronta i risultati.
- Salva il modello (`model.save('fiori.keras')`) e scrivi una piccola funzione che, data l'immagine di un file, stampi la classe prevista e la confidenza (`softmax` sui logit).
- **Per la consegna del progetto**: ripeti il flusso su un dataset a tua scelta (anche solo **due categorie**), documenta in un notebook le curve di apprendimento e un'analisi critica e onesta degli errori, come richiesto dal programma.
Riepilogo e prossimi passi

I cinque esercizi ripercorrono l'intero arco della Parte 6: dalla prima rete densa su dati tabellari fino al transfer learning su immagini, passando per la diagnosi dell'overfitting e le reti convoluzionali.

> Esercizio
Il filo conduttore: il deep learning non è una bacchetta magica ma un insieme di strumenti da scegliere con criterio. Sui dati tabellari piccoli vincono spesso i metodi classici; su immagini e dati abbondanti, e ancor più con il transfer learning, le reti diventano insostituibili. La competenza che conta di più non è impilare strati, ma **leggere le curve, misurare con onestà e interpretare gli errori**.

Da qui si prosegue verso la **Parte 7** (LangChain e LLM), dove i Transformer — parenti delle architetture per sequenze accennate in 6.6 — diventano il cuore delle applicazioni con i modelli linguistici.

*— Fine degli esercizi della Parte 6 —*

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

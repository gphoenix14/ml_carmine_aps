# -*- coding: utf-8 -*-
# Parte 6 — TensorFlow e Keras (Deep Learning) — Esercizio 5 (Progetto) — Classificatore di immagini con transfer learning
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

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

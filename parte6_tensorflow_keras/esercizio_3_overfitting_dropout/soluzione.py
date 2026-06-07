# -*- coding: utf-8 -*-
# Parte 6 — TensorFlow e Keras (Deep Learning) — Esercizio 3 — Diagnosticare e curare l'overfitting con Dropout ed early stopping
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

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

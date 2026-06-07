# -*- coding: utf-8 -*-
# Parte 6 — TensorFlow e Keras (Deep Learning) — Esercizio 4 — CNN su Fashion-MNIST con data augmentation e analisi degli errori
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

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

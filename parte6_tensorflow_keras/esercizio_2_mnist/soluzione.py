# -*- coding: utf-8 -*-
# Parte 6 — TensorFlow e Keras (Deep Learning) — Esercizio 2 — Riconoscere cifre scritte a mano (MNIST) oltre il 97%
# Soluzione completa ed eseguibile.
# Spiegazione passo-passo e output atteso: vedi README.md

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

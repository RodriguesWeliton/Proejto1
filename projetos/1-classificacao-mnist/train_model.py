import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Projeto 1 — Classificação MNIST
#
# Requisitos (veja README.md desta pasta para detalhes completos):
#   1. Carregar o dataset MNIST via tf.keras.datasets.mnist
#   2. Normalizar as imagens para [0, 1] e ajustar o shape para (28, 28, 1)
#   3. Separar um conjunto de validação (ex: validation_split ou split manual)
#   4. Construir uma CNN com 3-4 blocos Conv2D + BatchNormalization + MaxPooling2D,
#      seguida de Dropout antes da camada de saída (10 classes, softmax)
#   5. Treinar com EarlyStopping monitorando a perda de validação
#   6. Exibir a acurácia de validação final no terminal
#   7. Salvar o modelo treinado como "model.h5"
# ---------------------------------------------------------------------------

import numpy as np

def main():
    # 1. Carregar o dataset MNIST via tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # 2. Normalizar as imagens para [0, 1] e ajustar o shape para (28, 28, 1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # 3. Separar um conjunto de validação explicitamente
    # 20% para validação (12000 amostras de validação, 48000 de treino)
    val_split = 0.2
    n_val = int(len(x_train) * val_split)
    x_val, y_val = x_train[-n_val:], y_train[-n_val:]
    x_train, y_train = x_train[:-n_val], y_train[:-n_val]

    print(f"Treino: {x_train.shape[0]} amostras")
    print(f"Validacao: {x_val.shape[0]} amostras")
    print(f"Teste: {x_test.shape[0]} amostras")

    # 4. Construir uma CNN com:
    #    - 3 a 4 blocos convolucionais (Conv2D + BatchNormalization + MaxPooling2D)
    #    - Camada de Dropout antes da camada de saída (10 classes, softmax)
    model = keras.Sequential([
        # Bloco convolucional 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloco convolucional 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloco convolucional 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),  # Dropout antes da saída
        layers.Dense(10, activation="softmax")
    ])

    model.summary()

    # Compilar o modelo
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 5. Treinar com EarlyStopping monitorando a perda de validação
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Treinamento do modelo
    epochs = 15
    batch_size = 256
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        callbacks=[early_stopping],
        verbose=2
    )

    # 6. Exibir a acurácia de validação final no terminal
    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"\nAcuracia de Validacao Final: {val_acc:.4f}")

    # Avaliar no conjunto de teste também para fins informativos
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Acuracia de Teste Final: {test_acc:.4f}\n")

    # 7. Salvar o modelo treinado como "model.h5"
    model.save("model.h5")
    print("Modelo salvo com sucesso em 'model.h5'")

if __name__ == "__main__":
    main()

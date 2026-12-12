"""Handwritten Digits Recognition: MLP vs CNN (8x8 Digits dataset)."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_mlp(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000,
                          random_state=42)
    model.fit(scaler.fit_transform(X_train), y_train)
    pred = model.predict(scaler.transform(X_test))
    print(f"MLP accuracy: {accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))
    return accuracy_score(y_test, pred)


def run_cnn(X_train, X_test, y_train, y_test):
    """Small CNN. Requires TensorFlow; skipped with a message if absent."""
    try:
        from tensorflow import keras
    except ImportError:
        print("TensorFlow is not installed, so the CNN was skipped. "
              "Install it with: pip install tensorflow")
        return None
    Xtr = X_train.reshape(-1, 8, 8, 1) / 16.0
    Xte = X_test.reshape(-1, 8, 8, 1) / 16.0
    model = keras.Sequential([
        keras.layers.Input(shape=(8, 8, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, y_train, epochs=15, batch_size=32,
              validation_split=0.1, verbose=0)
    loss, acc = model.evaluate(Xte, y_test, verbose=0)
    print(f"CNN test accuracy: {acc:.4f} (loss {loss:.4f})")
    return acc


if __name__ == "__main__":
    data = load_digits()
    X, y = data.data, data.target
    print(f"Dataset shape: {X.shape}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    run_mlp(X_train, X_test, y_train, y_test)
    run_cnn(X_train, X_test, y_train, y_test)

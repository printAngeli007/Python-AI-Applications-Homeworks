from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
RANDOM_STATE = 42
SAMPLE_COUNT = 1000
EPOCHS = 100
BATCH_SIZE = 32


def create_dataset():
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.uniform(0.0, 1.0, size=(SAMPLE_COUNT, 2)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] >= 1.0).astype(np.float32)
    pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "y": y.astype(int)}).to_csv(
        RESULTS / "dataset.csv", index=False
    )
    return X, y


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(4, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()
    return model


def save_plots(history, X_test, predicted):
    epochs = range(1, len(history.history["loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], label="Training loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss during training")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "loss_plot.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy during training")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_plot.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(X_test[:, 0], X_test[:, 1], c=predicted, s=24, alpha=0.75)
    plt.plot([0, 1], [1, 0], "k--", label="True boundary: x1 + x2 = 1")
    plt.xlabel("x1"); plt.ylabel("x2"); plt.title("Predicted classes on test set")
    plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(True, alpha=0.25); plt.legend()
    plt.tight_layout(); plt.savefig(RESULTS / "test_predictions.png", dpi=150); plt.close()


def main():
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)
    X, y = create_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Dataset: {len(X)} | train: {len(X_train)} (80%) | test: {len(X_test)} (20%)")

    model = build_model()
    history = model.fit(
        X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.2, verbose=1
    )
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    print("\nPredicted class for each test point:")
    for i, (point, actual, pred, prob) in enumerate(
        zip(X_test, y_test.astype(int), predictions, probabilities), 1
    ):
        print(f"{i:03d}. ({point[0]:.4f}, {point[1]:.4f}) actual={actual} "
              f"predicted={pred} probability={prob:.4f}")

    print("\nTest evaluation:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Accuracy score: {accuracy_score(y_test.astype(int), predictions):.4f}")
    print(classification_report(y_test.astype(int), predictions, zero_division=0))

    save_plots(history, X_test, predictions)

    new_points = np.array([
        [0.10, 0.20], [0.20, 0.90], [0.50, 0.50],
        [0.75, 0.40], [0.95, 0.95]
    ], dtype=np.float32)
    new_probs = model.predict(new_points, verbose=0).ravel()
    new_classes = (new_probs >= 0.5).astype(int)
    print("\nPredictions for 5 new points:")
    for point, pred, prob in zip(new_points, new_classes, new_probs):
        expected = int(point[0] + point[1] >= 1.0)
        print(f"({point[0]:.2f}, {point[1]:.2f}) predicted={pred}, "
              f"probability={prob:.4f}, expected={expected}")

    model.save(RESULTS / "two_class_classifier.keras")
    print(f"\nResults saved to: {RESULTS}")


if __name__ == "__main__":
    main()

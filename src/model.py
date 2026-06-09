"""
src/model.py
LSTM architecture, training, and model persistence.

Architecture:
  LSTM(64) → Dropout(0.3) → Dense(32, relu) → Dropout(0.2) → Dense(1, sigmoid)
"""

import os
import pickle
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS     = 60
BATCH_SIZE = 32
LR         = 1e-3


def load_splits():
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_test  = np.load(DATA_DIR / "X_test.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_test  = np.load(DATA_DIR / "y_test.npy")
    with open(DATA_DIR / "class_weights.pkl", "rb") as f:
        class_weight = pickle.load(f)
    return X_train, X_test, y_train, y_test, class_weight


def build_model(n_features: int) -> keras.Model:
    """
    LSTM model for binary sequence classification.
    Input shape: (batch, timesteps=1, n_features)
    """
    model = keras.Sequential([
        layers.Input(shape=(1, n_features)),
        layers.LSTM(64, return_sequences=False, name="lstm_1"),
        layers.Dropout(0.3, name="dropout_1"),
        layers.Dense(32, activation="relu", name="dense_1"),
        layers.Dropout(0.2, name="dropout_2"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="HR_Attrition_LSTM")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]
    )
    return model


def train(model, X_train, y_train, class_weight) -> keras.callbacks.History:
    cb = [
        callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=12,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=1e-5, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "lstm_attrition_best.keras"),
            monitor="val_auc", mode="max",
            save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.15,
        class_weight=class_weight,
        callbacks=cb,
        verbose=1,
    )
    return history


def plot_history(history: keras.callbacks.History):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(history.history["auc"],     label="Train AUC")
    axes[1].plot(history.history["val_auc"], label="Val AUC")
    axes[1].set_title("AUC Curve")
    axes[1].set_xlabel("Epoch"); axes[1].legend()

    Path("reports").mkdir(exist_ok=True)
    fig.savefig("reports/training_curves.png", dpi=150, bbox_inches="tight")
    logger.info("Training curves saved to reports/training_curves.png")
    plt.close()


def main():
    logger.info("Loading preprocessed data...")
    X_train, X_test, y_train, y_test, class_weight = load_splits()

    n_features = X_train.shape[2]
    logger.info(f"Input shape: {X_train.shape} | Features: {n_features}")

    model = build_model(n_features)
    model.summary()

    logger.info("Starting training...")
    history = train(model, X_train, y_train, class_weight)

    # Save final model
    model.save(MODEL_DIR / "lstm_attrition.keras")
    logger.info(f"Model saved to {MODEL_DIR}/lstm_attrition.keras")

    plot_history(history)
    logger.info("Training complete. Run src/evaluate.py for metrics.")


if __name__ == "__main__":
    main()

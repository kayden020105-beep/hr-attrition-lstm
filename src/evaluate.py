"""
src/evaluate.py
Model evaluation: accuracy, AUC-ROC, confusion matrix, feature importance.
"""

import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, ConfusionMatrixDisplay,
)
import tensorflow as tf
from tensorflow import keras

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR   = Path("data/processed")
MODEL_PATH = Path("models/lstm_attrition.keras")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)


def load_artefacts():
    X_test  = np.load(DATA_DIR / "X_test.npy")
    y_test  = np.load(DATA_DIR / "y_test.npy")
    model   = keras.models.load_model(MODEL_PATH)
    with open(DATA_DIR / "feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    return X_test, y_test, model, feature_names


def evaluate(model, X_test, y_test):
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    acc   = accuracy_score(y_test, y_pred)
    auc   = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred,
                                   target_names=["No Attrition", "Attrition"])

    logger.info(f"\n{'='*50}")
    logger.info(f"Accuracy : {acc:.4f}")
    logger.info(f"AUC-ROC  : {auc:.4f}")
    logger.info(f"\n{report}")

    # Save text report
    with open(REPORT_DIR / "classification_report.txt", "w") as f:
        f.write(f"Accuracy : {acc:.4f}\nAUC-ROC  : {auc:.4f}\n\n{report}")

    return y_pred, y_prob, acc, auc


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Attrition", "Attrition"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix")
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    logger.info("Confusion matrix saved.")
    plt.close()


def plot_roc_curve(y_test, y_prob, auc):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"LSTM (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — HR Attrition LSTM")
    ax.legend()
    fig.savefig(REPORT_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    logger.info("ROC curve saved.")
    plt.close()


def feature_importance_permutation(model, X_test, y_test, feature_names, top_n=20):
    """
    Permutation importance: shuffle each feature and measure AUC drop.
    This replaces SHAP to avoid an extra dependency.
    """
    logger.info("Computing permutation feature importance...")
    base_auc = roc_auc_score(y_test, model.predict(X_test, verbose=0).ravel())
    importances = {}

    X_flat = X_test.copy()  # shape (n, 1, features)
    for i, name in enumerate(feature_names):
        X_perm = X_flat.copy()
        np.random.shuffle(X_perm[:, 0, i])
        perm_auc = roc_auc_score(y_test, model.predict(X_perm, verbose=0).ravel())
        importances[name] = base_auc - perm_auc

    imp_df = (pd.Series(importances)
                .sort_values(ascending=False)
                .head(top_n)
                .reset_index())
    imp_df.columns = ["Feature", "AUC_Drop"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp_df, x="AUC_Drop", y="Feature", palette="viridis", ax=ax)
    ax.set_title(f"Top {top_n} Features — Permutation Importance (AUC Drop)")
    ax.set_xlabel("AUC Drop when feature is permuted")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    logger.info("Feature importance chart saved.")
    plt.close()

    logger.info(f"\nTop 5 attrition drivers:\n{imp_df.head(5).to_string(index=False)}")
    return imp_df


def main():
    logger.info("Loading model and test data...")
    X_test, y_test, model, feature_names = load_artefacts()

    y_pred, y_prob, acc, auc = evaluate(model, X_test, y_test)
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob, auc)
    feature_importance_permutation(model, X_test, y_test, feature_names)

    logger.info(f"\nAll reports saved to {REPORT_DIR}/")


if __name__ == "__main__":
    main()

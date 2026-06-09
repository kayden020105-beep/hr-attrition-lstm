"""
src/preprocess.py
Feature engineering and preprocessing for the IBM HR Attrition dataset.

Dataset: WA_Fn-UseC_-HR-Employee-Attrition.csv (1,470 rows, 35 features)
Download: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
"""

import os
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH    = Path("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
OUTPUT_DIR   = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Columns that are constants — no predictive value
DROP_COLS = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]

# Ordinal mappings
ORDINAL_MAP = {
    "BusinessTravel": {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2},
}


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}\n"
            "Download from: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset\n"
            "Place the CSV in the data/ directory."
        )
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame):
    # ── Target ────────────────────────────────────
    df["Attrition"] = (df["Attrition"] == "Yes").astype(int)
    logger.info(f"Class distribution:\n{df['Attrition'].value_counts()}")

    # ── Drop useless columns ──────────────────────
    df = df.drop(columns=DROP_COLS, errors="ignore")

    # ── Ordinal encoding ──────────────────────────
    for col, mapping in ORDINAL_MAP.items():
        df[col] = df[col].map(mapping)

    # ── Binary columns ────────────────────────────
    df["OverTime"] = (df["OverTime"] == "Yes").astype(int)
    df["Gender"]   = (df["Gender"]   == "Male").astype(int)

    # ── One-hot encode remaining categoricals ─────
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    cat_cols = [c for c in cat_cols if c != "Attrition"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    logger.info(f"After encoding: {df.shape[1]} features")

    # ── Split ─────────────────────────────────────
    X = df.drop("Attrition", axis=1).astype(float)
    y = df["Attrition"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # ── Scale ─────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── LSTM reshape: (samples, timesteps=1, features) ──
    X_train_3d = X_train_sc.reshape(X_train_sc.shape[0], 1, X_train_sc.shape[1])
    X_test_3d  = X_test_sc.reshape(X_test_sc.shape[0],  1, X_test_sc.shape[1])

    # ── Class weights (handle imbalance) ──────────
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(weights))
    logger.info(f"Class weights: {class_weight_dict}")

    # ── Save artefacts ────────────────────────────
    np.save(OUTPUT_DIR / "X_train.npy",   X_train_3d)
    np.save(OUTPUT_DIR / "X_test.npy",    X_test_3d)
    np.save(OUTPUT_DIR / "y_train.npy",   y_train)
    np.save(OUTPUT_DIR / "y_test.npy",    y_test)

    with open(OUTPUT_DIR / "scaler.pkl",       "wb") as f: pickle.dump(scaler, f)
    with open(OUTPUT_DIR / "class_weights.pkl","wb") as f: pickle.dump(class_weight_dict, f)
    with open(OUTPUT_DIR / "feature_names.pkl","wb") as f: pickle.dump(list(X.columns), f)

    logger.info("Preprocessing complete. Artefacts saved to data/processed/")
    return X_train_3d, X_test_3d, y_train, y_test, class_weight_dict, list(X.columns)


if __name__ == "__main__":
    df = load_data()
    preprocess(df)

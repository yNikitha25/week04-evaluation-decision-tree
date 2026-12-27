"""Shared dataset, split, and output helpers for the practical."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RANDOM_STATE = 42


def ensure_outputs():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "screenshots").mkdir(exist_ok=True)


def load_splits():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE
    )
    return wine, (X_train, X_dev, X_test, y_train, y_dev, y_test)


def split_summary(y_train, y_dev, y_test):
    return pd.DataFrame(
        {"split": ["training", "development", "test"],
         "rows": [len(y_train), len(y_dev), len(y_test)],
         "class_counts": [str(y.value_counts().sort_index().to_dict())
                          for y in (y_train, y_dev, y_test)]}
    )

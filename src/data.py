"""
Data utilities for the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Each row of the raw file is:
    id, diagnosis (M/B), feature_1, ..., feature_30
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the WDBC file into feature matrix X and label vector y.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 30)
    y : np.ndarray, shape (n_samples,)  -- 1 = malignant, 0 = benign
    """
    features, labels = [], []
    with open(path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            labels.append(1 if parts[1] == "M" else 0)
            features.append([float(value) for value in parts[2:]])

    X = np.array(features, dtype=float)
    y = np.array(labels, dtype=float)
    return X, y


def prepare_data(
    path: str,
    train_size: float = 0.8,
    seed: int = 42,
):
    """Load, scale, split and reshape the data for the MLP.

    The MLP expects column-vector samples, i.e. shape (n_features, n_samples),
    so the feature matrices are transposed before being returned.
    """
    X, y = load_dataset(path)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=seed, stratify=y
    )

    # (n_samples, n_features) -> (n_features, n_samples)
    X_train = X_train.T
    X_test = X_test.T
    y_train = y_train.reshape(1, -1)
    y_test = y_test.reshape(1, -1)

    return X_train, y_train, X_test, y_test


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, precision, recall and F1 for the positive class."""
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }

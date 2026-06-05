"""
Breast Cancer Classification with a Multi-Layer Perceptron (from scratch).

Run:
    python main.py

This trains the network, prints evaluation metrics, and saves three
result figures into the ``results/`` directory.
"""

from __future__ import annotations

import os

from src.data import prepare_data, classification_report
from src.experiments import training_curve, learning_rate_study, hidden_size_study
from src.mlp import MLP

DATA_PATH = os.path.join("data", "wdbc.data")


def main() -> None:
    print("Loading data ...")
    data = prepare_data(DATA_PATH, train_size=0.8, seed=42)
    X_train, y_train, X_test, y_test = data
    print(f"  train: {X_train.shape[1]} samples | test: {X_test.shape[1]} samples "
          f"| features: {X_train.shape[0]}\n")

    # ----- Train the final model and report metrics ----------------------- #
    print("Training final model ...")
    model = MLP(X_train.shape[0], hidden_dim=32, learning_rate=0.1)
    model.fit(X_train, y_train, X_test, y_test, epochs=80, verbose=True)

    report = classification_report(y_test, model.predict(X_test))
    cm = report["confusion_matrix"]
    print("\n=== Test set performance ===")
    print(f"  Accuracy : {report['accuracy']:.4f}")
    print(f"  Precision: {report['precision']:.4f}")
    print(f"  Recall   : {report['recall']:.4f}")
    print(f"  F1 score : {report['f1']:.4f}")
    print(f"  Confusion matrix -> TP:{cm['tp']} TN:{cm['tn']} FP:{cm['fp']} FN:{cm['fn']}")

    # ----- Run and save the three experiments ----------------------------- #
    print("\nRunning experiments and saving figures ...")
    print("  saved:", training_curve(data))
    print("  saved:", learning_rate_study(data))
    print("  saved:", hidden_size_study(data))
    print("\nDone. See the results/ folder.")


if __name__ == "__main__":
    main()

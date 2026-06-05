"""
Experiments on the WDBC dataset.

These three studies replace the original assignment questions with
clearly named, self-contained experiments:

    1. training_curve     - accuracy vs. epochs for a single model
    2. learning_rate_study - effect of the learning rate on convergence
    3. hidden_size_study   - effect of hidden-layer width on accuracy
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

from .mlp import MLP

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def training_curve(data, hidden_dim: int = 32, lr: float = 0.1, epochs: int = 80) -> str:
    """Plot train/test accuracy across epochs for a single configuration."""
    X_train, y_train, X_test, y_test = data
    model = MLP(X_train.shape[0], hidden_dim=hidden_dim, learning_rate=lr)
    history = model.fit(X_train, y_train, X_test, y_test, epochs=epochs)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["train_acc"], label="Train", color="#1f77b4", linewidth=2)
    ax.plot(history["test_acc"], label="Test", color="#ff7f0e", linewidth=2)
    ax.set_title("Training & Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, "01_training_curve.png")


def learning_rate_study(data, learning_rates=(1.0, 0.5, 0.1, 0.01), epochs: int = 80) -> str:
    """Compare convergence (loss) for several learning rates."""
    X_train, y_train, X_test, y_test = data

    fig, axes = plt.subplots(len(learning_rates), 1, figsize=(7, 9), sharex=True)
    for ax, lr in zip(axes, learning_rates):
        model = MLP(X_train.shape[0], hidden_dim=32, learning_rate=lr)
        history = model.fit(X_train, y_train, X_test, y_test, epochs=epochs)
        ax.plot(history["train_loss"], label="Train loss", color="#1f77b4")
        ax.plot(history["test_loss"], label="Test loss", color="#ff7f0e")
        ax.set_title(f"learning rate = {lr}")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Epoch")
    axes[0].legend(loc="upper right")
    fig.suptitle("Effect of Learning Rate on Convergence", y=1.0)
    return _save(fig, "02_learning_rate_study.png")


def hidden_size_study(data, hidden_sizes=(5, 10, 15, 20, 25, 30), lr: float = 0.1,
                      epochs: int = 80) -> str:
    """Plot best test accuracy as a function of hidden-layer width."""
    X_train, y_train, X_test, y_test = data

    best_acc = []
    for size in hidden_sizes:
        model = MLP(X_train.shape[0], hidden_dim=size, learning_rate=lr)
        history = model.fit(X_train, y_train, X_test, y_test, epochs=epochs)
        best_acc.append(max(history["test_acc"]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(hidden_sizes, best_acc, marker="o", color="#1f77b4", linewidth=2)
    ax.set_title("Test Accuracy vs. Hidden Layer Size")
    ax.set_xlabel("Number of hidden neurons")
    ax.set_ylabel("Best test accuracy")
    ax.grid(alpha=0.3)
    return _save(fig, "03_hidden_size_study.png")

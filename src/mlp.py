"""
Multi-Layer Perceptron implemented from scratch with NumPy.

Architecture:
    Input -> Hidden (ReLU) -> Output (Sigmoid)

The network is trained with mini-batch / full-batch gradient descent and
binary cross-entropy loss, using manual forward and backward propagation.
"""

from __future__ import annotations

import numpy as np


class MLP:
    """A single-hidden-layer perceptron for binary classification.

    Parameters
    ----------
    n_features : int
        Number of input features.
    hidden_dim : int
        Number of neurons in the hidden layer.
    learning_rate : float
        Step size used by gradient descent.
    seed : int | None
        Seed for reproducible weight initialisation.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 16,
        learning_rate: float = 0.05,
        seed: int | None = 42,
    ) -> None:
        rng = np.random.default_rng(seed)

        # He / Xavier style initialisation keeps the signal variance stable.
        self.W1 = rng.standard_normal((hidden_dim, n_features)) * np.sqrt(2.0 / n_features)
        self.b1 = np.zeros((hidden_dim, 1))
        self.W2 = rng.standard_normal((1, hidden_dim)) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, 1))

        self.learning_rate = learning_rate
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "test_loss": [],
            "train_acc": [],
            "test_acc": [],
        }

    # --------------------------------------------------------------------- #
    # Activation functions
    # --------------------------------------------------------------------- #
    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _relu_grad(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(x.dtype)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        # Clip to avoid overflow warnings on large negative/positive inputs.
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    # --------------------------------------------------------------------- #
    # Forward / backward
    # --------------------------------------------------------------------- #
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run a forward pass. X has shape (n_features, n_samples)."""
        self.Z1 = self.W1 @ X + self.b1
        self.A1 = self._relu(self.Z1)
        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = self._sigmoid(self.Z2)
        return self.A2

    def _backward(self, X: np.ndarray, y: np.ndarray, y_hat: np.ndarray) -> None:
        """Backpropagation with binary cross-entropy loss.

        For a sigmoid output combined with BCE, the output gradient
        simplifies neatly to (y_hat - y).
        """
        m = X.shape[1]  # number of samples -> average the gradients

        dZ2 = (y_hat - y) / m
        dW2 = dZ2 @ self.A1.T
        db2 = np.sum(dZ2, axis=1, keepdims=True)

        dZ1 = (self.W2.T @ dZ2) * self._relu_grad(self.Z1)
        dW1 = dZ1 @ X.T
        db1 = np.sum(dZ1, axis=1, keepdims=True)

        lr = self.learning_rate
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    # --------------------------------------------------------------------- #
    # Metrics
    # --------------------------------------------------------------------- #
    @staticmethod
    def _bce_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-9
        y_hat = np.clip(y_hat, eps, 1 - eps)
        return float(-np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))

    @staticmethod
    def _accuracy(y_hat: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((y_hat > 0.5).astype(int) == y))

    # --------------------------------------------------------------------- #
    # Training / inference
    # --------------------------------------------------------------------- #
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epochs: int = 80,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        """Train the network, recording loss and accuracy each epoch."""
        for epoch in range(epochs):
            y_hat = self.forward(X_train)
            self._backward(X_train, y_train, y_hat)

            train_pred = self.forward(X_train)
            test_pred = self.forward(X_test)

            self.history["train_loss"].append(self._bce_loss(train_pred, y_train))
            self.history["test_loss"].append(self._bce_loss(test_pred, y_test))
            self.history["train_acc"].append(self._accuracy(train_pred, y_train))
            self.history["test_acc"].append(self._accuracy(test_pred, y_test))

            if verbose and (epoch + 1) % 10 == 0:
                print(
                    f"epoch {epoch + 1:>3}/{epochs}  "
                    f"train_acc={self.history['train_acc'][-1]:.3f}  "
                    f"test_acc={self.history['test_acc'][-1]:.3f}"
                )
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class predictions (0 or 1)."""
        return (self.forward(X) > 0.5).astype(int)

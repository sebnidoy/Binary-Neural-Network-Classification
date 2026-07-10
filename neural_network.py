"""A binary multilayer perceptron trained from scratch with online SGD.

Every piece of the training loop - forward propagation, backpropagation,
and the gradient-descent update rule - is implemented directly with NumPy
rather than an autograd framework, so the underlying math stays explicit.
The custom network is benchmarked against scikit-learn's `MLPClassifier`
on a binary subset of the Iris dataset across a few hidden-layer sizes.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

DEFAULT_LEARNING_RATE = 1e-2
DEFAULT_EPOCHS = 100
WEIGHT_STD = 0.1
RANDOM_STATE = 1
ARCHITECTURES = [(5, 5), (10, 10), (30, 10)]


# ---------------------------------------------------------------------------
# Activation and loss functions
# ---------------------------------------------------------------------------

def _relu(s: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, s)


def _relu_grad(s: np.ndarray) -> np.ndarray:
    return (s > 0).astype(float)


def _sigmoid(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-s))


def _sigmoid_grad(s: np.ndarray) -> np.ndarray:
    sig = _sigmoid(s)
    return sig * (1.0 - sig)


def _log_loss(y_pred: float, y_true: float) -> float:
    """Binary cross-entropy for a single {-1, +1}-encoded target."""
    return -np.log(y_pred) if y_true == 1 else -np.log(1.0 - y_pred)


def _log_loss_grad(y_pred: np.ndarray, y_true: float) -> np.ndarray:
    return -1.0 / y_pred if y_true == 1 else 1.0 / (1.0 - y_pred)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_binary_iris_split(test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Load the versicolor/virginica half of Iris, relabelled to {-1, +1}, and split it."""
    X, y = load_iris(return_X_y=True)
    # The first 50 rows are Iris setosa; drop them to leave versicolor/virginica.
    X, y = X[50:], y[50:]
    y = np.where(y == 1, -1, 1)  # versicolor -> -1, virginica -> +1

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------------
# Custom model
# ---------------------------------------------------------------------------

class BinaryMLP:
    """A feedforward binary classifier with ReLU hidden layers and a sigmoid output.

    Weights are stored as one matrix per layer, each with an extra row for
    the bias term. Training uses online (batch-size-1) stochastic gradient
    descent, reshuffling the sample order at the start of every epoch.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layer_sizes: Sequence[int],
        learning_rate: float = DEFAULT_LEARNING_RATE,
        weight_std: float = WEIGHT_STD,
    ) -> None:
        self.hidden_layer_sizes = list(hidden_layer_sizes)
        self.learning_rate = learning_rate
        self.weight_std = weight_std
        self.weights = self._initialize_weights(input_dim)

    def _initialize_weights(self, input_dim: int) -> list[np.ndarray]:
        layer_dims = [input_dim] + self.hidden_layer_sizes + [1]
        return [
            np.random.normal(0.0, self.weight_std, (n_in + 1, n_out))
            for n_in, n_out in zip(layer_dims[:-1], layer_dims[1:])
        ]

    @staticmethod
    def _add_bias(x: np.ndarray) -> np.ndarray:
        return np.concatenate(([1.0], x))

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Run one sample through the network, keeping every intermediate value.

        Returns the list of layer activations (including the raw input and
        the final sigmoid output) and the list of pre-activation values,
        both of which are needed by `_backward`.
        """
        activations = [self._add_bias(x)]
        preactivations = []
        current = activations[0]
        n_layers = len(self.weights)

        for i, W in enumerate(self.weights):
            s = W.T @ current
            preactivations.append(s)
            current = self._add_bias(_relu(s)) if i < n_layers - 1 else _sigmoid(s)
            activations.append(current)

        return activations, preactivations

    def _backward(
        self,
        activations: list[np.ndarray],
        preactivations: list[np.ndarray],
        target: float,
    ) -> list[np.ndarray]:
        """Backpropagate the loss gradient and return dL/dW for every layer."""
        n_layers = len(self.weights)
        deltas: list[np.ndarray] = [None] * n_layers  # type: ignore[list-item]
        deltas[-1] = _log_loss_grad(activations[-1], target) * _sigmoid_grad(preactivations[-1])

        for i in range(n_layers - 2, -1, -1):
            weights_ahead = self.weights[i + 1][1:]  # drop the bias row
            deltas[i] = (weights_ahead @ deltas[i + 1]) * _relu_grad(preactivations[i])

        return [np.outer(activations[i], deltas[i]) for i in range(n_layers)]

    def _apply_gradients(self, gradients: list[np.ndarray]) -> None:
        self.weights = [w - self.learning_rate * g for w, g in zip(self.weights, gradients)]

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = DEFAULT_EPOCHS) -> np.ndarray:
        """Train with online SGD and return the average loss for every epoch."""
        n_samples = X.shape[0]
        loss_history = np.zeros(epochs)

        for epoch in range(epochs):
            order = np.random.permutation(n_samples)
            epoch_loss = 0.0

            for idx in order:
                activations, preactivations = self._forward(X[idx])
                gradients = self._backward(activations, preactivations, y[idx])
                self._apply_gradients(gradients)
                epoch_loss += _log_loss(float(activations[-1][0]), y[idx])

            loss_history[epoch] = epoch_loss / n_samples

        return loss_history

    def _predict_one(self, x: np.ndarray) -> int:
        activations, _ = self._forward(x)
        return 1 if activations[-1][0] >= 0.5 else -1

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(x) for x in X])


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Build a [[TN, FP], [FN, TP]] confusion matrix for {-1, +1} labels."""
    matrix = np.zeros((2, 2), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        row = 0 if actual == -1 else 1
        col = 0 if predicted == -1 else 1
        matrix[row][col] += 1

    return matrix


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def evaluate_sklearn_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_layer_sizes: Sequence[int],
    random_state: int = RANDOM_STATE,
) -> dict:
    """Train scikit-learn's Adam-optimized MLPClassifier as a reference point."""
    model = MLPClassifier(
        solver="adam",
        alpha=1e-5,
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        max_iter=1000,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    return {
        "train_accuracy": model.score(X_train, y_train),
        "test_accuracy": model.score(X_test, y_test),
        "test_confusion_matrix": confusion_matrix(y_test, model.predict(X_test)),
    }


def plot_loss_curve(loss_history: np.ndarray, title: str = "Training Loss") -> None:
    plt.figure()
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history, linewidth=2.0)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Average binary cross-entropy loss")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def evaluate_architecture(
    hidden_layer_sizes: Sequence[int],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Train both models for one hidden-layer configuration and collect their metrics."""
    np.random.seed(RANDOM_STATE)  # keep weight init/shuffling reproducible per architecture
    model = BinaryMLP(input_dim=X_train.shape[1], hidden_layer_sizes=hidden_layer_sizes)
    loss_history = model.fit(X_train, y_train)

    sklearn_result = evaluate_sklearn_mlp(X_train, y_train, X_test, y_test, hidden_layer_sizes)

    return {
        "hidden_layer_sizes": tuple(hidden_layer_sizes),
        "loss_history": loss_history,
        "custom_train_accuracy": accuracy(y_train, model.predict(X_train)),
        "custom_test_accuracy": accuracy(y_test, model.predict(X_test)),
        "custom_test_confusion_matrix": confusion_matrix_binary(y_test, model.predict(X_test)),
        "sklearn_train_accuracy": sklearn_result["train_accuracy"],
        "sklearn_test_accuracy": sklearn_result["test_accuracy"],
        "sklearn_test_confusion_matrix": sklearn_result["test_confusion_matrix"],
    }


def _print_summary_table(results: list[dict]) -> None:
    header = f"{'Hidden layers':<15}{'Custom train':>14}{'Custom test':>13}{'sklearn train':>16}{'sklearn test':>15}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{str(r['hidden_layer_sizes']):<15}"
            f"{r['custom_train_accuracy']:>14.2f}"
            f"{r['custom_test_accuracy']:>13.2f}"
            f"{r['sklearn_train_accuracy']:>16.2f}"
            f"{r['sklearn_test_accuracy']:>15.2f}"
        )


def run_demo(show_plot: bool = True) -> list[dict]:
    """Compare the custom network and scikit-learn across several hidden-layer sizes."""
    X_train, X_test, y_train, y_test = load_binary_iris_split()

    results = [
        evaluate_architecture(hidden_layer_sizes, X_train, X_test, y_train, y_test)
        for hidden_layer_sizes in ARCHITECTURES
    ]

    print("-------------- Binary Iris Classification Results --------------")
    _print_summary_table(results)

    for r in results:
        print(f"\nArchitecture {r['hidden_layer_sizes']}")
        print("Custom-network test confusion matrix:\n", r["custom_test_confusion_matrix"])
        print("scikit-learn test confusion matrix:\n", r["sklearn_test_confusion_matrix"])

    if show_plot:
        last = results[-1]
        plot_loss_curve(last["loss_history"], title=f"Training loss - hidden layers {last['hidden_layer_sizes']}")

    return results


if __name__ == "__main__":
    run_demo()

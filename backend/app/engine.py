"""A compact, educational dense neural network implemented with NumPy.

No deep-learning framework is used here: forward propagation, loss gradients,
backpropagation, and SGD updates are written explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class DenseNetwork:
    input_size: int
    hidden_size: int
    output_size: int
    learning_rate: float = 0.8
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.input_size, self.hidden_size, self.output_size) < 1:
            raise ValueError("Layer sizes must be positive.")
        rng = np.random.default_rng(self.seed)
        self.w1 = rng.normal(0, np.sqrt(2 / self.input_size), (self.input_size, self.hidden_size))
        self.b1 = np.zeros((1, self.hidden_size))
        self.w2 = rng.normal(0, np.sqrt(2 / self.hidden_size), (self.hidden_size, self.output_size))
        self.b2 = np.zeros((1, self.output_size))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.w1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.w2 + self.b2
        output = self._sigmoid(z2) if self.output_size == 1 else _softmax(z2)
        return output, {"x": x, "z1": z1, "a1": a1, "z2": z2, "output": output}

    def loss(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        eps = 1e-9
        if self.output_size == 1:
            p = np.clip(predictions, eps, 1 - eps)
            return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)))
        p = np.clip(predictions, eps, 1 - eps)
        return float(-np.mean(np.sum(targets * np.log(p), axis=1)))

    def train_batch(self, x: np.ndarray, y: np.ndarray) -> float:
        predictions, cache = self.forward(x)
        count = max(1, len(x))
        dz2 = (predictions - y) / count
        dw2 = cache["a1"].T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.w2.T
        dz1 = da1 * (1 - np.square(cache["a1"]))
        dw1 = cache["x"].T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        self.w2 -= self.learning_rate * dw2
        self.b2 -= self.learning_rate * db2
        self.w1 -= self.learning_rate * dw1
        self.b1 -= self.learning_rate * db1
        return self.loss(predictions, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def parameter_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def export(self) -> dict[str, Any]:
        return {
            "input_size": self.input_size, "hidden_size": self.hidden_size,
            "output_size": self.output_size, "learning_rate": self.learning_rate,
            "w1": self.w1.tolist(), "b1": self.b1.tolist(),
            "w2": self.w2.tolist(), "b2": self.b2.tolist(),
        }

    @classmethod
    def from_export(cls, data: dict[str, Any]) -> "DenseNetwork":
        model = cls(data["input_size"], data["hidden_size"], data["output_size"],
                    data.get("learning_rate", 0.1))
        model.w1 = np.asarray(data["w1"], dtype=float)
        model.b1 = np.asarray(data["b1"], dtype=float)
        model.w2 = np.asarray(data["w2"], dtype=float)
        model.b2 = np.asarray(data["b2"], dtype=float)
        return model


def make_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "xor":
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([[0], [1], [1], [0]], dtype=float)
        return x, y
    if name == "and":
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([[0], [0], [0], [1]], dtype=float)
        return x, y
    if name == "or":
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([[0], [1], [1], [1]], dtype=float)
        return x, y
    raise ValueError("Dataset must be one of: xor, and, or.")


def train_experiment(dataset: str = "xor", epochs: int = 1200,
                     learning_rate: float = 0.8, hidden_size: int = 8,
                     batch_size: int = 4, seed: int = 42) -> dict[str, Any]:
    x, y = make_dataset(dataset)
    epochs = int(np.clip(epochs, 1, 10000))
    batch_size = int(np.clip(batch_size, 1, len(x)))
    model = DenseNetwork(2, int(np.clip(hidden_size, 2, 64)), 1, learning_rate, seed)
    history: list[dict[str, float]] = []
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            model.train_batch(x[idx], y[idx])
        if epoch == 1 or epoch % max(1, epochs // 100) == 0 or epoch == epochs:
            pred = model.predict(x)
            accuracy = float(np.mean((pred >= 0.5) == y))
            history.append({"epoch": epoch, "loss": model.loss(pred, y), "accuracy": accuracy})
    predictions = model.predict(x).reshape(-1)
    return {
        "dataset": dataset, "epochs": epochs, "history": history,
        "predictions": [round(float(v), 5) for v in predictions],
        "accuracy": float(np.mean((predictions >= 0.5) == y.reshape(-1))),
        "loss": model.loss(model.predict(x), y),
        "parameter_count": model.parameter_count(),
        "model": model.export(),
    }

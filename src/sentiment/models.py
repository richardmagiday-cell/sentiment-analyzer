"""Classifiers implemented directly with NumPy.

Each model exposes `fit(X, y)`, `decision(X)` (a log-odds style score, > 0
means positive), `feature_weights()` (per-feature contribution to that score)
and dict serialization. Models are saved as JSON, never pickled, so loading a
model file cannot execute code.
"""

from __future__ import annotations

import numpy as np

from .features import Csr


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable for large |z|


class MajorityClass:
    """Baseline: always predicts the most common label in the training data."""

    name = "majority"

    def fit(self, X: Csr, y: np.ndarray) -> "MajorityClass":
        self.label = int(round(float(np.mean(y)))) if len(y) else 1
        return self

    def decision(self, X: Csr) -> np.ndarray:
        return np.full(X.n_rows, 1.0 if self.label == 1 else -1.0)

    def feature_weights(self) -> np.ndarray:
        return np.zeros(0)

    def bias(self) -> float:
        return 1.0 if self.label == 1 else -1.0

    def to_dict(self) -> dict:
        return {"type": self.name, "label": self.label}


class MultinomialNB:
    """Multinomial Naive Bayes with Laplace (add-alpha) smoothing.

    The score is log P(pos|x) - log P(neg|x) = bias + sum_j x_j * w_j with
    w_j = log P(feature j | pos) - log P(feature j | neg). So, like logistic
    regression, it is linear in the features, which makes it explainable
    token by token.
    """

    name = "nb"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: Csr, y: np.ndarray) -> "MultinomialNB":
        pos = X.column_sums_by_label(y, 1) + self.alpha
        neg = X.column_sums_by_label(y, 0) + self.alpha
        self.w = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
        n_pos = float(np.sum(y == 1))
        self.b = float(np.log(n_pos / (len(y) - n_pos)))
        return self

    def decision(self, X: Csr) -> np.ndarray:
        return X.dot(self.w) + self.b

    def feature_weights(self) -> np.ndarray:
        return self.w

    def bias(self) -> float:
        return self.b

    def to_dict(self) -> dict:
        return {"type": self.name, "alpha": self.alpha, "w": self.w.tolist(), "b": self.b}


class LogisticRegression:
    """L2-regularized logistic regression trained by full-batch Adam.

    Minimizes  mean(log loss) + (l2 / 2) * ||w||^2 . The gradient of the mean
    loss is X.T @ (sigmoid(Xw + b) - y) / n, computed sparsely.
    """

    name = "logreg"

    def __init__(self, l2: float = 1e-4, learning_rate: float = 0.1, epochs: int = 300):
        self.l2 = l2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.loss_history: list[float] = []

    def fit(self, X: Csr, y: np.ndarray) -> "LogisticRegression":
        n = X.n_rows
        self.w = np.zeros(X.n_cols)
        self.b = 0.0
        m_w = np.zeros_like(self.w)
        v_w = np.zeros_like(self.w)
        m_b = v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.loss_history = []
        for t in range(1, self.epochs + 1):
            p = sigmoid(X.dot(self.w) + self.b)
            err = p - y
            grad_w = X.t_dot(err) / n + self.l2 * self.w
            grad_b = float(err.mean())
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w**2
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b**2
            lr = self.learning_rate * np.sqrt(1 - beta2**t) / (1 - beta1**t)
            self.w -= lr * m_w / (np.sqrt(v_w) + eps)
            self.b -= lr * m_b / (np.sqrt(v_b) + eps)
            if t % 25 == 0 or t == self.epochs:
                clipped = np.clip(p, 1e-12, 1 - 1e-12)
                loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)) + 0.5 * self.l2 * self.w @ self.w
                self.loss_history.append(float(loss))
        return self

    def decision(self, X: Csr) -> np.ndarray:
        return X.dot(self.w) + self.b

    def feature_weights(self) -> np.ndarray:
        return self.w

    def bias(self) -> float:
        return self.b

    def to_dict(self) -> dict:
        return {"type": self.name, "l2": self.l2, "learning_rate": self.learning_rate, "epochs": self.epochs,
                "w": self.w.tolist(), "b": self.b}


def model_from_dict(d: dict):
    if d["type"] == "majority":
        m = MajorityClass()
        m.label = d["label"]
        return m
    if d["type"] == "nb":
        m = MultinomialNB(d["alpha"])
    elif d["type"] == "logreg":
        m = LogisticRegression(d["l2"], d["learning_rate"], d["epochs"])
    else:
        raise ValueError(f"unknown model type {d['type']!r}")
    m.w = np.array(d["w"])
    m.b = float(d["b"])
    return m


def make_model(name: str):
    return {"majority": MajorityClass, "nb": MultinomialNB, "logreg": LogisticRegression}[name]()

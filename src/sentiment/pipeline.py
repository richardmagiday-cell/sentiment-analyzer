"""A vectorizer and a classifier glued together, with explanations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .features import Vectorizer
from .models import make_model, model_from_dict, sigmoid


@dataclass(frozen=True)
class Prediction:
    text: str
    label: str          # "positive" or "negative"
    probability: float  # probability of "positive"
    contributions: list[tuple[str, float]]  # feature -> push toward positive (+) or negative (-)


class SentimentModel:
    def __init__(self, model: str = "logreg", vectorizer: Vectorizer | None = None):
        self.vectorizer = vectorizer or Vectorizer(binary=True, tfidf=(model == "logreg"))
        self.classifier = make_model(model)

    def fit(self, texts: list[str], labels: list[int]) -> "SentimentModel":
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, np.asarray(labels, dtype=float))
        return self

    def decision(self, texts: list[str]) -> np.ndarray:
        return self.classifier.decision(self.vectorizer.transform(texts))

    def predict(self, texts: list[str]) -> np.ndarray:
        return (self.decision(texts) > 0).astype(int)

    def predict_one(self, text: str, top: int = 6) -> Prediction:
        X = self.vectorizer.transform([text])
        score = float(self.classifier.decision(X)[0])
        weights = self.classifier.feature_weights()
        names = self.vectorizer.feature_names()
        contribs: list[tuple[str, float]] = []
        if len(weights):
            row = slice(X.indptr[0], X.indptr[1])
            contribs = [(names[j], float(v * weights[j])) for j, v in zip(X.indices[row], X.data[row])]
            contribs.sort(key=lambda kv: -abs(kv[1]))
        return Prediction(text, "positive" if score > 0 else "negative", float(sigmoid(np.array(score))),
                          contribs[:top])

    def top_features(self, n: int = 15) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """The n most positive and n most negative features by weight."""
        w = self.classifier.feature_weights()
        names = self.vectorizer.feature_names()
        order = np.argsort(w)
        negative = [(names[j], float(w[j])) for j in order[:n]]
        positive = [(names[j], float(w[j])) for j in order[::-1][:n]]
        return positive, negative

    def save(self, path: str | Path) -> None:
        payload = {"format": "sentiment-model", "version": __version__,
                   "vectorizer": self.vectorizer.to_dict(), "classifier": self.classifier.to_dict()}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SentimentModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "sentiment-model":
            raise ValueError(f"{path} is not a sentiment model file")
        m = cls.__new__(cls)
        m.vectorizer = Vectorizer.from_dict(payload["vectorizer"])
        m.classifier = model_from_dict(payload["classifier"])
        return m

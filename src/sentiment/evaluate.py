"""Metrics, cross-validation and cross-domain experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Example, stratified_folds
from .pipeline import SentimentModel


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: tuple[tuple[int, int], tuple[int, int]]  # rows: actual neg/pos, cols: predicted neg/pos


def metrics(y_true, y_pred) -> Metrics:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Metrics((tp + tn) / len(y_true), precision, recall, f1, ((tn, fp), (fn, tp)))


def cross_validate(examples: list[Example], model: str, k: int = 5, seed: int = 0) -> tuple[float, float]:
    """Mean and standard deviation of accuracy over k stratified folds."""
    folds = stratified_folds(examples, k, seed)
    scores = []
    for i, test_idx in enumerate(folds):
        train_idx = [j for f, fold in enumerate(folds) if f != i for j in fold]
        m = SentimentModel(model).fit([examples[j].text for j in train_idx], [examples[j].label for j in train_idx])
        pred = m.predict([examples[j].text for j in test_idx])
        scores.append(metrics([examples[j].label for j in test_idx], pred).accuracy)
    return float(np.mean(scores)), float(np.std(scores))


def cross_domain(examples: list[Example], model: str, domains: list[str]) -> dict[str, dict[str, float]]:
    """accuracy[train_domain][test_domain]: how well a model trained on one
    site's reviews transfers to another's."""
    by_domain = {d: [e for e in examples if e.domain == d] for d in domains}
    table: dict[str, dict[str, float]] = {}
    for train in domains:
        m = SentimentModel(model).fit([e.text for e in by_domain[train]], [e.label for e in by_domain[train]])
        table[train] = {}
        for test in domains:
            if test == train:
                table[train][test] = cross_validate(by_domain[train], model)[0]
            else:
                ex = by_domain[test]
                table[train][test] = metrics([e.label for e in ex], m.predict([e.text for e in ex])).accuracy
    return table

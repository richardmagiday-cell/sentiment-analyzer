"""Sparse bag-of-n-grams features without SciPy.

`Csr` stores a matrix in compressed sparse row form and implements the only
two products the models need, each in a few vectorized NumPy calls:

* `X @ w`   (one score per document): multiply stored values by the weights
  of their columns, then sum each row's slice with np.add.reduceat.
* `X.T @ g` (gradient w.r.t. the weights): spread each row's scalar over its
  stored values and sum per column with np.bincount.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .text import analyze


@dataclass
class Csr:
    data: np.ndarray     # float64 values
    indices: np.ndarray  # column of each value
    indptr: np.ndarray   # row i owns data[indptr[i]:indptr[i+1]]
    n_cols: int

    @property
    def n_rows(self) -> int:
        return len(self.indptr) - 1

    def row_lengths(self) -> np.ndarray:
        return np.diff(self.indptr)

    def dot(self, w: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_rows)
        if len(self.data) == 0:
            return out
        products = self.data * w[self.indices]
        nonempty = self.row_lengths() > 0
        # reduceat misbehaves on empty slices, so sum only rows that have values.
        out[nonempty] = np.add.reduceat(products, self.indptr[:-1][nonempty])
        return out

    def t_dot(self, g: np.ndarray) -> np.ndarray:
        weights = self.data * np.repeat(g, self.row_lengths())
        return np.bincount(self.indices, weights=weights, minlength=self.n_cols)

    def column_sums_by_label(self, y: np.ndarray, label: int) -> np.ndarray:
        return self.t_dot((y == label).astype(float))

    def take(self, rows: list[int] | np.ndarray) -> "Csr":
        rows = np.asarray(rows, dtype=int)
        starts, ends = self.indptr[rows], self.indptr[rows + 1]
        picks = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)]) if len(rows) else np.array([], int)
        indptr = np.concatenate([[0], np.cumsum(ends - starts)])
        return Csr(self.data[picks], self.indices[picks], indptr, self.n_cols)

    def to_dense(self) -> np.ndarray:
        dense = np.zeros((self.n_rows, self.n_cols))
        for i in range(self.n_rows):
            s, e = self.indptr[i], self.indptr[i + 1]
            np.add.at(dense[i], self.indices[s:e], self.data[s:e])
        return dense


class Vectorizer:
    """Maps texts to sparse vectors of n-gram features.

    binary:  1 per present feature instead of counts (usually better for short text)
    tfidf:   scale by inverse document frequency and L2-normalize each row
    min_df:  drop features seen in fewer documents than this
    """

    def __init__(self, n_max: int = 2, min_df: int = 1, binary: bool = True, tfidf: bool = False):
        self.n_max = n_max
        self.min_df = min_df
        self.binary = binary
        self.tfidf = tfidf
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> "Vectorizer":
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(analyze(t, self.n_max)))
        kept = sorted(f for f, n in df.items() if n >= self.min_df)
        self.vocabulary = {f: i for i, f in enumerate(kept)}
        n_docs = len(texts)
        self.idf = np.array([math.log((1 + n_docs) / (1 + df[f])) + 1 for f in kept])
        return self

    def transform(self, texts: list[str]) -> Csr:
        data: list[float] = []
        indices: list[int] = []
        indptr = [0]
        for t in texts:
            counts = Counter(self.vocabulary[f] for f in analyze(t, self.n_max) if f in self.vocabulary)
            cols = sorted(counts)
            values = np.array([1.0 if self.binary else float(counts[c]) for c in cols])
            if self.tfidf and len(cols):
                values = values * self.idf[cols]
                values /= np.linalg.norm(values)
            indices += cols
            data += values.tolist()
            indptr.append(len(indices))
        return Csr(np.array(data, dtype=float), np.array(indices, dtype=int), np.array(indptr, dtype=int),
                   len(self.vocabulary))

    def fit_transform(self, texts: list[str]) -> Csr:
        return self.fit(texts).transform(texts)

    def feature_names(self) -> list[str]:
        names = [""] * len(self.vocabulary)
        for f, i in self.vocabulary.items():
            names[i] = f
        return names

    def to_dict(self) -> dict:
        return {"n_max": self.n_max, "min_df": self.min_df, "binary": self.binary, "tfidf": self.tfidf,
                "vocabulary": self.feature_names(), "idf": self.idf.tolist() if self.idf is not None else None}

    @classmethod
    def from_dict(cls, d: dict) -> "Vectorizer":
        v = cls(d["n_max"], d["min_df"], d["binary"], d["tfidf"])
        v.vocabulary = {f: i for i, f in enumerate(d["vocabulary"])}
        v.idf = np.array(d["idf"]) if d["idf"] is not None else None
        return v

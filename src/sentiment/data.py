"""Loading the UCI sentences and splitting them for evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DOMAINS = {"amazon": "amazon_cells_labelled.txt", "yelp": "yelp_labelled.txt", "imdb": "imdb_labelled.txt"}


@dataclass(frozen=True)
class Example:
    text: str
    label: int  # 1 positive, 0 negative
    domain: str


def parse_labelled(text: str, domain: str) -> list[Example]:
    """Parses `sentence<TAB>label` lines. A few IMDB sentences contain raw
    line breaks, so lines without a label are joined to the next one."""
    examples: list[Example] = []
    pending = ""
    for raw in text.splitlines():
        line = (pending + " " + raw).strip() if pending else raw.strip()
        if not line:
            continue
        sentence, sep, label = line.rpartition("\t")
        if sep and label.strip() in {"0", "1"}:
            examples.append(Example(sentence.strip(), int(label), domain))
            pending = ""
        else:
            pending = line
    if pending:
        raise ValueError(f"{domain}: unterminated line {pending[:60]!r}")
    return examples


def load(domains: list[str] | None = None, data_dir: Path = DATA_DIR) -> list[Example]:
    out: list[Example] = []
    for domain in domains or list(DOMAINS):
        path = data_dir / DOMAINS[domain]
        out += parse_labelled(path.read_text(encoding="utf-8", errors="replace"), domain)
    return out


def stratified_folds(examples: list[Example], k: int = 5, seed: int = 0) -> list[list[int]]:
    """k lists of indices with the same positive/negative balance in each."""
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for label in (0, 1):
        idx = [i for i, e in enumerate(examples) if e.label == label]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds

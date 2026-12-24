"""Tokenization with the small tricks that matter for sentiment.

* Contractions are expanded so "didn't" and "did not" look the same.
* Emoticons such as :) and :-( survive as single tokens.
* Letters repeated three or more times are squashed: "soooo" -> "soo".
* Negation scope: after "not", "never", "no" and friends, every token up to
  the next punctuation mark gets a NOT_ prefix, so "not good" and "good"
  become different features (Das & Chen 2001, Pang et al. 2002).
"""

from __future__ import annotations

import re

NEGATORS = frozenset({"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "cannot", "without", "hardly"})
SCOPE_END = frozenset({".", ",", "!", "?", ";", ":", "but"})

_SPECIAL_CONTRACTIONS = {"can't": "can not", "won't": "will not", "shan't": "shall not", "ain't": "is not"}
_TOKEN_RE = re.compile(
    r"""
    (?:[:;=8][\-o*']?[)\](\[dDpP/\\|])   # emoticons like :) ;-( :D :P
    | <3
    | [a-z0-9]+(?:'[a-z]+)?             # words, keeping inner apostrophes
    | [.,!?;:]                          # punctuation that ends a negation scope
    """,
    re.VERBOSE | re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("`", "'")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)  # soooo -> soo, !!!! -> !!
    lowered = text.lower()
    for word, expansion in _SPECIAL_CONTRACTIONS.items():
        lowered = lowered.replace(word, expansion)
    lowered = re.sub(r"n't\b", " not", lowered)
    return lowered


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens. Emoticons keep their original case (":D" vs ":d" matters little)."""
    return [m.group() for m in _TOKEN_RE.finditer(normalize(text))]


def mark_negation(tokens: list[str]) -> list[str]:
    out: list[str] = []
    negated = False
    for tok in tokens:
        if tok in SCOPE_END:
            negated = False
            out.append(tok)
        elif tok in NEGATORS:
            negated = True
            out.append(tok)
        else:
            out.append("NOT_" + tok if negated else tok)
    return out


def ngrams(tokens: list[str], n_max: int = 2) -> list[str]:
    """Unigrams plus n-grams up to n_max, joined with spaces. Punctuation is
    dropped from n-grams but still breaks them."""
    words = [t for t in tokens if t not in {".", ",", ";", ":"}]
    feats = list(words)
    for n in range(2, n_max + 1):
        feats += [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return feats


def analyze(text: str, n_max: int = 2) -> list[str]:
    """The full pipeline used to turn a sentence into features."""
    return ngrams(mark_negation(tokenize(text)), n_max)

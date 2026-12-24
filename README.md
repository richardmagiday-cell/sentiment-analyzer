# sentiment-analyzer

Sentiment classification of review sentences, built from scratch on NumPy:
a negation-aware tokenizer, a hand-rolled sparse matrix, and Naive Bayes and
logistic regression models that explain every prediction word by word. No
scikit-learn and no SciPy.

```
$ sentiment predict --explain "The battery life is not great, honestly disappointing."
negative   8.1% positive   The battery life is not great, honestly disappointing.
           -0.77  not
           -0.73  disappointing
           -0.54  the battery
           -0.24  is not
           +0.17  life
           +0.17  NOT_great
```

![Most influential features](reports/top_features.png)

## Results

Data: the [UCI Sentiment Labelled Sentences](data/SOURCE.md) dataset, which
has 1,000 sentences each (half positive, half negative) from Amazon product
reviews, Yelp restaurant reviews and IMDB movie reviews. These numbers are
from `sentiment evaluate`, which CI re-runs on every push:

| model | 5-fold accuracy |
|---|---|
| majority class (baseline) | 50.0% ± 0.0% |
| multinomial Naive Bayes | 82.4% ± 1.4% |
| logistic regression (TF-IDF) | **83.5% ± 1.2%** |

Cross-domain transfer (logistic regression; rows = trained on, columns =
tested on, diagonal = cross-validated within the domain):

|  | amazon | yelp | imdb |
|---|---|---|---|
| **amazon** | 83.2% | 75.9% | 69.6% |
| **yelp** | 77.4% | 84.4% | 70.7% |
| **imdb** | 77.0% | 74.3% | 78.6% |

What the numbers show:
- **Domain shift is real.** A model trained on phone reviews loses about 14
  points on movie reviews. "Slow" is bad for a phone, but a slow-burning
  film can be good, and words like "plot" and "acting" never appear in
  product reviews.
- **Movies are the hardest domain** even with in-domain training. Movie
  reviews are more ironic and describe the story as well as judging it.
- **Training accuracy is 99.5% against 83.5% held out.** With 27,694
  features and 3,000 sentences the model memorizes. L2 regularization
  limits the damage, and more data would help more than a fancier model.
- **The top weights have artifacts.** "and" is a strong positive word in
  this data, which reflects how happy reviewers write, not what "and" means.

## How it works

**Tokenizer** ([text.py](src/sentiment/text.py)). It expands contractions
("didn't" → "did not"), keeps emoticons such as `:)` and `<3` as tokens, and
squashes elongations ("soooo" → "soo"). It also marks negation scope: every
word after *not / never / no / without...* gets a `NOT_` prefix until the
next punctuation or "but", so "not good" and "good" become different
features. Features are unigrams plus bigrams.

**Sparse matrix** ([features.py](src/sentiment/features.py)). There are
about 28k features for 3k sentences, and almost every entry is zero.
Documents are stored in CSR form, and the two products training needs are
each a couple of vectorized NumPy calls:
- `X @ w`: `np.add.reduceat(data * w[indices], indptr[:-1])`
- `Xᵀ @ g`: `np.bincount(indices, weights=data * np.repeat(g, row_lengths))`

Both are tested against dense matrix math.

**Models** ([models.py](src/sentiment/models.py)).
- *Multinomial Naive Bayes* with Laplace smoothing. Its log-odds are
  `bias + Σ xⱼ·log(P(j|pos)/P(j|neg))`, which is linear in the features.
- *Logistic regression* with L2 regularization, trained by full-batch Adam.
  A test checks that the gradient vanishes at the solution it finds.
- Both models are linear, so a prediction's score breaks down exactly into
  per-feature contributions. That is what `--explain` prints.

Models are saved as plain JSON, never pickled, so loading a model file
cannot run code.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
export PYTHONPATH=src                               # or: pip install -e .

python -m sentiment evaluate                # the tables above
python -m sentiment train --model logreg    # writes models/sentiment.json
python -m sentiment predict --explain "Best tacos in town, friendly staff!"
echo "Terrible service." | python -m sentiment predict
python -m sentiment chart                   # reports/top_features.png
pytest
```

## Project layout

```
src/sentiment/
  text.py       tokenizer, negation scope, n-grams
  data.py       dataset loader, stratified k-fold
  features.py   CSR matrix, vectorizer (binary / TF-IDF)
  models.py     majority baseline, Naive Bayes, logistic regression
  pipeline.py   vectorizer + model, explanations, JSON save/load
  evaluate.py   metrics, cross-validation, cross-domain matrix
  chart.py      top-features chart (matplotlib)
  cli.py        command line
tests/          32 tests
```

## License

MIT for the code. The dataset in `data/` is CC BY 4.0. See
[data/SOURCE.md](data/SOURCE.md).

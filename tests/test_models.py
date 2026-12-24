import numpy as np
import pytest

from sentiment.data import load
from sentiment.evaluate import cross_validate, metrics
from sentiment.features import Vectorizer
from sentiment.models import LogisticRegression, MajorityClass, MultinomialNB, model_from_dict
from sentiment.pipeline import SentimentModel

TOY_TEXTS = ["great food", "great service", "loved it", "awful food", "terrible service", "hated it"]
TOY_LABELS = [1, 1, 1, 0, 0, 0]


def toy_matrix():
    v = Vectorizer()
    return v, v.fit_transform(TOY_TEXTS), np.array(TOY_LABELS, dtype=float)


def test_naive_bayes_weights_by_hand():
    v, X, y = toy_matrix()
    nb = MultinomialNB(alpha=1.0).fit(X, y)
    pos = X.column_sums_by_label(y, 1) + 1
    neg = X.column_sums_by_label(y, 0) + 1
    j = v.vocabulary["great"]
    assert nb.w[j] == pytest.approx(np.log(pos[j] / pos.sum()) - np.log(neg[j] / neg.sum()))
    assert nb.w[j] > 0 > nb.w[v.vocabulary["awful"]]
    assert nb.b == pytest.approx(0.0)  # balanced classes


@pytest.mark.parametrize("model", [MultinomialNB(), LogisticRegression(epochs=200)])
def test_models_fit_the_toy_data(model):
    _, X, y = toy_matrix()
    model.fit(X, y)
    assert ((model.decision(X) > 0) == (y == 1)).all()


def test_logistic_regression_loss_decreases():
    _, X, y = toy_matrix()
    lr = LogisticRegression(epochs=200).fit(X, y)
    assert lr.loss_history[-1] < lr.loss_history[0] < np.log(2)


def test_logistic_regression_matches_dense_gradient_descent():
    """The sparse Adam run should land where a dense reference implementation does."""
    _, X, y = toy_matrix()
    lr = LogisticRegression(l2=0.1, epochs=2000).fit(X, y)
    dense = X.to_dense()
    w, b = lr.w.copy(), lr.b
    p = 1 / (1 + np.exp(-(dense @ w + b)))
    grad_w = dense.T @ (p - y) / len(y) + 0.1 * w
    assert np.abs(grad_w).max() < 1e-3  # at the optimum the gradient vanishes


def test_majority_baseline():
    _, X, _ = toy_matrix()
    m = MajorityClass().fit(X, np.array([1, 1, 0], dtype=float))
    assert (m.decision(X) > 0).all()


@pytest.mark.parametrize("name", ["nb", "logreg", "majority"])
def test_models_round_trip_through_json(tmp_path, name):
    m = SentimentModel(name).fit(TOY_TEXTS, TOY_LABELS)
    path = tmp_path / "model.json"
    m.save(path)
    loaded = SentimentModel.load(path)
    assert np.allclose(loaded.decision(TOY_TEXTS), m.decision(TOY_TEXTS))
    with pytest.raises(ValueError):
        model_from_dict({"type": "svm"})


def test_explanations_name_the_deciding_words():
    m = SentimentModel("nb").fit(TOY_TEXTS, TOY_LABELS)
    p = m.predict_one("the food was awful")
    assert p.label == "negative"
    assert p.contributions[0][1] < 0  # the strongest push is toward negative
    assert any(name == "awful" for name, _ in p.contributions)
    assert 0 <= p.probability < 0.5


def test_negation_flips_the_prediction():
    texts = ["good", "very good", "great", "not good", "not great", "bad", "terrible", "not bad at all"]
    labels = [1, 1, 1, 0, 0, 0, 0, 1]
    m = SentimentModel("nb").fit(texts * 3, labels * 3)
    assert m.predict_one("this is good").label == "positive"
    assert m.predict_one("this is not good").label == "negative"


def test_metrics():
    m = metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m.accuracy == 0.5
    assert m.precision == 0.5 and m.recall == 0.5 and m.f1 == 0.5
    assert m.confusion == ((1, 1), (1, 1))


def test_real_data_beats_the_baseline_by_a_wide_margin():
    ex = load(["yelp"])
    nb_acc, _ = cross_validate(ex, "nb", k=5)
    base_acc, _ = cross_validate(ex, "majority", k=5)
    assert base_acc == pytest.approx(0.5)
    assert nb_acc > 0.75

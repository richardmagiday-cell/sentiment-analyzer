import numpy as np
import pytest

from sentiment.data import DOMAINS, load, parse_labelled, stratified_folds
from sentiment.features import Csr, Vectorizer


def test_parses_lines_and_joins_broken_ones():
    text = "Great phone.\t1\nIt broke\nafter a day.\t0\n\nMeh\t0\n"
    ex = parse_labelled(text, "test")
    assert [(e.text, e.label) for e in ex] == [("Great phone.", 1), ("It broke after a day.", 0), ("Meh", 0)]


def test_unterminated_line_is_an_error():
    with pytest.raises(ValueError):
        parse_labelled("no label here", "test")


def test_bundled_dataset_is_balanced():
    for domain in DOMAINS:
        ex = load([domain])
        assert len(ex) == 1000, domain
        assert sum(e.label for e in ex) == 500, domain


def test_folds_are_stratified_and_disjoint():
    ex = load(["yelp"])
    folds = stratified_folds(ex, k=5, seed=1)
    all_idx = sorted(i for f in folds for i in f)
    assert all_idx == list(range(len(ex)))
    for f in folds:
        assert len(f) == 200
        assert sum(ex[i].label for i in f) == 100


def test_csr_products_match_dense():
    rng = np.random.default_rng(0)
    dense = rng.random((6, 5)) * (rng.random((6, 5)) > 0.6)
    dense[2] = 0  # an empty row
    rows = [np.nonzero(r)[0] for r in dense]
    x = Csr(np.concatenate([dense[i, r] for i, r in enumerate(rows)]),
            np.concatenate(rows), np.concatenate([[0], np.cumsum([len(r) for r in rows])]), 5)
    w, g = rng.random(5), rng.random(6)
    assert np.allclose(x.dot(w), dense @ w)
    assert np.allclose(x.t_dot(g), dense.T @ g)
    assert np.allclose(x.to_dense(), dense)
    assert np.allclose(x.take([4, 2, 0]).to_dense(), dense[[4, 2, 0]])


def test_vectorizer_vocabulary_and_binary_values():
    v = Vectorizer(min_df=1)
    x = v.fit_transform(["good good movie", "bad movie"])
    names = v.feature_names()
    assert "good movie" in names and "NOT_good" not in names
    row0 = dict(zip(x.indices[x.indptr[0]:x.indptr[1]], x.data[x.indptr[0]:x.indptr[1]]))
    assert row0[v.vocabulary["good"]] == 1.0  # binary, not 2


def test_vectorizer_ignores_unknown_features_and_min_df():
    v = Vectorizer(min_df=2).fit(["great food", "great service", "terrible"])
    assert list(v.vocabulary) == ["great"]
    assert v.transform(["never seen words"]).row_lengths().tolist() == [0]


def test_tfidf_rows_are_unit_length():
    v = Vectorizer(tfidf=True)
    x = v.fit_transform(["a fine film", "a dull film indeed", "fine"])
    norms = [np.linalg.norm(x.data[x.indptr[i]:x.indptr[i + 1]]) for i in range(x.n_rows)]
    assert np.allclose(norms, 1.0)


def test_vectorizer_serializes():
    v = Vectorizer(tfidf=True).fit(["loved it", "hated it"])
    v2 = Vectorizer.from_dict(v.to_dict())
    a, b = v.transform(["loved it"]), v2.transform(["loved it"])
    assert np.allclose(a.to_dense(), b.to_dense())

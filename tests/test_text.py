from sentiment.text import analyze, mark_negation, ngrams, normalize, tokenize


def test_contractions_are_expanded():
    assert tokenize("I didn't like it") == ["i", "did", "not", "like", "it"]
    assert tokenize("It won't work, can't fix") == ["it", "will", "not", "work", ",", "can", "not", "fix"]
    assert tokenize("Don\u2019t") == ["do", "not"]


def test_emoticons_survive():
    assert tokenize("great :) but sad :-(") == ["great", ":)", "but", "sad", ":-("]
    assert "<3" in tokenize("love it <3")


def test_elongation_is_squashed():
    assert normalize("Sooooo goooood!!!") == "soo good!!"


def test_negation_scope_ends_at_punctuation():
    toks = mark_negation(tokenize("This is not good at all, but fine."))
    assert toks == ["this", "is", "not", "NOT_good", "NOT_at", "NOT_all", ",", "but", "fine", "."]


def test_but_also_ends_negation():
    assert mark_negation(["not", "bad", "but", "boring"]) == ["not", "NOT_bad", "but", "boring"]


def test_ngrams_include_bigrams_and_skip_punctuation():
    assert ngrams(["very", "good", ",", "really"]) == ["very", "good", "really", "very good", "good really"]


def test_analyze_end_to_end():
    feats = analyze("Not worth it.")
    assert "NOT_worth" in feats
    assert "not NOT_worth" in feats

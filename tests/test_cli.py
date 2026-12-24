from sentiment.cli import main


def test_train_then_predict(tmp_path, capsys):
    model = tmp_path / "m.json"
    assert main(["train", "--model", "nb", "--domains", "yelp", "--out", str(model)]) == 0
    assert main(["predict", "--model-file", str(model), "--explain", "Amazing food, great service"]) == 0
    out = capsys.readouterr().out
    assert "trained nb on 1000 sentences" in out
    assert "positive" in out.splitlines()[-7]


def test_predict_without_a_model_explains_what_to_do(tmp_path, capsys):
    assert main(["predict", "--model-file", str(tmp_path / "missing.json"), "hi"]) == 1
    assert "run `sentiment train` first" in capsys.readouterr().err


def test_chart_writes_png(tmp_path):
    out = tmp_path / "chart.png"
    assert main(["chart", "--model", "nb", "--domains", "amazon", "--n", "5", "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

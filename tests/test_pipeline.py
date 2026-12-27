import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from hydra import compose, initialize

from newsclf import evaluate, features, prepare, train
from newsclf.text import make_cleaner


def load_cfg(*overrides):
    with initialize(version_base="1.3", config_path="../conf"):
        return compose("config", overrides=list(overrides))


@pytest.mark.parametrize(
    ("method", "expected"),
    [("none", "not companies"), ("lemma", "not company"), ("stem", "not compani")],
)
def test_clean(method, expected):
    clean = make_cleaner(load_cfg(f"preprocess.method={method}").preprocess)
    assert clean("It is NOT the 25 companies, a £!") == expected


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm"])
def test_all_stages(tmp_path, monkeypatch, model):
    labels = load_cfg().data.labels
    raw = tmp_path / "raw.csv"
    rows = [(label, f"{label} {label} article{chr(97 + i)}") for label in labels for i in range(20)]
    pd.DataFrame(rows, columns=["category", "text"]).to_csv(raw, index=False)
    small = ["epochs=1", "units=4"] if model == "lstm" else ["cv_folds=2"]
    cfg = load_cfg(
        f"model={model}",
        *(f"model.{option}" for option in small),
        f"data.raw_path={raw}",
        f"data.processed_dir={tmp_path}/processed",
        f"data.features_dir={tmp_path}/features",
        f"output_dir={tmp_path}/model",
        "mlflow.tracking_uri=http://localhost:1",
        f"mlflow.fallback_uri=sqlite:///{tmp_path}/mlflow.db",
    )
    for stage in (prepare, features, train):
        stage.main(cfg)
    monkeypatch.chdir(tmp_path)
    evaluate.main(cfg)

    metrics = json.loads(Path(tmp_path, "model/metrics", f"{model}.json").read_text())
    assert set(metrics) == {"accuracy", "macro_f1", "val_accuracy", "f1"}
    if model != "lstm":
        assert metrics["accuracy"] == 1

    run = mlflow.search_runs(experiment_names=["bbc-news"]).iloc[0]
    assert run["params.model.name"] == model
    assert run["metrics.accuracy"] == metrics["accuracy"]
    assert run["tags.data_md5"]


def test_unknown_label_stops_prepare(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("category,text\nweather,rain\n")
    with pytest.raises(ValueError, match="weather"):
        prepare.main(load_cfg(f"data.raw_path={raw}", f"data.processed_dir={tmp_path}"))

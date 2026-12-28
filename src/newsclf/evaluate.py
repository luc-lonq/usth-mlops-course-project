import json
import logging
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from wordcloud import WordCloud

from newsclf.models import predict
from newsclf.tracking import log_run

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg) -> None:
    name, labels = cfg.model.name, list(cfg.data.labels)
    test = pd.read_csv(Path(cfg.data.processed_dir) / "test.csv")
    actual = test["category"]
    if name == "bert":  # trained on Colab, only its predictions are in the repository
        saved = pd.read_csv(Path(cfg.output_dir) / "predictions.csv")
        if list(saved["actual"]) != list(actual):
            raise ValueError("The BERT predictions were made on another test set")
        predicted = saved["predicted"]
    else:
        predicted = predict(cfg, test["text"])

    reports = Path(cfg.reports_dir)
    figures, plots = reports / "figures" / name, reports / "plots" / name
    for folder in (figures, plots, reports / "metrics"):
        folder.mkdir(parents=True, exist_ok=True)

    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro"),
        **json.loads((Path(cfg.output_dir) / "validation.json").read_text()),
        "f1": dict(
            zip(labels, f1_score(actual, predicted, labels=labels, average=None), strict=True)
        ),
    }
    (reports / "metrics" / f"{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")

    results = pd.DataFrame({"actual": actual, "predicted": predicted})
    results.to_csv(plots / "confusion.csv", index=False)
    results.assign(text=test["text"])[results["actual"] != results["predicted"]].to_csv(
        figures / "errors.csv", index=False
    )

    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=labels, xticks_rotation=45, cmap="Blues", colorbar=False
    )
    plt.title(f"{name}: test accuracy {metrics['accuracy']:.2%}")
    plt.savefig(figures / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    _, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4))
    for ax, label in zip(axes, labels, strict=True):
        words = " ".join(test["text"][predicted == label])
        if words:
            ax.imshow(
                WordCloud(
                    width=300, height=300, background_color="white", random_state=cfg.seed
                ).generate(words)
            )
        ax.set_title(f"predicted {label}")
        ax.axis("off")
    plt.savefig(figures / "wordclouds.png", dpi=100, bbox_inches="tight")
    plt.close()
    log_run(cfg, metrics, figures)
    log.info("%s accuracy=%.4f macro_f1=%.4f", name, metrics["accuracy"], metrics["macro_f1"])


if __name__ == "__main__":
    main()

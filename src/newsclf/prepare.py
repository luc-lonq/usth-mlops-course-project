import logging
from pathlib import Path

import hydra
import pandas as pd
from sklearn.model_selection import train_test_split

from newsclf.text import make_cleaner

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg) -> None:
    df = pd.read_csv(cfg.data.raw_path)
    unknown = set(df["category"]) - set(cfg.data.labels)
    if unknown:
        raise ValueError(f"Unknown labels in {cfg.data.raw_path}: {unknown}")

    df["text"] = df["text"].map(make_cleaner(cfg.preprocess))
    train, test = train_test_split(
        df, test_size=cfg.data.test_size, stratify=df["category"], random_state=cfg.seed
    )

    out = Path(cfg.data.processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    log.info("%d train and %d test articles", len(train), len(test))


if __name__ == "__main__":
    main()

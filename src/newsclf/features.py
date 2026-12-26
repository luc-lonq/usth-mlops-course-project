import logging
from pathlib import Path

import hydra
import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg) -> None:
    train = pd.read_csv(Path(cfg.data.processed_dir) / "train.csv")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, cfg.features.ngram_max),
        min_df=cfg.features.min_df,
        max_df=cfg.features.max_df,
        sublinear_tf=cfg.features.sublinear_tf,
    )
    X_train = vectorizer.fit_transform(train["text"])

    out = Path(cfg.data.features_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    save_npz(out / "train.npz", X_train)
    log.info("%d articles, %d features", *X_train.shape)


if __name__ == "__main__":
    main()

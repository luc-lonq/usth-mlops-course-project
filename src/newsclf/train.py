import json
import logging
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from newsclf.models import train_classic, train_lstm

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg) -> float:
    train = pd.read_csv(Path(cfg.data.processed_dir) / "train.csv")
    out = Path(cfg.output_dir or HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fit = train_lstm if cfg.model.name == "lstm" else train_classic
    score = fit(cfg, train, out)

    (out / "validation.json").write_text(json.dumps({"val_accuracy": score}))
    OmegaConf.save(cfg.model, out / "model_config.yaml", resolve=True)
    log.info("%s val_accuracy=%.4f -> %s", cfg.model.name, score, out)
    return score


if __name__ == "__main__":
    main()

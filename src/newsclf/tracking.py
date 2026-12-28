"""Send the results of a model to MLflow, with what is needed to find its code and data again."""

import hashlib
import logging
import os
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

import mlflow
from omegaconf import OmegaConf

log = logging.getLogger(__name__)


def connect(cfg) -> None:
    """Use the MLflow server, or a local file when the server does not answer."""
    uri = cfg.tracking_uri
    try:
        urlopen(f"{uri}/health", timeout=2).close()
    except OSError:
        log.warning("No MLflow server at %s: using %s", uri, cfg.fallback_uri)
        uri = cfg.fallback_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.experiment)


def log_run(cfg, metrics: dict, figures: Path) -> None:
    """Create one MLflow run: parameters, tags, metrics, figures and model."""
    connect(cfg.mlflow)
    params = OmegaConf.to_container(cfg, resolve=True)
    for section in ("mlflow", "output_dir", "reports_dir"):
        del params[section]
    if cfg.model.name in ("lstm", "bert"):
        del params["features"]  # they do not use TF-IDF
    if cfg.model.name == "bert":
        del params["preprocess"]  # BERT reads the raw text

    # Set by "dvc exp run -n <name>".
    experiment = os.environ.get("DVC_EXP_NAME", "")
    with mlflow.start_run(run_name=f"{cfg.model.name} {experiment}".strip()):
        mlflow.log_params(flatten(params))
        mlflow.set_tags(
            {
                "git_sha": git_sha(),
                "git_dirty": git_dirty(),
                "data_md5": data_hash(cfg.data.raw_path),
            }
        )
        mlflow.log_metrics(flatten(metrics))
        mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config.yaml")
        mlflow.log_artifacts(figures, "figures")
        mlflow.log_artifacts(cfg.output_dir, "model")


def git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def git_dirty() -> bool:
    """True when the code or the settings differ from the commit in git_sha."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", "src", "conf"], capture_output=True, text=True
    )
    return bool(out.stdout.strip())


def data_hash(path: str) -> str:
    """md5 recorded by DVC in the pointer file, or the md5 of the file itself as a fallback."""
    pointer = Path(path + ".dvc")
    if pointer.exists():
        match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text())
        if match:
            return match.group(1)
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def flatten(d: dict, prefix: str = "") -> dict:
    flat: dict = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat

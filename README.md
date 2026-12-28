# BBC news classification: an MLOps chain

Classifies BBC articles into five topics (business, entertainment, politics, sport, tech).
Tools: Git, Hydra, DVC and MLflow. The original scripts and the assignment are in `provided/`.

## Install

Needs Python 3.12 (`mise install` provides it) and, for the MLflow server, Docker with Compose.

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test
```

## Start MLflow

```bash
make up      # http://localhost:5000
make down
```

`dvc repro` creates one MLflow run per trained model. If the server is not running, the runs go to a
local file instead. To read it: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`.

## Get the data

The data is not in Git. Unzip the DVC remote folder, declare its path, then pull:

```bash
dvc remote add -d --local storage /path/to/dvc-storage
dvc pull
```

| Git tag | Data |
| --- | --- |
| `data-v1` | the original file, 2,225 articles |
| `data-v2` | without the repeated texts, 2,124 articles (`scripts/make_data_v2.py`) |

To switch version: `git checkout data-v1 && dvc pull`. To come back: `git switch main && dvc checkout`.

## Rebuild everything

```bash
dvc repro            # runs only the stages whose inputs changed
dvc repro --force    # runs everything again
dvc metrics show     # results of the three models
```

The stages are in `dvc.yaml`: `prepare`, `features`, `train` and `evaluate`. The metrics and figures
are in `reports/`.

## BERT

BERT needs a GPU, so it is trained once in `notebooks/bert_colab.ipynb`, outside the DVC pipeline. Its
model is too large and is not in the DVC remote. Only its predictions are kept, in `reports/bert/`.
To compute its metrics and log them in MLflow:

```bash
python -m newsclf.evaluate model=bert output_dir=reports/bert reports_dir=reports
```

## Configuration

Every parameter is in `conf/` (Hydra), with one file per model. Change a value from the command line:

```bash
python -m newsclf.prepare
python -m newsclf.features
python -m newsclf.train model=logreg model.C=2
python -m newsclf.train --multirun model=naive_bayes model.alpha=0.01,0.1,1
python -m newsclf.train model=lstm
```

Each run is saved in its own folder, under `outputs/` or `multirun/`, with its resolved configuration
in `.hydra/`.

## Experiments

```bash
bash scripts/experiments.sh
dvc exp show --only-changed
```

Each experiment changes one setting and creates its own MLflow runs. The best settings are chosen on
the validation accuracy (`val_accuracy`), never on the test set.

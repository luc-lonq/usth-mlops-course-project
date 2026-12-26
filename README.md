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

To switch version: `git checkout data-v1 && dvc checkout`.

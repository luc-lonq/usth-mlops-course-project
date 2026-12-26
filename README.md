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

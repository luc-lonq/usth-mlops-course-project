.PHONY: help install lock lint format test up down

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

install: ## Install the pinned environment and the package
	python -m pip install -r requirements.txt
	python -m pip install -e . --no-deps
	pre-commit install

lock: ## Re-pin requirements.txt from pyproject.toml (needs uv)
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.12 -o requirements.txt

lint: ## Lint and check the format
	ruff check .
	ruff format --check .

format: ## Auto-fix and format
	ruff check --fix .
	ruff format .

test: ## Run the tests
	pytest

up: ## Start MLflow on http://localhost:5000
	docker compose --profile tracking up -d --build

down: ## Stop MLflow
	docker compose --profile tracking down

.DEFAULT_GOAL := help
.PHONY: help install bootstrap run test lint coverage clean docker-build docker-up sample

PYTHON := python3
VENV   := .venv
BIN    := $(VENV)/bin

help:
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Create venv & install dev dependencies
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

bootstrap: ## Generate synthetic statements + train CASE model + sample PDFs
	$(BIN)/python scripts/generate_synthetic_statements.py
	$(BIN)/python scripts/train_case_model.py
	$(BIN)/python scripts/generate_sample_pdf.py

sample: ## Run the API end-to-end against a sample PDF
	curl -X POST http://localhost:8000/v1/decisions/pdf \
	     -F "statement=@data/samples/healthy_fnb.pdf" \
	     -F "requested_amount_aed=180000" \
	     -F "tenor_months=12" | jq .

run: ## Run the API locally on :8000
	$(BIN)/uvicorn decisionapi.main:app --reload --host 0.0.0.0 --port 8000

test: ## Run the pytest suite
	$(BIN)/pytest -v

lint: ## Ruff lint + format check
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

coverage: ## Coverage report
	$(BIN)/pytest --cov=src/decisionapi --cov-report=term-missing --cov-report=html

clean:
	rm -rf $(VENV) build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +

docker-build:
	docker build -t statementparse-decisionapi:latest .

docker-up:
	docker compose up -d --build

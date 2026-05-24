.PHONY: help install run test lint generate-data run-monitoring generate-reports simulate-drift dashboard clean

help:  ## Show this help
	@grep -E "^[a-zA-Z_-]+:.*?## .*$$" $(MAKEFILE_LIST) | sort | awk "BEGIN {FS = \":.*?## \"}; {printf \"\033[36m%-20s\033[0m %s\n\", $$1, $$2}"

install:  ## Install dependencies
	pip install -e ".[dev]"

generate-data:  ## Generate reference and production datasets
	python -m src.simulation.drift_simulator --mode generate-baseline

run-monitoring:  ## Run all monitoring checks
	python -m src.api.app --run-once

generate-reports:  ## Generate HTML and JSON reports
	python -m src.reports.generator

simulate-drift:  ## Simulate data drift for demo
	python -m src.simulation.drift_simulator --mode gradual --steps 10

simulate-sudden-drift:  ## Simulate sudden distribution shift
	python -m src.simulation.drift_simulator --mode sudden

run:  ## Start the FastAPI monitoring service
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

dashboard:  ## Start Evidently UI dashboard
	docker compose up -d evidently-ui

up:  ## Start all services (Docker Compose)
	docker compose up -d

down:  ## Stop all services
	docker compose down

test:  ## Run all tests
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit:  ## Run unit tests only
	pytest tests/ -v -m unit

lint:  ## Run linting (ruff + mypy)
	ruff check src/ tests/
	mypy src/

format:  ## Auto-format code
	ruff format src/ tests/

clean:  ## Remove generated artifacts
	rm -rf reports/*.html reports/*.json
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

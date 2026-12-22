.PHONY: bootstrap seed ingest lint typecheck test test-unit test-integration test-eval api mcp docker-up docker-down

PYTHON ?= python

bootstrap:
	$(PYTHON) -m pip install -e ".[dev]"

seed:
	$(PYTHON) scripts/seed_duckdb.py

ingest:
	$(PYTHON) scripts/build_sample_pdfs.py
	$(PYTHON) scripts/ingest_corpus.py

lint:
	ruff check src tests scripts eval

typecheck:
	mypy src

test:
	pytest -v

test-unit:
	pytest -m unit -v

test-integration:
	pytest -m integration -v

test-eval:
	pytest -m eval -v

eval-report:
	$(PYTHON) eval/run_eval.py

api:
	uvicorn eu_energy_copilot.api.app:app --host 127.0.0.1 --port 8000 --reload

mcp:
	$(PYTHON) -m eu_energy_copilot.mcp_server

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

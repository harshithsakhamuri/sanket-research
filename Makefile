# SANKET - common tasks. Every target is a thin wrapper around one Python / npm
# command, so the same commands can be run directly where `make` is unavailable.
PY ?= python
export PYTHONPATH := $(CURDIR)/backend

.PHONY: help setup train backend frontend research mospi figures check test clean-results docker

help:
	@echo "setup     install Python + frontend dependencies"
	@echo "train     train + activate a model version (python -m app.cli train)"
	@echo "backend   run the API on :8000"
	@echo "frontend  run the Vite dev server on :5173"
	@echo "research  synthetic-benchmark study: every experiment -> results/ figures/ results/tables.tex"
	@echo "mospi     official MoSPI reports: June 2024, October 2026, not yet due, comparison, paper tables"
	@echo "figures   rebuild figures, tables and summary from existing results"
	@echo "check     consistency checks (synthetic study + MoSPI studies)"
	@echo "test      run pytest"

setup:
	$(PY) -m pip install -r requirements.txt
	cd frontend && npm install

train:
	cd backend && $(PY) -m app.cli train

backend:
	cd backend && $(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

frontend:
	cd frontend && npm run dev

research:
	$(PY) -m research.run_all

mospi:
	$(PY) -m research.mospi.run_all --study june2024
	$(PY) -m research.mospi.run_all --study all

figures:
	$(PY) -m research.run_all --figures-only

check:
	$(PY) -m research.check_consistency

test:
	$(PY) -m pytest

clean-results:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('results', 'figures')]"

docker:
	docker compose up --build

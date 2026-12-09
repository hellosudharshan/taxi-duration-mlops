# Works with or without Docker. On Windows, run from Git Bash.
ifeq ($(OS),Windows_NT)
    BIN := .venv/Scripts
    SYS_PY := python
else
    BIN := .venv/bin
    SYS_PY := python3
endif
PY := $(BIN)/python

.PHONY: setup data train serve mlflow-ui monitor simulate test lint

setup:          ## create the virtualenv and install pinned dependencies
	$(SYS_PY) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:           ## download the TLC green taxi months listed in config.yaml
	$(PY) -m src.data

train:          ## baseline + LightGBM search, log to MLflow, register the champion
	$(PY) -m src.train

serve:          ## FastAPI on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn src.api:app --host 0.0.0.0 --port 8000

mlflow-ui:      ## MLflow UI on http://localhost:5000
	$(BIN)/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

monitor:        ## Evidently drift report for every production month
	$(PY) -m src.monitor

simulate:       ## March -> June, month by month: monitor, decide, maybe retrain
	$(PY) -m src.retrain

test:
	$(PY) -m pytest -q

lint:
	$(BIN)/ruff check .

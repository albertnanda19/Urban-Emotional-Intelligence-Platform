.PHONY: setup install up up-dev down logs test test-unit test-integration lint format type-check airflow-init mlflow-ui dashboard api migrate dvc-init ge-init

setup: ## create venv, install deps, setup pre-commit, copy .env.example to .env
python3 -m venv .venv
. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt -r requirements-dev.txt
. .venv/bin/activate && pre-commit install
@if [ ! -f .env ]; then cp .env.example .env; fi

install: ## pip install -r requirements.txt -r requirements-dev.txt
pip install -r requirements.txt -r requirements-dev.txt

up: ## docker-compose up -d
docker-compose up -d

up-dev: ## docker-compose -f docker-compose.yml -f docker-compose.dev.yml up -d
docker-compose -f docker-compose.yml -f docker-compose.dev.yml up -d

down: ## docker-compose down
docker-compose down

logs: ## docker-compose logs -f
docker-compose logs -f

test: ## pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing
pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-unit: ## pytest tests/unit/ -v
pytest tests/unit/ -v

test-integration: ## pytest tests/integration/ -v
pytest tests/integration/ -v

lint: ## ruff check src/ tests/ && black --check src/ tests/
ruff check src/ tests/
black --check src/ tests/

format: ## black src/ tests/ && ruff check --fix src/ tests/
black src/ tests/
ruff check --fix src/ tests/

type-check: ## mypy src/
mypy src/

airflow-init: ## docker-compose exec airflow-webserver airflow db init && airflow users create
docker-compose exec airflow-webserver airflow db init
docker-compose exec airflow-webserver airflow users create --role Admin --username admin --email admin@ueip.local --firstname UEIP --lastname Admin --password admin

mlflow-ui: ## open http://localhost:5000
open http://localhost:5000

dashboard: ## streamlit run src/dashboard/app.py
streamlit run src/dashboard/app.py

api: ## uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

migrate: ## alembic upgrade head
alembic upgrade head

dvc-init: ## dvc init && dvc remote add -d myremote s3://ueip-data
dvc init
dvc remote add -d myremote s3://ueip-data

ge-init: ## great_expectations init
great_expectations init

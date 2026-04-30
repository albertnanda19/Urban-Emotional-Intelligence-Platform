# UEIP

```text
 _   _ _____ ___ ____
| | | | ____|_ _|  _         | | | |  _|  | || |_) |
| |_| | |___ | ||  __/
 \___/|_____|___|_|
```

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![FastAPI](https://img.shields.io/badge/api-fastapi-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/dashboard-streamlit-ff4b4b.svg)](https://streamlit.io/)

Urban Emotional Intelligence Platform is a production-grade data science monorepo for sensing and forecasting Jakarta's collective emotional state in near real time by combining social media, weather, traffic, news, and public event signals into a unified City Mood Score and forward stress predictions.

## Architecture

```text
+-------------------+     +-------------------+     +-------------------+
| External Sources  | --> | Ingestion Layer   | --> | Processing Layer  |
| Twitter/Weather   |     | Kafka/Airflow     |     | Validation/NLP    |
| Traffic/News      |     | Collectors        |     | Feature Pipelines |
+-------------------+     +-------------------+     +-------------------+
          |                           |                         |
          v                           v                         v
+-------------------+     +-------------------+     +-------------------+
| Storage Layer     | --> | Fusion Layer      | --> | Prediction Layer  |
| Postgres/Redis    |     | Mood Scoring      |     | TFT Forecasting   |
| S3/DVC/MLflow     |     | Signal Weights    |     | 24-72h Outlook    |
+-------------------+     +-------------------+     +-------------------+
          |                                                         |
          v                                                         v
                      +-------------------+     +-------------------+
                      | API Layer         | --> | Dashboard/Obs     |
                      | FastAPI           |     | Streamlit/Grafana |
                      +-------------------+     +-------------------+
```

## Tech Stack

| Category | Technology | Purpose |
| --- | --- | --- |
| Language | Python 3.11 | Application and pipeline development |
| API | FastAPI, Uvicorn | Serving mood and prediction endpoints |
| Dashboard | Streamlit, Plotly, Folium, Kepler.gl | Operational analytics and spatial visualization |
| Workflow | Apache Airflow | Orchestrating ingestion, processing, and training jobs |
| Streaming | Kafka, Redis | Real-time ingestion and caching |
| Storage | PostgreSQL, TimescaleDB, S3, Parquet | Operational and analytical persistence |
| ML/NLP | Transformers, BERTopic, PyTorch Forecasting | Sentiment, topic modeling, and forecasting |
| MLOps | MLflow, DVC, Great Expectations, Evidently | Experiment tracking, lineage, validation, and monitoring |
| Observability | Prometheus, Grafana, Loguru | Metrics, dashboards, and structured logging |
| Quality | Pytest, Ruff, Black, Mypy, Pre-commit | Testing and code quality automation |

## Prerequisites

- Python 3.11
- Docker
- Docker Compose
- make

## Quick Start

```bash
git clone <repository-url>
cd urban-emotional-intelligence-platform/ueip
cp .env.example .env
make setup
make up
make migrate
```

## Service Setup

### Database and Cache

- `postgres` provisions TimescaleDB-compatible PostgreSQL for transactional and time-series workloads.
- `redis` provides low-latency caching and ephemeral feature/state storage.

### Streaming and Workflow

- `kafka` and `zookeeper` provide real-time event transport for ingestion topics.
- `airflow-webserver` and `airflow-scheduler` orchestrate batch and scheduled workflows.

### Serving and Analytics

- `api` exposes the UEIP service contract and OpenAPI documentation.
- `dashboard` runs the Streamlit operations dashboard.
- `mlflow` tracks experiments and model artifacts.
- `prometheus` and `grafana` provide monitoring and observability.

## Local URLs

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Dashboard: [http://localhost:8501](http://localhost:8501)
- Airflow: [http://localhost:8080](http://localhost:8080)
- Grafana: [http://localhost:3000](http://localhost:3000)
- Prometheus: [http://localhost:9090](http://localhost:9090)
- MLflow: [http://localhost:5000](http://localhost:5000)

## Running Tests

```bash
make test
make test-unit
make test-integration
```

## Project Structure

- `src/` contains ingestion, processing, NLP, fusion, prediction, API, and dashboard modules.
- `airflow/` contains orchestration DAGs and plugin placeholders.
- `configs/` stores runtime, model, and logging configuration.
- `monitoring/` contains Prometheus and Grafana provisioning assets.
- `great_expectations/`, `mlflow/`, and `dvc/` hold MLOps platform configuration.
- `tests/` contains unit and integration test scaffolds.
- `data/` stores raw, processed, feature, and model artifacts.

## Data Sources and Ethics

UEIP is designed to ingest public and licensed data from social media, weather providers, traffic providers, event feeds, and news publishers. Production implementations should apply privacy-preserving aggregation, respect platform terms of service, enforce retention limits, monitor bias across districts and languages, and avoid individual-level inference.

## Contributing

1. Create a feature branch from `main`.
2. Install dependencies with `make setup`.
3. Run `make format`, `make lint`, `make type-check`, and `make test` before opening a pull request.
4. Keep changes scoped to a single logical concern and use semantic commit messages.

## License

MIT

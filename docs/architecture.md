# UEIP System Architecture

## Overview

The Urban Emotional Intelligence Platform (UEIP) is a real-time city mood monitoring system that aggregates data from multiple sources to compute a unified "City Mood Score" for Jakarta, Indonesia.

## System Components

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              UEIP Platform                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │   Twitter    │    │    TomTom    │    │  OpenWeather │              │
│  │   API        │    │    Traffic   │    │     API      │              │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘              │
│         │                   │                   │                        │
│         └───────────────────┼───────────────────┘                        │
│                             │                                           │
│                    ┌────────▼────────┐                                 │
│                    │  Data Collectors  │                                │
│                    │  (Airflow DAGs)    │                                │
│                    └────────┬────────┘                                 │
│                             │                                           │
│                    ┌────────▼────────┐                                 │
│                    │  Apache Kafka   │                                 │
│                    │  (Event Bus)    │                                 │
│                    └────────┬────────┘                                 │
│                             │                                           │
│         ┌───────────────────┼───────────────────┐                      │
│         │                   │                   │                      │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌──────▼──────┐                 │
│  │  PostgreSQL │   │    Redis    │   │   MLflow    │                 │
│  │  (Primary   │   │   (Cache)   │   │  (Tracking) │                 │
│  │   Storage)  │   │             │   │             │                 │
│  └─────────────┘   └─────────────┘   └─────────────┘                 │
│                             │                                           │
│                    ┌────────▼────────┐                                 │
│                    │  Signal Fusion  │                                 │
│                    │  & Mood Scoring │                                 │
│                    └────────┬────────┘                                 │
│                             │                                           │
│         ┌───────────────────┼───────────────────┐                      │
│         │                   │                   │                      │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌──────▼──────┐                 │
│  │  FastAPI    │   │  Streamlit  │   │  TFT Model  │                 │
│  │  (REST API) │   │ (Dashboard) │   │ (Forecast)  │                 │
│  └─────────────┘   └─────────────┘   └─────────────┘                 │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Data Flow

1. **Collection**: Data Collectors (Airflow DAGs) fetch data from external APIs
2. **Ingestion**: Data is pushed to Kafka topics for reliable delivery
3. **Storage**: Consumers write data to PostgreSQL (primary storage) and Redis (cache)
4. **Processing**: Signal Fusion Engine normalizes and fuses signals
5. **ML**: NLP models (IndoBERT) extract emotions; TFT model forecasts 72h ahead
6. **API**: FastAPI serves real-time data and predictions
7. **Visualization**: Streamlit dashboard provides interactive visualizations

## Component Interaction Matrix

| Component | Consumes From | Produces To | Scaling Strategy |
|-----------|----------------|-------------|------------------|
| Data Collectors | External APIs | Kafka | Horizontal (multiple DAGs) |
| Kafka Consumers | Kafka | PostgreSQL, Redis | Horizontal (consumer groups) |
| Signal Fusion | PostgreSQL | mood_scores table | Vertical (CPU bound) |
| Sentiment Model | PostgreSQL | sentiment_results | GPU for training, CPU for inference |
| TFT Model | feature store | mood_predictions | GPU for training |
| FastAPI | PostgreSQL, Redis | HTTP responses | Horizontal (K8s HPA) |
| Streamlit | FastAPI | Web UI | Vertical (single instance) |

## Scalability Notes

### Horizontal Scaling
- **FastAPI**: Kubernetes HPA with CPU/memory metrics (min 2, max 8 replicas)
- **Kafka Consumers**: Consumer groups auto-scale with partition count
- **Data Collectors**: Multiple Airflow workers handle parallel ingestion

### Vertical Scaling
- **Signal Fusion**: CPU-bound processing benefits from more cores
- **ML Models**: Training requires GPU; inference runs on CPU
- **PostgreSQL**: Read replicas for query-heavy workloads

### Bottlenecks & Mitigations
- **NLP Inference**: Batch processing, model quantization
- **Database Writes**: Connection pooling, async writes
- **Real-time Predictions**: Redis caching with 1h TTL

"""Configuration loading utilities for the UEIP runtime."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file into os.environ before any config resolution
load_dotenv()

ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")
DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


class ProjectCoordinates(BaseModel):
    """Geospatial configuration for the target city."""

    lat: float
    lon: float
    radius_km: int


class ProjectConfig(BaseModel):
    """Project metadata for UEIP."""

    name: str
    version: str
    city: str
    timezone: str
    city_coordinates: ProjectCoordinates


class PostgresConfig(BaseModel):
    """PostgreSQL connection settings."""

    host: str
    port: int
    database: str
    user: str
    password: str
    pool_size: int
    max_overflow: int


class TimescaleConfig(BaseModel):
    """TimescaleDB retention and chunk configuration."""

    chunk_interval: str
    retention_policy: str


class RedisConfig(BaseModel):
    """Redis cache configuration."""

    host: str
    port: int
    db: int
    ttl_seconds: int


class DatabaseConfig(BaseModel):
    """Database layer configuration bundle."""

    postgres: PostgresConfig
    timescaledb: TimescaleConfig
    redis: RedisConfig


class TwitterSourceConfig(BaseModel):
    """Twitter collector configuration."""

    max_tweets_per_hour: int
    languages: list[str]
    keywords: list[str]
    geo_radius: str


class WeatherSourceConfig(BaseModel):
    """Weather collector configuration."""

    provider: str
    update_interval_minutes: int
    metrics: list[str]


class TrafficSourceConfig(BaseModel):
    """Traffic collector configuration."""

    provider: str
    grid_resolution: str
    update_interval_minutes: int
    congestion_threshold: float


class NewsSourceConfig(BaseModel):
    """News collector configuration."""

    max_articles_per_hour: int
    sources: list[str]
    lookback_hours: int


class DataSourcesConfig(BaseModel):
    """External data source configuration bundle."""

    twitter: TwitterSourceConfig
    weather: WeatherSourceConfig
    traffic: TrafficSourceConfig
    news: NewsSourceConfig


class SentimentConfig(BaseModel):
    """Sentiment model configuration."""

    model_name: str
    fine_tuned_model_path: str
    batch_size: int
    max_length: int
    emotion_labels: list[str]
    confidence_threshold: float


class TopicModelConfig(BaseModel):
    """Topic modeling configuration."""

    model_name: str
    embedding_model: str
    min_topic_size: int
    n_topics: int
    update_interval_hours: int


class NlpConfig(BaseModel):
    """NLP configuration bundle."""

    sentiment: SentimentConfig
    topic_model: TopicModelConfig


class FusionWeights(BaseModel):
    """Fusion weight configuration."""

    social_media: float
    weather: float
    traffic: float
    news: float
    events: float


class FusionConfig(BaseModel):
    """Signal fusion configuration."""

    weights: FusionWeights
    mood_dimensions: list[str]
    score_range: list[int]
    smoothing_window_hours: int


class PredictionFeatures(BaseModel):
    """Prediction feature schema configuration."""

    time_varying_known: list[str]
    time_varying_unknown: list[str]
    static_categoricals: list[str]


class PredictionConfig(BaseModel):
    """Forecasting configuration."""

    model: str
    horizon_hours: int
    lookback_hours: int
    update_frequency_hours: int
    features: PredictionFeatures


class MlflowConfig(BaseModel):
    """MLflow tracking configuration."""

    tracking_uri: str
    experiment_name: str
    artifact_location: str


class DriftDetectionConfig(BaseModel):
    """Model drift monitoring configuration."""

    reference_window_days: int
    test_window_hours: int
    alert_threshold: float


class PerformanceMonitoringConfig(BaseModel):
    """Performance monitoring thresholds."""

    mae_alert_threshold: float
    retrain_trigger_mae: float


class MonitoringConfig(BaseModel):
    """Monitoring configuration bundle."""

    drift_detection: DriftDetectionConfig
    performance: PerformanceMonitoringConfig


class AppConfig(BaseModel):
    """Typed UEIP application configuration."""

    project: ProjectConfig
    database: DatabaseConfig
    data_sources: DataSourcesConfig
    nlp: NlpConfig
    fusion: FusionConfig
    prediction: PredictionConfig
    mlflow: MlflowConfig
    monitoring: MonitoringConfig


class Settings(BaseSettings):
    """Environment-backed runtime settings for UEIP."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production"] = Field(
        alias="APP_ENV",
    )
    log_level: str = Field(alias="LOG_LEVEL")
    secret_key: str = Field(alias="SECRET_KEY")
    api_host: str = Field(alias="API_HOST")
    api_port: int = Field(alias="API_PORT")
    postgres_host: str = Field(alias="POSTGRES_HOST")
    postgres_port: int = Field(alias="POSTGRES_PORT")
    postgres_db: str = Field(alias="POSTGRES_DB")
    postgres_user: str = Field(alias="POSTGRES_USER")
    postgres_password: str = Field(alias="POSTGRES_PASSWORD")
    redis_host: str = Field(alias="REDIS_HOST")
    redis_port: int = Field(alias="REDIS_PORT")
    kafka_bootstrap_servers: str = Field(alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_tweets: str = Field(alias="KAFKA_TOPIC_TWEETS")
    kafka_topic_weather: str = Field(alias="KAFKA_TOPIC_WEATHER")
    kafka_topic_traffic: str = Field(alias="KAFKA_TOPIC_TRAFFIC")
    kafka_topic_news: str = Field(alias="KAFKA_TOPIC_NEWS")
    kafka_topic_mood_scores: str = Field(alias="KAFKA_TOPIC_MOOD_SCORES")
    twitter_bearer_token: str = Field(alias="TWITTER_BEARER_TOKEN")
    openweathermap_api_key: str = Field(alias="OPENWEATHERMAP_API_KEY")
    tomtom_api_key: str = Field(alias="TOMTOM_API_KEY")
    newsapi_key: str = Field(alias="NEWSAPI_KEY")
    google_maps_api_key: str = Field(alias="GOOGLE_MAPS_API_KEY")
    eventbrite_api_token: str = Field(alias="EVENTBRITE_API_TOKEN")
    mlflow_tracking_uri: str = Field(alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(alias="MLFLOW_EXPERIMENT_NAME")
    aws_access_key_id: str = Field(alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(alias="AWS_SECRET_ACCESS_KEY")
    mlflow_s3_endpoint_url: str = Field(alias="MLFLOW_S3_ENDPOINT_URL")
    airflow_uid: int = Field(alias="AIRFLOW_UID")
    airflow__core__fernet_key: str = Field(alias="AIRFLOW__CORE__FERNET_KEY")

    @property
    def sqlalchemy_async_url(self) -> str:
        """Build the async SQLAlchemy database URL."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_sync_url(self) -> str:
        """Build the synchronous SQLAlchemy database URL."""
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        """Build the Redis connection URL."""
        return f"redis://{self.redis_host}:{self.redis_port}/0"

    @property
    def debug(self) -> bool:
        """Return True if running in development mode."""
        return self.app_env == "development"

    @property
    def cors_origins(self) -> list[str]:
        """Return allowed CORS origins."""
        return ["*"] if self.debug else []


def _resolve_value(value: object) -> object:
    """Resolve environment placeholders recursively."""
    if isinstance(value, dict):
        return {key: _resolve_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_value(item) for item in value]
    if not isinstance(value, str):
        return value

    def replacer(match: re.Match[str]) -> str:
        variable_name = match.group(1)
        variable_value = os.getenv(variable_name)
        if variable_value is None:
            raise ValueError(f"Missing required environment variable: {variable_name}")
        return variable_value

    return ENV_PATTERN.sub(replacer, value)


def load_config(config_path: str = str(DEFAULT_CONFIG_PATH)) -> dict[str, object]:
    """Load YAML configuration and resolve environment variables."""
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise ValueError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as config_file:
        payload = yaml.safe_load(config_file) or {}
    return _resolve_value(payload)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache environment-backed settings."""
    return Settings()

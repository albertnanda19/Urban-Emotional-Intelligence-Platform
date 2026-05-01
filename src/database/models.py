"""SQLAlchemy ORM models for UEIP operational and analytical data."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    ARRAY,
    DECIMAL,
    DateTime,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base declarative class for all UEIP ORM models."""


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


class RawTweet(Base):
    """Store raw tweets collected for Jakarta emotion analysis."""

    __tablename__ = "raw_tweets"

    __table_args__ = (
        PrimaryKeyConstraint("id", "collected_at", name="pk_raw_tweets"),
        UniqueConstraint("tweet_id", "collected_at", name="uq_raw_tweets_tweet_id_collected_at"),
        Index("ix_raw_tweets_collected_at_brin", "collected_at", postgresql_using="brin"),
        Index("ix_raw_tweets_raw_json_gin", "raw_json", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    tweet_id: Mapped[str] = mapped_column(String(30), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_text: Mapped[str | None] = mapped_column(Text)
    author_id: Mapped[str | None] = mapped_column(String(30))
    author_location: Mapped[str | None] = mapped_column(String(255))
    lat: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    lon: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    language: Mapped[str | None] = mapped_column(String(10))
    retweet_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    like_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    reply_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    keywords_matched: Mapped[list[str] | None] = mapped_column(ARRAY(String()))
    raw_json: Mapped[dict[str, object] | None] = mapped_column(JSONB)

    __table_args__ = (
        Index("ix_raw_tweets_collected_at_brin", "collected_at", postgresql_using="brin"),
        Index("ix_raw_tweets_raw_json_gin", "raw_json", postgresql_using="gin"),
    )


class WeatherReading(Base):
    """Store weather and air quality readings for Jakarta."""

    __tablename__ = "weather_readings"

    __table_args__ = (
        PrimaryKeyConstraint("id", "recorded_at", name="pk_weather_readings"),
        Index(
            "ix_weather_readings_recorded_at_brin",
            "recorded_at",
            postgresql_using="brin",
        ),
        Index("ix_weather_readings_raw_json_gin", "raw_json", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, primary_key=True)
    temp_celsius: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    feels_like_celsius: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    humidity_pct: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    wind_speed_ms: Mapped[Decimal | None] = mapped_column(DECIMAL(6, 2))
    wind_direction_deg: Mapped[int | None] = mapped_column(Integer)
    pressure_hpa: Mapped[Decimal | None] = mapped_column(DECIMAL(7, 2))
    visibility_m: Mapped[int | None] = mapped_column(Integer)
    aqi: Mapped[int | None] = mapped_column(Integer)
    aqi_category: Mapped[str | None] = mapped_column(String(20))
    uv_index: Mapped[Decimal | None] = mapped_column(DECIMAL(4, 1))
    condition_code: Mapped[int | None] = mapped_column(Integer)
    condition_description: Mapped[str | None] = mapped_column(String(100))
    precipitation_mm: Mapped[Decimal | None] = mapped_column(
        DECIMAL(6, 2),
        default=Decimal("0"),
        server_default="0",
    )
    raw_json: Mapped[dict[str, object] | None] = mapped_column(JSONB)


class TrafficReading(Base):
    """Store TomTom traffic readings for Jakarta districts."""

    __tablename__ = "traffic_readings"

    __table_args__ = (
        PrimaryKeyConstraint("id", "recorded_at", name="pk_traffic_readings"),
        Index(
            "ix_traffic_readings_recorded_at_brin",
            "recorded_at",
            postgresql_using="brin",
        ),
        Index("ix_traffic_readings_district_id", "district_id"),
        Index("ix_traffic_readings_raw_json_gin", "raw_json", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, primary_key=True)
    district_id: Mapped[str] = mapped_column(String(50), nullable=False)
    district_name: Mapped[str | None] = mapped_column(String(100))
    congestion_index: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 4))
    avg_speed_kmh: Mapped[Decimal | None] = mapped_column(DECIMAL(6, 2))
    free_flow_speed_kmh: Mapped[Decimal | None] = mapped_column(DECIMAL(6, 2))
    jam_factor: Mapped[Decimal | None] = mapped_column(DECIMAL(4, 2))
    incident_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    lat: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    lon: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    raw_json: Mapped[dict[str, object] | None] = mapped_column(JSONB)


class NewsArticle(Base):
    """Store news articles relevant to Jakarta mood indicators."""

    __tablename__ = "news_articles"

    __table_args__ = (
        PrimaryKeyConstraint("id", "published_at", name="pk_news_articles"),
        UniqueConstraint("article_id", "published_at", name="uq_news_articles_article_id_published_at"),
        Index(
            "ix_news_articles_published_at_brin",
            "published_at",
            postgresql_using="brin",
        ),
        Index("ix_news_articles_raw_json_gin", "raw_json", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    content: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    source_name: Mapped[str | None] = mapped_column(String(100))
    source_domain: Mapped[str | None] = mapped_column(String(100))
    author: Mapped[str | None] = mapped_column(String(255))
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, primary_key=True)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    category: Mapped[str | None] = mapped_column(String(50))
    keywords: Mapped[list[str] | None] = mapped_column(ARRAY(String()))
    raw_json: Mapped[dict[str, object] | None] = mapped_column(JSONB)


class CityEvent(Base):
    """Store city-scale event signals that can influence public mood."""

    __tablename__ = "city_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    event_type: Mapped[str | None] = mapped_column(String(50))
    severity: Mapped[str | None] = mapped_column(String(20))
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    location_name: Mapped[str | None] = mapped_column(String(255))
    lat: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    lon: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 7))
    expected_attendance: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )


class SentimentResult(Base):
    """Store sentiment inference results for tweets and articles."""

    __tablename__ = "sentiment_results"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    source_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    analyzed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    emotion_label: Mapped[str] = mapped_column(String(20), nullable=False)
    emotion_score: Mapped[Decimal | None] = mapped_column(DECIMAL(6, 5))
    all_scores: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    model_version: Mapped[str | None] = mapped_column(String(50))
    processing_time_ms: Mapped[int | None] = mapped_column(Integer)

    __table_args__ = (
        Index(
            "ix_sentiment_results_analyzed_at_brin",
            "analyzed_at",
            postgresql_using="brin",
        ),
        Index("ix_sentiment_results_source_id", "source_id"),
        Index("ix_sentiment_results_all_scores_gin", "all_scores", postgresql_using="gin"),
        Index(
            "ix_sentiment_results_analyzed_at_desc_source_type",
            text("analyzed_at DESC"),
            "source_type",
        ),
    )


class TopicAssignment(Base):
    """Store topic model assignments for raw content."""

    __tablename__ = "topic_assignments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    source_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    topic_id: Mapped[int] = mapped_column(Integer, nullable=False)
    topic_label: Mapped[str | None] = mapped_column(String(200))
    topic_probability: Mapped[Decimal | None] = mapped_column(DECIMAL(6, 5))
    analyzed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    __table_args__ = (Index("ix_topic_assignments_source_id", "source_id"),)


class MoodScore(Base):
    """Store fused city mood scores across different scoring cadences."""

    __tablename__ = "mood_scores"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, default=uuid.uuid4)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    score_type: Mapped[str | None] = mapped_column(String(20))
    overall_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    anxiety_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    joy_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    frustration_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    fatigue_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    anger_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    tweet_volume: Mapped[int | None] = mapped_column(Integer)
    dominant_topic_id: Mapped[int | None] = mapped_column(Integer)
    dominant_topic_label: Mapped[str | None] = mapped_column(String(200))
    weather_contribution: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    traffic_contribution: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    social_contribution: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    news_contribution: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    events_contribution: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    contributing_factors: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    model_version: Mapped[str | None] = mapped_column(String(50))

    __table_args__ = (
        PrimaryKeyConstraint("id", "scored_at", name="pk_mood_scores"),
        Index("ix_mood_scores_scored_at_brin", "scored_at", postgresql_using="brin"),
        Index(
            "ix_mood_scores_contributing_factors_gin",
            "contributing_factors",
            postgresql_using="gin",
        ),
        Index(
            "ix_mood_scores_scored_at_desc_score_type",
            text("scored_at DESC"),
            "score_type",
        ),
    )


class MoodPrediction(Base):
    """Store forecasted mood values and retrospective evaluation metrics."""

    __tablename__ = "mood_predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, default=uuid.uuid4)
    prediction_made_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    target_hour: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    predicted_overall_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    predicted_anxiety: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    predicted_joy: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    predicted_frustration: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    confidence_lower: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    confidence_upper: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    confidence_q10: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    confidence_q90: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    horizon_hours: Mapped[int | None] = mapped_column(Integer)
    model_version: Mapped[str | None] = mapped_column(String(50))
    shap_values: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    actual_score: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 2))
    mae: Mapped[Decimal | None] = mapped_column(DECIMAL(5, 4))

    __table_args__ = (
        PrimaryKeyConstraint("id", "prediction_made_at", name="pk_mood_predictions"),
        Index(
            "ix_mood_predictions_prediction_made_at_brin",
            "prediction_made_at",
            postgresql_using="brin",
        ),
        Index("ix_mood_predictions_shap_values_gin", "shap_values", postgresql_using="gin"),
    )


class PipelineRun(Base):
    """Store execution metadata for ingestion and processing pipelines."""

    __tablename__ = "pipeline_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    pipeline_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str | None] = mapped_column(String(20))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    records_processed: Mapped[int | None] = mapped_column(Integer)
    records_failed: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict[str, object] | None] = mapped_column("metadata", JSONB)

    __table_args__ = (
        Index("ix_pipeline_runs_metadata_gin", "metadata", postgresql_using="gin"),
    )

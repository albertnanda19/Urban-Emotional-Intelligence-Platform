"""Initial UEIP schema with TimescaleDB hypertables."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

TIMESTAMPTZ = postgresql.TIMESTAMP(timezone=True)
UUID = postgresql.UUID(as_uuid=True)
JSONB = postgresql.JSONB(astext_type=sa.Text())


def _create_hypertable(table_name: str, partition_column: str) -> None:
    op.execute(
        sa.text(
            f"""
            SELECT create_hypertable(
                '{table_name}',
                '{partition_column}',
                if_not_exists => TRUE,
                chunk_time_interval => INTERVAL '1 day'
            )
            """,
        ),
    )


def _add_compression_policy(table_name: str) -> None:
    op.execute(
        sa.text(
            f"ALTER TABLE {table_name} SET (timescaledb.compress, timescaledb.compress_segmentby = 'id')",
        ),
    )
    op.execute(
        sa.text(
            f"SELECT add_compression_policy('{table_name}', INTERVAL '7 days', if_not_exists => TRUE)",
        ),
    )


def _add_retention_policy(table_name: str) -> None:
    op.execute(
        sa.text(
            f"SELECT add_retention_policy('{table_name}', INTERVAL '90 days', if_not_exists => TRUE)",
        ),
    )


def upgrade() -> None:
    op.execute(sa.text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
    op.execute(sa.text("CREATE EXTENSION IF NOT EXISTS timescaledb"))

    op.create_table(
        "raw_tweets",
        sa.Column("id", UUID, nullable=False, server_default=sa.text("gen_random_uuid()")),
        sa.Column("tweet_id", sa.String(length=30), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("cleaned_text", sa.Text()),
        sa.Column("author_id", sa.String(length=30)),
        sa.Column("author_location", sa.String(length=255)),
        sa.Column("lat", sa.Numeric(10, 7)),
        sa.Column("lon", sa.Numeric(10, 7)),
        sa.Column("language", sa.String(length=10)),
        sa.Column("retweet_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("like_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reply_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("collected_at", TIMESTAMPTZ, nullable=False),
        sa.Column("created_at", TIMESTAMPTZ, nullable=False),
        sa.Column("keywords_matched", postgresql.ARRAY(sa.String())),
        sa.Column("raw_json", JSONB),
        sa.PrimaryKeyConstraint("id", "collected_at", name="pk_raw_tweets"),
        sa.UniqueConstraint("tweet_id", "collected_at", name="uq_raw_tweets_tweet_id_collected_at"),
    )

    op.create_table(
        "weather_readings",
        sa.Column("id", UUID, nullable=False),
        sa.Column("recorded_at", TIMESTAMPTZ, nullable=False),
        sa.PrimaryKeyConstraint("id", "recorded_at", name="pk_weather_readings"),
        sa.Column("temp_celsius", sa.Numeric(5, 2)),
        sa.Column("feels_like_celsius", sa.Numeric(5, 2)),
        sa.Column("humidity_pct", sa.Numeric(5, 2)),
        sa.Column("wind_speed_ms", sa.Numeric(6, 2)),
        sa.Column("wind_direction_deg", sa.Integer()),
        sa.Column("pressure_hpa", sa.Numeric(7, 2)),
        sa.Column("visibility_m", sa.Integer()),
        sa.Column("aqi", sa.Integer()),
        sa.Column("aqi_category", sa.String(length=20)),
        sa.Column("uv_index", sa.Numeric(4, 1)),
        sa.Column("condition_code", sa.Integer()),
        sa.Column("condition_description", sa.String(length=100)),
        sa.Column("precipitation_mm", sa.Numeric(6, 2), server_default="0"),
        sa.Column("raw_json", JSONB),
    )

    op.create_table(
        "traffic_readings",
        sa.Column("id", UUID, nullable=False),
        sa.Column("recorded_at", TIMESTAMPTZ, nullable=False),
        sa.PrimaryKeyConstraint("id", "recorded_at", name="pk_traffic_readings"),
        sa.Column("district_id", sa.String(length=50), nullable=False),
        sa.Column("district_name", sa.String(length=100)),
        sa.Column("congestion_index", sa.Numeric(5, 4)),
        sa.Column("avg_speed_kmh", sa.Numeric(6, 2)),
        sa.Column("free_flow_speed_kmh", sa.Numeric(6, 2)),
        sa.Column("jam_factor", sa.Numeric(4, 2)),
        sa.Column("incident_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("lat", sa.Numeric(10, 7)),
        sa.Column("lon", sa.Numeric(10, 7)),
        sa.Column("raw_json", JSONB),
    )

    op.create_table(
        "news_articles",
        sa.Column("id", UUID, nullable=False),
        sa.Column("article_id", sa.String(length=64), nullable=False),
        sa.PrimaryKeyConstraint("id", "published_at", name="pk_news_articles"),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("content", sa.Text()),
        sa.Column("url", sa.Text()),
        sa.Column("source_name", sa.String(length=100)),
        sa.Column("source_domain", sa.String(length=100)),
        sa.Column("author", sa.String(length=255)),
        sa.Column("published_at", TIMESTAMPTZ, nullable=False),
        sa.Column("collected_at", TIMESTAMPTZ, nullable=False),
        sa.Column("category", sa.String(length=50)),
        sa.Column("keywords", postgresql.ARRAY(sa.String())),
        sa.Column("raw_json", JSONB),
        sa.UniqueConstraint("article_id", "published_at", name="uq_news_articles_article_id_published_at"),
    )

    op.create_table(
        "city_events",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("event_type", sa.String(length=50)),
        sa.Column("severity", sa.String(length=20)),
        sa.Column("start_time", TIMESTAMPTZ, nullable=False),
        sa.Column("end_time", TIMESTAMPTZ),
        sa.Column("location_name", sa.String(length=255)),
        sa.Column("lat", sa.Numeric(10, 7)),
        sa.Column("lon", sa.Numeric(10, 7)),
        sa.Column("expected_attendance", sa.Integer()),
        sa.Column("source", sa.String(length=100)),
        sa.Column("created_at", TIMESTAMPTZ, nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("event_id", name="uq_city_events_event_id"),
    )

    op.create_table(
        "sentiment_results",
        sa.Column("id", UUID, nullable=False),
        sa.Column("source_type", sa.String(length=20), nullable=False),
        sa.Column("source_id", UUID, nullable=False),
        sa.Column("analyzed_at", TIMESTAMPTZ, nullable=False),
        sa.Column("emotion_label", sa.String(length=20), nullable=False),
        sa.Column("emotion_score", sa.Numeric(6, 5)),
        sa.Column("all_scores", JSONB),
        sa.Column("model_version", sa.String(length=50)),
        sa.Column("processing_time_ms", sa.Integer()),
        sa.PrimaryKeyConstraint("id", "analyzed_at", name="pk_sentiment_results"),
    )

    op.create_table(
        "topic_assignments",
        sa.Column("id", UUID, nullable=False),
        sa.Column("source_type", sa.String(length=20), nullable=False),
        sa.Column("source_id", UUID, nullable=False),
        sa.Column("topic_id", sa.Integer(), nullable=False),
        sa.Column("topic_label", sa.String(length=200)),
        sa.Column("topic_probability", sa.Numeric(6, 5)),
        sa.Column("analyzed_at", TIMESTAMPTZ, nullable=False, server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("id", "analyzed_at", name="pk_topic_assignments"),
    )

    op.create_table(
        "mood_scores",
        sa.Column("id", UUID, nullable=False),
        sa.Column("scored_at", TIMESTAMPTZ, nullable=False),
        sa.Column("score_type", sa.String(length=20)),
        sa.Column("overall_score", sa.Numeric(5, 2)),
        sa.Column("anxiety_score", sa.Numeric(5, 2)),
        sa.Column("joy_score", sa.Numeric(5, 2)),
        sa.Column("frustration_score", sa.Numeric(5, 2)),
        sa.Column("fatigue_score", sa.Numeric(5, 2)),
        sa.Column("anger_score", sa.Numeric(5, 2)),
        sa.Column("tweet_volume", sa.Integer()),
        sa.Column("dominant_topic_id", sa.Integer()),
        sa.Column("dominant_topic_label", sa.String(length=200)),
        sa.Column("weather_contribution", sa.Numeric(5, 2)),
        sa.Column("traffic_contribution", sa.Numeric(5, 2)),
        sa.Column("social_contribution", sa.Numeric(5, 2)),
        sa.Column("news_contribution", sa.Numeric(5, 2)),
        sa.Column("events_contribution", sa.Numeric(5, 2)),
        sa.Column("contributing_factors", JSONB),
        sa.Column("model_version", sa.String(length=50)),
        sa.PrimaryKeyConstraint("id", "scored_at", name="pk_mood_scores"),
    )

    op.create_table(
        "mood_predictions",
        sa.Column("id", UUID, nullable=False),
        sa.Column("prediction_made_at", TIMESTAMPTZ, nullable=False),
        sa.Column("target_hour", TIMESTAMPTZ, nullable=False),
        sa.Column("predicted_overall_score", sa.Numeric(5, 2)),
        sa.Column("predicted_anxiety", sa.Numeric(5, 2)),
        sa.Column("predicted_joy", sa.Numeric(5, 2)),
        sa.Column("predicted_frustration", sa.Numeric(5, 2)),
        sa.Column("confidence_lower", sa.Numeric(5, 2)),
        sa.Column("confidence_upper", sa.Numeric(5, 2)),
        sa.Column("confidence_q10", sa.Numeric(5, 2)),
        sa.Column("confidence_q90", sa.Numeric(5, 2)),
        sa.Column("horizon_hours", sa.Integer()),
        sa.Column("model_version", sa.String(length=50)),
        sa.Column("shap_values", JSONB),
        sa.Column("feature_importance", JSONB),
        sa.Column("actual_score", sa.Numeric(5, 2)),
        sa.Column("mae", sa.Numeric(8, 4)),
        sa.PrimaryKeyConstraint("id", "prediction_made_at", name="pk_mood_predictions"),
    )

    op.create_table(
        "pipeline_runs",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("pipeline_name", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=20)),
        sa.Column("started_at", TIMESTAMPTZ, nullable=False),
        sa.Column("finished_at", TIMESTAMPTZ),
        sa.Column("records_processed", sa.Integer()),
        sa.Column("records_failed", sa.Integer()),
        sa.Column("error_message", sa.Text()),
        sa.Column("metadata", JSONB),
        sa.UniqueConstraint("run_id", name="uq_pipeline_runs_run_id"),
    )

    _create_hypertable("raw_tweets", "collected_at")
    _create_hypertable("weather_readings", "recorded_at")
    _create_hypertable("traffic_readings", "recorded_at")
    _create_hypertable("news_articles", "published_at")
    _create_hypertable("sentiment_results", "analyzed_at")
    _create_hypertable("mood_scores", "scored_at")
    _create_hypertable("mood_predictions", "prediction_made_at")

    op.create_index("ix_raw_tweets_collected_at_brin", "raw_tweets", ["collected_at"], postgresql_using="brin")
    op.create_index("ix_raw_tweets_raw_json_gin", "raw_tweets", ["raw_json"], postgresql_using="gin")
    op.create_index("ix_weather_readings_recorded_at_brin", "weather_readings", ["recorded_at"], postgresql_using="brin")
    op.create_index("ix_weather_readings_raw_json_gin", "weather_readings", ["raw_json"], postgresql_using="gin")
    op.create_index("ix_traffic_readings_recorded_at_brin", "traffic_readings", ["recorded_at"], postgresql_using="brin")
    op.create_index("ix_traffic_readings_district_id", "traffic_readings", ["district_id"])
    op.create_index("ix_traffic_readings_raw_json_gin", "traffic_readings", ["raw_json"], postgresql_using="gin")
    op.create_index("ix_news_articles_published_at_brin", "news_articles", ["published_at"], postgresql_using="brin")
    op.create_index("ix_news_articles_raw_json_gin", "news_articles", ["raw_json"], postgresql_using="gin")
    op.create_index("ix_sentiment_results_source_id", "sentiment_results", ["source_id"])
    op.create_index("ix_sentiment_results_analyzed_at_brin", "sentiment_results", ["analyzed_at"], postgresql_using="brin")
    op.create_index("ix_sentiment_results_all_scores_gin", "sentiment_results", ["all_scores"], postgresql_using="gin")
    op.create_index(
        "ix_sentiment_results_analyzed_at_desc_source_type",
        "sentiment_results",
        [sa.text("analyzed_at DESC"), sa.text("source_type")],
    )
    op.create_index("ix_topic_assignments_source_id", "topic_assignments", ["source_id"])
    op.create_index("ix_mood_scores_scored_at_brin", "mood_scores", ["scored_at"], postgresql_using="brin")
    op.create_index("ix_mood_scores_contributing_factors_gin", "mood_scores", ["contributing_factors"], postgresql_using="gin")
    op.create_index(
        "ix_mood_scores_scored_at_desc_score_type",
        "mood_scores",
        [sa.text("scored_at DESC"), sa.text("score_type")],
    )
    op.create_index(
        "ix_mood_predictions_prediction_made_at_brin",
        "mood_predictions",
        ["prediction_made_at"],
        postgresql_using="brin",
    )
    op.create_index("ix_mood_predictions_shap_values_gin", "mood_predictions", ["shap_values"], postgresql_using="gin")
    op.create_index("ix_pipeline_runs_metadata_gin", "pipeline_runs", ["metadata"], postgresql_using="gin")

    for hypertable in (
        "raw_tweets",
        "weather_readings",
        "traffic_readings",
        "news_articles",
        "sentiment_results",
        "mood_scores",
        "mood_predictions",
    ):
        _add_compression_policy(hypertable)

    for raw_table in (
        "raw_tweets",
        "weather_readings",
        "traffic_readings",
        "news_articles",
    ):
        _add_retention_policy(raw_table)


def downgrade() -> None:
    op.drop_table("pipeline_runs")
    op.drop_table("mood_predictions")
    op.drop_table("mood_scores")
    op.drop_table("topic_assignments")
    op.drop_table("sentiment_results")
    op.drop_table("city_events")
    op.drop_table("news_articles")
    op.drop_table("traffic_readings")
    op.drop_table("weather_readings")
    op.drop_table("raw_tweets")

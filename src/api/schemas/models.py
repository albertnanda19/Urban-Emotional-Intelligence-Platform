"""Pydantic schema definitions for the UEIP API.

All schemas use Pydantic v2 with ORM compatibility for seamless database integration.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EmotionScoresResponse(BaseModel):
    """Emotion dimension scores for city mood.

    Attributes:
        anxiety: Anxiety level 0-100.
        joy: Joy level 0-100.
        frustration: Frustration level 0-100.
        fatigue: Fatigue level 0-100.
        anger: Anger level 0-100.
    """

    model_config = ConfigDict(from_attributes=True)

    anxiety: float = Field(ge=0, le=100, description="Anxiety level 0-100")
    joy: float = Field(ge=0, le=100, description="Joy level 0-100")
    frustration: float = Field(ge=0, le=100, description="Frustration level 0-100")
    fatigue: float = Field(ge=0, le=100, description="Fatigue level 0-100")
    anger: float = Field(ge=0, le=100, description="Anger level 0-100")


class SignalContributionResponse(BaseModel):
    """Signal source contribution to mood.

    Attributes:
        source: Source identifier (social, weather, traffic, news, events).
        direction: Direction of contribution (positive, negative, neutral).
        magnitude_pct: Contribution percentage 0-100.
        detail: Human-readable explanation.
    """

    model_config = ConfigDict(from_attributes=True)

    source: str
    direction: Literal["positive", "negative", "neutral"]
    magnitude_pct: float = Field(ge=0, le=100, description="Contribution percentage 0-100")
    detail: str


class FactorResponse(BaseModel):
    """Contributing factor to city mood.

    Attributes:
        factor_name: Human-readable factor name.
        factor_type: Type of factor (traffic, weather, social, news, event).
        direction: Direction of effect (positive, negative).
        magnitude: Importance score 0-1.
        detail: One-sentence explanation.
    """

    model_config = ConfigDict(from_attributes=True)

    factor_name: str
    factor_type: str = Field(default="traffic", description="Type of factor")
    direction: str = Field(default="neutral", description="Direction of effect")
    magnitude: float = Field(ge=0, le=1, default=0.5, description="Importance score 0-1")
    detail: str = Field(default="")


class CurrentMoodResponse(BaseModel):
    """Current city mood response.

    Attributes:
        scored_at: When the mood was computed.
        overall_score: City Mood Score 0-100 (50=neutral, <35=critical stress, >65=positive).
        stress_level: Categorized stress level.
        emotion_scores: Individual emotion dimension scores.
        dominant_emotion: Most prominent emotion.
        tweet_volume: Number of tweets in the hour.
        dominant_topic_label: Most discussed topic (if any).
        signal_contributions: Contributions by data source.
        contributing_factors: List of factors affecting mood.
        narrative: Human-readable mood explanation in Bahasa Indonesia.
        is_anomaly: Whether this is an anomalous reading.
        anomaly_explanation: Explanation if anomaly detected.
        model_version: Version of the scoring model.
        data_freshness_minutes: How many minutes ago was this computed.
    """

    model_config = ConfigDict(from_attributes=True)

    scored_at: datetime
    overall_score: float = Field(
        ge=0,
        le=100,
        description="City Mood Score 0-100. 50=neutral, <35=critical stress, >65=positive",
    )
    stress_level: Literal["critical", "high_stress", "elevated", "neutral", "positive", "very_positive"]
    emotion_scores: EmotionScoresResponse
    dominant_emotion: str
    tweet_volume: int
    dominant_topic_label: str | None = None
    signal_contributions: list[SignalContributionResponse]
    contributing_factors: list[FactorResponse]
    narrative: str = Field(description="Human-readable mood explanation in Bahasa Indonesia")
    is_anomaly: bool
    anomaly_explanation: str | None = None
    model_version: str
    data_freshness_minutes: int = Field(description="How many minutes ago was this computed")


class HourlyMoodResponse(BaseModel):
    """Hourly mood data point for timeline visualization.

    Attributes:
        scored_at: Timestamp for the data point.
        overall_score: Overall mood score 0-100.
        anxiety_score: Anxiety score 0-100.
        joy_score: Joy score 0-100.
        frustration_score: Frustration score 0-100.
        tweet_volume: Number of tweets in this hour.
    """

    model_config = ConfigDict(from_attributes=True)

    scored_at: datetime
    overall_score: float
    anxiety_score: float
    joy_score: float
    frustration_score: float
    tweet_volume: int


class MoodHistoryResponse(BaseModel):
    """Mood history response with aggregated data.

    Attributes:
        city: City identifier.
        timezone: Timezone for timestamps.
        from_time: Start of time range.
        to_time: End of time range.
        granularity: Data aggregation level.
        data_points: List of hourly or daily mood data.
        summary: Statistical summary (mean, min, max, std).
    """

    model_config = ConfigDict(from_attributes=True)

    city: str
    timezone: str
    from_time: datetime
    to_time: datetime
    granularity: Literal["hourly", "daily"]
    data_points: list[HourlyMoodResponse]
    summary: dict[str, Any] = Field(description="mean, min, max, std of overall_score in this window")


class HourlyPredictionResponse(BaseModel):
    """Single hourly prediction.

    Attributes:
        target_hour: Predicted timestamp (in WIB).
        point_estimate: Median prediction 0-100.
        confidence_lower_80: q10 prediction (80% CI lower bound).
        confidence_upper_80: q90 prediction (80% CI upper bound).
        confidence_lower_95: q02 prediction (95% CI lower bound).
        confidence_upper_95: q98 prediction (95% CI upper bound).
        stress_level: Categorized stress level.
        horizon_hours: Forecast horizon.
    """

    model_config = ConfigDict(from_attributes=True)

    target_hour: datetime
    point_estimate: float = Field(ge=0, le=100, description="Median prediction 0-100")
    confidence_lower_80: float
    confidence_upper_80: float
    confidence_lower_95: float
    confidence_upper_95: float
    stress_level: str
    horizon_hours: int


class PredictionResponse(BaseModel):
    """72-hour ahead prediction response.

    Attributes:
        generated_at: When prediction was generated.
        as_of: Data timestamp used for prediction.
        predictions: List of hourly predictions.
        feature_importance: Top features and their importance scores.
        model_version: TFT model version.
        confidence_score: Overall confidence metric.
        warning: Warning if model performance degraded.
    """

    model_config = ConfigDict(from_attributes=True)

    generated_at: datetime
    as_of: datetime
    predictions: list[HourlyPredictionResponse]
    feature_importance: dict[str, float]
    model_version: str
    confidence_score: float
    warning: str | None = Field(description="Warning if model performance has degraded")


class DistrictMoodResponse(BaseModel):
    """Mood/congestion data for a single district.

    Attributes:
        district_id: District identifier.
        district_name: Human-readable district name.
        lat: Latitude coordinate.
        lon: Longitude coordinate.
        congestion_index: Congestion level 0-1.
        congestion_category: Traffic congestion category.
        recorded_at: Timestamp.
    """

    model_config = ConfigDict(from_attributes=True)

    district_id: str
    district_name: str
    lat: float
    lon: float
    congestion_index: float
    congestion_category: Literal["free_flow", "light", "moderate", "heavy", "standstill"]
    recorded_at: datetime


class SpatialMoodResponse(BaseModel):
    """Spatial mood response for city map visualization.

    Attributes:
        recorded_at: Timestamp.
        districts: List of district-level data.
        city_congestion_index: City-wide weighted average.
        worst_districts: Top 5 most congested district names.
        best_districts: Top 5 least congested district names.
    """

    model_config = ConfigDict(from_attributes=True)

    recorded_at: datetime
    districts: list[DistrictMoodResponse]
    city_congestion_index: float
    worst_districts: list[str]
    best_districts: list[str]


class ModelPerformanceResponse(BaseModel):
    """Model performance metrics.

    Attributes:
        sentiment_model_version: IndoBERT model version.
        tft_model_version: TFT forecaster version.
        tft_mae_7d: MAE over last 7 days.
        tft_mae_24h: MAE over last 24 hours.
        sentiment_f1_macro: F1 macro score.
        data_completeness_pct: Percentage of hours with complete data.
        last_retrain_date: When model was last retrained.
        should_retrain: Whether retraining is recommended.
    """

    model_config = ConfigDict(from_attributes=True)

    sentiment_model_version: str
    tft_model_version: str
    tft_mae_7d: float
    tft_mae_24h: float
    sentiment_f1_macro: float
    data_completeness_pct: float = Field(
        description="% of last 24h hours with complete data",
    )
    last_retrain_date: datetime | None
    should_retrain: bool


class TopicResponse(BaseModel):
    """Active topic in city discussions.

    Attributes:
        topic_id: Topic identifier.
        topic_label: Human-readable topic label.
        keywords: Top keywords for the topic.
        frequency_pct: Percentage of texts in this topic.
        sentiment_tendency: Overall sentiment direction.
        mood_impact: How this topic affects mood.
    """

    model_config = ConfigDict(from_attributes=True)

    topic_id: int
    topic_label: str
    keywords: list[str]
    frequency_pct: float
    sentiment_tendency: Literal["positive", "negative", "neutral"]
    mood_impact: str


class HealthResponse(BaseModel):
    """System health status.

    Attributes:
        status: Overall health status.
        version: API version.
        timestamp: Health check timestamp.
        services: Individual service statuses.
        latest_mood_age_minutes: Age of latest mood data.
    """

    model_config = ConfigDict(from_attributes=True)

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    timestamp: datetime
    services: dict[str, Literal["up", "down", "slow"]]
    latest_mood_age_minutes: int | None


# Request Schemas

class MoodHistoryRequest(BaseModel):
    """Request for mood history.

    Attributes:
        hours: Hours of history to return (1-720).
        granularity: Aggregation level (hourly or daily).
        include_dimensions: Include all emotion dimensions.
    """

    model_config = ConfigDict(from_attributes=True)

    hours: int = Field(
        default=24,
        ge=1,
        le=720,
        description="Hours of history to return, max 720 (30 days)",
    )
    granularity: Literal["hourly", "daily"] = "hourly"
    include_dimensions: bool = Field(
        default=False,
        description="Include all emotion dimensions in response",
    )


class PredictionRequest(BaseModel):
    """Request for mood prediction.

    Attributes:
        horizon_hours: Forecast horizon 1-72.
        include_confidence: Include confidence intervals.
        include_feature_importance: Include feature importance.
    """

    model_config = ConfigDict(from_attributes=True)

    horizon_hours: int = Field(default=72, ge=1, le=72)
    include_confidence: bool = True
    include_feature_importance: bool = False

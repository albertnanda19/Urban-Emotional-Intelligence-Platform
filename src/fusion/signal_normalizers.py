"""Signal normalizers for converting raw data into standardized emotion signals.

This module provides normalizers for tweets, weather, traffic, news, and events
that convert raw data into SignalVector objects on the [-1, +1] scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.database.models import WeatherReading
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class SignalVector:
    """Standardized emotion signal vector.

    All dimensions range from -1 (maximum negative) to +1 (maximum positive).
    Confidence ranges from 0 to 1.

    Attributes:
        source: Source identifier (e.g., "social_media", "weather", "traffic").
        hour: Timestamp for the signal.
        anxiety: Anxiety level [-1, 1].
        joy: Joy level [-1, 1].
        frustration: Frustration level [-1, 1].
        fatigue: Fatigue level [-1, 1].
        anger: Anger level [-1, 1].
        confidence: Signal confidence [0, 1].
        metadata: Source-specific metadata.
    """

    source: str
    hour: datetime
    anxiety: float = 0.0
    joy: float = 0.0
    frustration: float = 0.0
    fatigue: float = 0.0
    anger: float = 0.0
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate all emotion dimensions are in [-1, 1] range."""
        for dim in ["anxiety", "joy", "frustration", "fatigue", "anger"]:
            value = getattr(self, dim)
            if not -1.0 <= value <= 1.0:
                raise ValueError(
                    f"SignalVector {self.source}.{dim}={value} is outside [-1, 1] range"
                )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"SignalVector {self.source}.confidence={self.confidence} is outside [0, 1] range"
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert SignalVector to dictionary."""
        return {
            "source": self.source,
            "hour": self.hour.isoformat(),
            "anxiety": self.anxiety,
            "joy": self.joy,
            "frustration": self.frustration,
            "fatigue": self.fatigue,
            "anger": self.anger,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


class TweetSentimentNormalizer:
    """Normalizer for tweet sentiment data.

    Converts sentiment results into weighted emotion distribution and maps
to mood dimensions with viral tweet weighting.
    """

    def __init__(self) -> None:
        """Initialize the normalizer."""
        self.config = load_config()
        # Maximum expected tweet volume for confidence calculation
        self.max_expected_volume = self.config.get("fusion", {}).get(
            "max_tweet_volume", 1000
        )

    def normalize(
        self,
        sentiment_results: pd.DataFrame,
        hour: datetime,
    ) -> SignalVector:
        """Normalize tweet sentiment data into a SignalVector.

        Args:
            sentiment_results: DataFrame with sentiment analysis results.
            hour: Target hour for the signal.

        Returns:
            SignalVector with emotion dimensions.
        """
        if sentiment_results.empty:
            LOGGER.warning(
                "no sentiment data for hour",
                source="tweet_normalizer",
                hour=hour.isoformat(),
            )
            return SignalVector(
                source="social_media",
                hour=hour,
                confidence=0.0,
                metadata={"tweet_count": 0},
            )

        # Filter for the given hour
        hour_start = hour.replace(minute=0, second=0, microsecond=0)
        hour_end = hour_start + pd.Timedelta(hours=1)

        mask = (
            pd.to_datetime(sentiment_results["processed_at"]) >= hour_start
        ) & (
            pd.to_datetime(sentiment_results["processed_at"]) < hour_end
        )
        hour_data = sentiment_results[mask]

        if hour_data.empty:
            return SignalVector(
                source="social_media",
                hour=hour,
                confidence=0.0,
                metadata={"tweet_count": 0},
            )

        # Calculate viral weights
        # Weight = 1 + log1p(retweet_count + like_count)
        if "retweet_count" in hour_data.columns and "like_count" in hour_data.columns:
            hour_data["viral_weight"] = 1 + np.log1p(
                hour_data["retweet_count"].fillna(0) + hour_data["like_count"].fillna(0)
            )
        else:
            hour_data["viral_weight"] = 1.0

        # Group by emotion label and compute weighted distribution
        emotion_weights = hour_data.groupby("emotion_label")["viral_weight"].sum()
        total_weight = emotion_weights.sum()

        if total_weight == 0:
            emotion_dist = {label: 0.0 for label in emotion_weights.index}
        else:
            emotion_dist = (emotion_weights / total_weight).to_dict()

        # Map to mood dimensions
        # anxiety_signal = fear_pct + anxiety_pct * 0.8
        anxiety = emotion_dist.get("fear", 0.0) + emotion_dist.get("anxiety", 0.0) * 0.8

        # joy_signal = joy_pct
        joy = emotion_dist.get("joy", 0.0)

        # frustration_signal = frustration_pct + anger_pct * 0.6
        frustration = emotion_dist.get("frustration", 0.0) + emotion_dist.get("anger", 0.0) * 0.6

        # fatigue_signal = sadness_pct * 0.7
        fatigue = emotion_dist.get("sadness", 0.0) * 0.7

        # anger_signal = anger_pct + frustration_pct * 0.4
        anger = emotion_dist.get("anger", 0.0) + emotion_dist.get("frustration", 0.0) * 0.4

        # Normalize all dimensions to [-1, 1]
        # Positive emotions (joy) map directly, negative emotions need negation
        anxiety = -min(anxiety, 1.0)  # High anxiety = negative signal
        joy = min(joy, 1.0)  # High joy = positive signal
        frustration = -min(frustration, 1.0)  # High frustration = negative signal
        fatigue = -min(fatigue, 1.0)  # High fatigue = negative signal
        anger = -min(anger, 1.0)  # High anger = negative signal

        # Clip to [-1, 1]
        anxiety = np.clip(anxiety, -1.0, 1.0)
        joy = np.clip(joy, -1.0, 1.0)
        frustration = np.clip(frustration, -1.0, 1.0)
        fatigue = np.clip(fatigue, -1.0, 1.0)
        anger = np.clip(anger, -1.0, 1.0)

        # Confidence based on tweet volume
        tweet_count = len(hour_data)
        confidence = min(tweet_count / self.max_expected_volume, 1.0)

        return SignalVector(
            source="social_media",
            hour=hour,
            anxiety=anxiety,
            joy=joy,
            frustration=frustration,
            fatigue=fatigue,
            anger=anger,
            confidence=confidence,
            metadata={
                "tweet_count": tweet_count,
                "emotion_distribution": emotion_dist,
                "total_weight": float(total_weight),
            },
        )


class WeatherMoodNormalizer:
    """Normalizer for weather data.

    Based on climatology research correlating weather conditions to mood.
    """

    def __init__(self) -> None:
        """Initialize the normalizer."""
        pass

    def normalize(
        self,
        weather_reading: WeatherReading | pd.Series | dict[str, Any],
    ) -> SignalVector:
        """Normalize weather data into a SignalVector.

        Args:
            weather_reading: Weather reading data.

        Returns:
            SignalVector with emotion dimensions.
        """
        # Extract values
        if isinstance(weather_reading, WeatherReading):
            temp = float(weather_reading.temp_celsius) if weather_reading.temp_celsius else 28.0
            humidity = float(weather_reading.humidity_pct) if weather_reading.humidity_pct else 70.0
            aqi = weather_reading.aqi if weather_reading.aqi else 50
            precip = float(weather_reading.precipitation_mm) if weather_reading.precipitation_mm else 0.0
            recorded_at = weather_reading.recorded_at
        elif isinstance(weather_reading, pd.Series):
            temp = weather_reading.get("temp_celsius", 28.0)
            humidity = weather_reading.get("humidity_pct", 70.0)
            aqi = weather_reading.get("aqi", 50)
            precip = weather_reading.get("precipitation_mm", 0.0)
            recorded_at = weather_reading.get("recorded_at", datetime.now(timezone.utc))
        else:
            temp = weather_reading.get("temp_celsius", 28.0)
            humidity = weather_reading.get("humidity_pct", 70.0)
            aqi = weather_reading.get("aqi", 50)
            precip = weather_reading.get("precipitation_mm", 0.0)
            recorded_at = weather_reading.get("recorded_at", datetime.now(timezone.utc))

        # Temperature stress: optimal is 24°C
        # Below 20 → slight positive (refreshing)
        # 25-30 → neutral
        # 30-34 → slightly negative
        # Above 35 → strongly negative (Jakarta hits 38°C)
        if temp < 20:
            temp_stress = -0.2  # Slightly positive (cool/refreshing)
        elif temp <= 30:
            temp_stress = max(0, (temp - 28) / 10)  # Slight stress above 28
        else:
            temp_stress = min(1.0, (temp - 28) / 10)  # Strong stress above 30

        # Humidity stress: optimal is 60%
        # Above 80% → strongly negative (Jakarta regularly exceeds 90%)
        humidity_stress = max(0, (humidity - 70) / 30)
        humidity_stress = min(1.0, humidity_stress)

        # AQI stress: <50 positive, 50-100 neutral, 100-150 negative, >150 strongly negative
        aqi_stress = max(0, (aqi - 50) / 150)
        aqi_stress = min(1.0, aqi_stress)

        # Rain effect: Light rain (0-5mm/hr) → slightly positive (cooling)
        # Heavy rain (>20mm/hr) → negative (flood anxiety)
        if precip < 5:
            rain_effect = 0.2  # Slightly positive (cooling)
        else:
            rain_effect = max(-1.0, -precip / 20)  # Negative for heavy rain

        # Combined weather anxiety (positive stress = negative mood)
        # Multiply by -1 to convert stress to mood signal
        weather_anxiety = -(
            temp_stress * 0.4 + humidity_stress * 0.3 + aqi_stress * 0.3
        )

        # Weather joy: light rain slightly positive
        weather_joy = rain_effect * 0.5 if precip < 5 else 0.0

        # Weather fatigue: high heat + humidity causes tiredness
        weather_fatigue = -(temp_stress * 0.3 + humidity_stress * 0.3)

        # Clip all to [-1, 1]
        anxiety = np.clip(weather_anxiety, -1.0, 1.0)
        joy = np.clip(weather_joy, -1.0, 1.0)
        fatigue = np.clip(weather_fatigue, -1.0, 1.0)

        return SignalVector(
            source="weather",
            hour=recorded_at,
            anxiety=anxiety,
            joy=joy,
            frustration=0.0,  # Weather doesn't directly cause frustration
            fatigue=fatigue,
            anger=0.0,  # Weather doesn't directly cause anger
            confidence=1.0,  # Weather is always measurable
            metadata={
                "temp_celsius": temp,
                "humidity_pct": humidity,
                "aqi": aqi,
                "precipitation_mm": precip,
                "temp_stress": temp_stress,
                "humidity_stress": humidity_stress,
                "aqi_stress": aqi_stress,
            },
        )


class TrafficMoodNormalizer:
    """Normalizer for traffic congestion data.

    Maps city-wide congestion to frustration and anxiety signals with
    population-weighted aggregation and rush hour amplification.
    """

    # District weights based on population density and business importance
    DISTRICT_WEIGHTS = {
        # Jakarta Pusat - high weight
        "menteng": 2.0,
        "gambir": 2.0,
        "tanah_abang": 2.0,
        "sawah_besar": 2.0,
        "kemayoran": 2.0,
        "senen": 2.0,
        "cempaka_putih": 2.0,
        "johar_baru": 2.0,
        # Jakarta Selatan business districts - highest weight
        "setiabudi": 2.5,
        "kebayoran_baru": 2.5,
        "mampang_prapatan": 2.5,
        "tebet": 2.0,
        "kebayoran_lama": 2.0,
        # Outer districts - base weight
        "default": 1.0,
    }

    def __init__(self) -> None:
        """Initialize the normalizer."""
        pass

    def normalize(
        self,
        traffic_readings: pd.DataFrame,
        hour: datetime,
    ) -> SignalVector:
        """Normalize traffic data into a SignalVector.

        Args:
            traffic_readings: DataFrame with traffic readings for all districts.
            hour: Target hour.

        Returns:
            SignalVector with emotion dimensions.
        """
        if traffic_readings.empty:
            LOGGER.warning(
                "no traffic data for hour",
                source="traffic_normalizer",
                hour=hour.isoformat(),
            )
            return SignalVector(
                source="traffic",
                hour=hour,
                confidence=0.0,
                metadata={"district_count": 0},
            )

        # Calculate weights for each district
        traffic_readings["weight"] = traffic_readings["district_id"].map(
            self.DISTRICT_WEIGHTS
        ).fillna(self.DISTRICT_WEIGHTS["default"])

        # Compute weighted city-wide congestion index
        weighted_congestion = np.average(
            traffic_readings["congestion_index"],
            weights=traffic_readings["weight"],
        )

        # Map to emotions
        # frustration_signal = -(congestion_index ** 1.5) — non-linear
        frustration = -(weighted_congestion ** 1.5)

        # anxiety_signal = -(congestion_index * 0.6)
        anxiety = -(weighted_congestion * 0.6)

        # Rush hour amplification
        hour_of_day = hour.hour
        is_rush_hour = hour_of_day in [7, 8, 9, 17, 18, 19]
        is_weekday = hour.weekday() < 5

        amplification = 1.0
        if is_rush_hour and is_weekday:
            amplification = 1.3

        # Severe gridlock detection
        # If congestion_index > 0.85 for 3+ consecutive districts
        high_congestion_districts = traffic_readings[
            traffic_readings["congestion_index"] > 0.85
        ]
        severe_gridlock = len(high_congestion_districts) >= 3

        if severe_gridlock:
            amplification *= 1.5

        # Apply amplification
        frustration *= amplification
        anxiety *= amplification

        # Clip to [-1, 1]
        frustration = np.clip(frustration, -1.0, 1.0)
        anxiety = np.clip(anxiety, -1.0, 1.0)

        # Confidence based on data coverage
        expected_districts = 44  # Total Jakarta districts
        actual_districts = len(traffic_readings)
        confidence = min(actual_districts / expected_districts, 1.0)

        return SignalVector(
            source="traffic",
            hour=hour,
            anxiety=anxiety,
            joy=0.0,
            frustration=frustration,
            fatigue=0.0,
            anger=0.0,
            confidence=confidence,
            metadata={
                "weighted_congestion": float(weighted_congestion),
                "district_count": actual_districts,
                "is_rush_hour": is_rush_hour,
                "severe_gridlock": severe_gridlock,
                "amplification": amplification,
            },
        )


class NewsSentimentNormalizer:
    """Normalizer for news sentiment data.

    Applies source credibility weighting and agenda-setting effects.
    """

    # Source credibility scores
    SOURCE_CREDIBILITY = {
        "kompas": 1.0,
        "tempo": 1.0,
        "cnn": 1.0,
        "cnnindonesia": 1.0,
        "tribun": 0.8,
        "detik": 0.9,
        "default": 0.6,
    }

    def __init__(self) -> None:
        """Initialize the normalizer."""
        pass

    def normalize(
        self,
        news_articles: pd.DataFrame,
        hour: datetime,
    ) -> SignalVector:
        """Normalize news sentiment data into a SignalVector.

        Args:
            news_articles: DataFrame with news articles and sentiment.
            hour: Target hour.

        Returns:
            SignalVector with emotion dimensions.
        """
        if news_articles.empty:
            LOGGER.warning(
                "no news data for hour",
                source="news_normalizer",
                hour=hour.isoformat(),
            )
            return SignalVector(
                source="news",
                hour=hour,
                confidence=0.0,
                metadata={"article_count": 0},
            )

        # Filter last 6 hours (news has longer lag effect)
        lookback_start = hour - pd.Timedelta(hours=6)
        mask = pd.to_datetime(news_articles["published_at"]) >= lookback_start
        recent_news = news_articles[mask]

        if recent_news.empty:
            return SignalVector(
                source="news",
                hour=hour,
                confidence=0.0,
                metadata={"article_count": 0},
            )

        # Apply source credibility weights
        def get_source_credibility(source_name: str) -> float:
            source_lower = source_name.lower()
            for key, value in self.SOURCE_CREDIBILITY.items():
                if key in source_lower:
                    return value
            return self.SOURCE_CREDIBILITY["default"]

        recent_news["credibility"] = recent_news["source_name"].apply(
            get_source_credibility
        )

        # Group by emotion and compute weighted distribution
        if "emotion_label" in recent_news.columns:
            emotion_weights = recent_news.groupby("emotion_label")["credibility"].sum()
        elif "sentiment_score" in recent_news.columns:
            # Convert sentiment score to emotion
            recent_news["emotion_label"] = recent_news["sentiment_score"].apply(
                lambda x: "positive" if x > 0.3 else "negative" if x < -0.3 else "neutral"
            )
            emotion_weights = recent_news.groupby("emotion_label")["credibility"].sum()
        else:
            emotion_weights = pd.Series({"neutral": 1.0})

        total_weight = emotion_weights.sum()
        if total_weight > 0:
            emotion_dist = (emotion_weights / total_weight).to_dict()
        else:
            emotion_dist = {}

        # Agenda-setting effect: amplify if same topic in 3+ articles
        if "topic" in recent_news.columns:
            topic_counts = recent_news["topic"].value_counts()
            agenda_topics = topic_counts[topic_counts >= 3].index.tolist()
            agenda_multiplier = 1.2 if len(agenda_topics) > 0 else 1.0
        else:
            agenda_multiplier = 1.0
            agenda_topics = []

        # Map to mood dimensions (same as tweets)
        joy = emotion_dist.get("joy", 0.0) + emotion_dist.get("positive", 0.0) * 0.7
        joy *= agenda_multiplier
        joy = min(joy, 1.0)

        anxiety = -(emotion_dist.get("fear", 0.0) + emotion_dist.get("anxiety", 0.0) * 0.8)
        anxiety *= agenda_multiplier

        frustration = -(emotion_dist.get("frustration", 0.0) + emotion_dist.get("negative", 0.0) * 0.5)
        frustration *= agenda_multiplier

        anger = -emotion_dist.get("anger", 0.0)
        anger *= agenda_multiplier

        fatigue = -emotion_dist.get("sadness", 0.0) * 0.7
        fatigue *= agenda_multiplier

        # Clip to [-1, 1]
        joy = np.clip(joy, -1.0, 1.0)
        anxiety = np.clip(anxiety, -1.0, 1.0)
        frustration = np.clip(frustration, -1.0, 1.0)
        anger = np.clip(anger, -1.0, 1.0)
        fatigue = np.clip(fatigue, -1.0, 1.0)

        # Confidence based on article volume and credibility
        article_count = len(recent_news)
        avg_credibility = recent_news["credibility"].mean()
        confidence = min(article_count / 20, 1.0) * avg_credibility

        return SignalVector(
            source="news",
            hour=hour,
            anxiety=anxiety,
            joy=joy,
            frustration=frustration,
            fatigue=fatigue,
            anger=anger,
            confidence=confidence,
            metadata={
                "article_count": article_count,
                "agenda_topics": agenda_topics,
                "agenda_multiplier": agenda_multiplier,
                "avg_credibility": float(avg_credibility),
            },
        )


class EventsMoodNormalizer:
    """Normalizer for city events data.

    Combines active and upcoming event effects on mood.
    """

    def __init__(self) -> None:
        """Initialize the normalizer."""
        pass

    def normalize(
        self,
        active_events: list[dict[str, Any]],
        upcoming_events: list[dict[str, Any]],
        hour: datetime,
    ) -> SignalVector:
        """Normalize events data into a SignalVector.

        Args:
            active_events: List of currently active events.
            upcoming_events: List of events in next 24 hours.
            hour: Target hour.

        Returns:
            SignalVector with emotion dimensions.
        """
        # Initialize emotion accumulators
        joy = 0.0
        anxiety = 0.0
        frustration = 0.0
        fatigue = 0.0
        anger = 0.0

        # Process active events
        for event in active_events:
            event_type = event.get("event_type", "").lower()
            severity = event.get("severity", "low")

            # Severity multiplier
            severity_mult = {"low": 0.5, "medium": 1.0, "high": 1.5, "critical": 2.0}.get(
                severity, 1.0
            )

            if event_type == "public_holiday":
                joy += 0.6 * severity_mult
                fatigue -= 0.3 * severity_mult  # People are relaxed

            elif event_type == "transit_disruption":
                frustration -= 0.7 * severity_mult
                anxiety -= 0.4 * severity_mult

            elif event_type == "concert":
                joy += 0.3 * severity_mult
                frustration -= 0.2 * severity_mult  # Secondary congestion effect

            elif event_type == "weather_alert":
                anxiety -= 0.5 * severity_mult

            elif event_type == "sports":
                joy += 0.4 * severity_mult

            elif event_type == "religious":
                joy += 0.2 * severity_mult

        # Process upcoming events (next 24 hours)
        for event in upcoming_events:
            event_type = event.get("event_type", "").lower()
            hours_until = event.get("hours_until", 24)

            # Pre-holiday effect (only if within 24 hours)
            if event_type == "public_holiday" and hours_until <= 24:
                joy += 0.2

        # Sunday evening effect ("Sunday scaries")
        if hour.weekday() == 6 and hour.hour >= 18:  # Sunday evening
            anxiety -= 0.1

        # Cap each dimension at [-1, +1]
        joy = np.clip(joy, -1.0, 1.0)
        anxiety = np.clip(anxiety, -1.0, 1.0)
        frustration = np.clip(frustration, -1.0, 1.0)
        fatigue = np.clip(fatigue, -1.0, 1.0)
        anger = np.clip(anger, -1.0, 1.0)

        # Confidence based on number of events
        total_events = len(active_events) + len(upcoming_events)
        max_expected = 5  # Typical max events per day
        confidence = min(total_events / max_expected, 1.0)

        return SignalVector(
            source="events",
            hour=hour,
            anxiety=anxiety,
            joy=joy,
            frustration=frustration,
            fatigue=fatigue,
            anger=anger,
            confidence=confidence,
            metadata={
                "active_events_count": len(active_events),
                "upcoming_events_count": len(upcoming_events),
                "active_event_types": [e.get("event_type") for e in active_events],
            },
        )

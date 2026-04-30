"""Mood scoring engine for computing city mood scores.

This module provides valence computation, z-score normalization for anomaly
detection, and daily mood aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.database.connection import get_database_manager
from src.database.models import MoodScore
from src.fusion.signal_fuser import FusedSignal
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class DailyMoodSummary:
    """Summary of daily mood statistics.

    Attributes:
        date: Date of the summary.
        daily_mean: Mean overall score for the day.
        daily_min: Minimum overall score.
        daily_max: Maximum overall score.
        daily_std: Standard deviation of scores.
        peak_anxiety_hour: Hour with highest anxiety.
        peak_joy_hour: Hour with highest joy.
        peak_frustration_hour: Hour with highest frustration.
        most_volatile_window: Most volatile 3-hour window.
        dominant_emotion: Dominant emotion of the day.
        mood_scores: List of hourly MoodScore objects.
    """

    date: date
    daily_mean: float = 50.0
    daily_min: float = 50.0
    daily_max: float = 50.0
    daily_std: float = 0.0
    peak_anxiety_hour: int | None = None
    peak_joy_hour: int | None = None
    peak_frustration_hour: int | None = None
    most_volatile_window: str = ""
    dominant_emotion: str = "neutral"
    mood_scores: list[MoodScore] = field(default_factory=list)


@dataclass
class MoodScoreData:
    """Mood score data for a single hour.

    This is a dataclass representation of the MoodScore database model
    for use within the fusion pipeline.

    Attributes:
        hour: Timestamp for the mood score.
        overall_score: Overall mood score [0, 100].
        anxiety_score: Anxiety score [0, 100].
        joy_score: Joy score [0, 100].
        frustration_score: Frustration score [0, 100].
        fatigue_score: Fatigue score [0, 100].
        anger_score: Anger score [0, 100].
        is_anomaly: Whether this is an anomalous score.
        z_score: Z-score relative to historical baseline.
        signal_contributions: Source contributions with direction.
        contributing_factors: List of contributing factors.
    """

    hour: datetime
    overall_score: float = 50.0
    anxiety_score: float = 50.0
    joy_score: float = 50.0
    frustration_score: float = 50.0
    fatigue_score: float = 50.0
    anger_score: float = 50.0
    is_anomaly: bool = False
    z_score: float = 0.0
    signal_contributions: dict[str, dict[str, Any]] = field(default_factory=dict)
    contributing_factors: list[dict[str, Any]] = field(default_factory=list)

    def to_model(self) -> MoodScore:
        """Convert to database model."""
        return MoodScore(
            computed_at=self.hour,
            overall_score=self.overall_score,
            anxiety_score=self.anxiety_score,
            joy_score=self.joy_score,
            frustration_score=self.frustration_score,
            fatigue_score=self.fatigue_score,
            anger_score=self.anger_score,
            raw_weights=self.signal_contributions,
            contributing_factors=self.contributing_factors,
        )


class MoodScorer:
    """Computes mood scores from fused signals.

    This scorer provides:
    - Valence computation from emotion dimensions
    - [0, 100] scale mapping
    - Z-score normalization for anomaly detection
    - Hourly batch processing
    - Daily summary aggregation
    """

    # Anomaly detection threshold (|z-score| > 2.5)
    ANOMALY_THRESHOLD = 2.5

    def __init__(self) -> None:
        """Initialize the mood scorer."""
        self.config = load_config()
        self.db_manager = get_database_manager()

        # Load historical baseline statistics
        self._historical_baselines: dict[int, dict[str, float]] = {}
        self._load_historical_baselines()

        LOGGER.info(
            "mood scorer initialized",
            source="mood_scorer",
        )

    def _load_historical_baselines(self) -> None:
        """Load historical baseline statistics for each hour of week."""
        # In production, this would query the database
        # For now, use default neutral baselines
        for hour_of_week in range(24 * 7):  # 168 hours in a week
            self._historical_baselines[hour_of_week] = {
                "mean": 50.0,
                "std": 10.0,
            }

    def compute_mood_score(
        self,
        fused_signal: FusedSignal,
    ) -> MoodScoreData:
        """Compute mood score from fused signal.

        Args:
            fused_signal: Fused signal with emotion dimensions.

        Returns:
            MoodScoreData with computed scores.
        """
        # Step 1: Valence computation
        # valence = (joy - (anxiety + frustration + anger + fatigue) / 4) / 2
        negative_emotions = (
            fused_signal.anxiety +
            fused_signal.frustration +
            fused_signal.anger +
            fused_signal.fatigue
        ) / 4

        valence = (fused_signal.joy - negative_emotions) / 2

        # Valence is in range [-1, +1]
        valence = np.clip(valence, -1.0, 1.0)

        # Step 2: Map to [0, 100] scale
        # overall_score = (valence + 1) / 2 * 100
        # 50 = neutral, below 50 = negative mood, above 50 = positive mood
        overall_score = (valence + 1) / 2 * 100

        # Step 3: Individual dimension scores [0, 100]
        # anxiety_score = (1 + anxiety) / 2 * 100 — 100 = maximum anxiety
        anxiety_score = (1 + fused_signal.anxiety) / 2 * 100
        joy_score = (1 + fused_signal.joy) / 2 * 100
        frustration_score = (1 + fused_signal.frustration) / 2 * 100
        fatigue_score = (1 + fused_signal.fatigue) / 2 * 100
        anger_score = (1 + fused_signal.anger) / 2 * 100

        # Step 4: Z-score normalization for anomaly detection
        hour_of_week = fused_signal.hour.weekday() * 24 + fused_signal.hour.hour
        baseline = self._historical_baselines.get(hour_of_week, {"mean": 50.0, "std": 10.0})

        if baseline["std"] > 0:
            z_score = (overall_score - baseline["mean"]) / baseline["std"]
        else:
            z_score = 0.0

        # Flag as anomaly if |z_score| > 2.5
        is_anomaly = abs(z_score) > self.ANOMALY_THRESHOLD

        # Step 5: Contribution attribution
        signal_contributions = {}
        for source, pct in fused_signal.signal_contributions.items():
            # Determine direction based on overall signal
            if source == "social_media":
                net_effect = (
                    fused_signal.joy * 0.5 -
                    (fused_signal.anxiety + fused_signal.frustration + fused_signal.anger) * 0.5 / 3
                )
            elif source == "weather":
                net_effect = fused_signal.anxiety * (-1)  # Weather anxiety
            elif source == "traffic":
                net_effect = fused_signal.frustration * (-1)  # Traffic frustration
            elif source == "news":
                net_effect = (
                    fused_signal.joy * 0.3 -
                    (fused_signal.anxiety + fused_signal.frustration) * 0.7 / 2
                )
            elif source == "events":
                net_effect = fused_signal.joy * 0.7 - fused_signal.anxiety * 0.3
            else:
                net_effect = 0.0

            direction = "positive" if net_effect > 0 else "negative"
            magnitude_pct = pct

            signal_contributions[source] = {
                "direction": direction,
                "magnitude_pct": magnitude_pct,
                "net_effect": net_effect,
            }

        # Ensure contributions sum to 100%
        total_pct = sum(c["magnitude_pct"] for c in signal_contributions.values())
        if total_pct > 0 and abs(total_pct - 100.0) > 0.01:
            # Normalize to exactly 100%
            for source in signal_contributions:
                signal_contributions[source]["magnitude_pct"] *= 100.0 / total_pct

        return MoodScoreData(
            hour=fused_signal.hour,
            overall_score=float(overall_score),
            anxiety_score=float(anxiety_score),
            joy_score=float(joy_score),
            frustration_score=float(frustration_score),
            fatigue_score=float(fatigue_score),
            anger_score=float(anger_score),
            is_anomaly=is_anomaly,
            z_score=float(z_score),
            signal_contributions=signal_contributions,
            contributing_factors=[],  # Will be populated by attribution engine
        )

    def compute_hourly_batch(
        self,
        start_time: datetime,
        end_time: datetime,
        fused_signals: list[FusedSignal],
    ) -> list[MoodScoreData]:
        """Process every hour in range and compute mood scores.

        Args:
            start_time: Start of time range.
            end_time: End of time range.
            fused_signals: List of fused signals for each hour.

        Returns:
            List of MoodScoreData objects.
        """
        mood_scores = []

        for fused_signal in fused_signals:
            if start_time <= fused_signal.hour <= end_time:
                mood_score = self.compute_mood_score(fused_signal)
                mood_scores.append(mood_score)

        LOGGER.info(
            "hourly batch processing completed",
            source="mood_scorer",
            count=len(mood_scores),
            start=start_time.isoformat(),
            end=end_time.isoformat(),
        )

        return mood_scores

    def compute_daily_summary(
        self,
        date: date,
        hourly_scores: list[MoodScoreData],
    ) -> DailyMoodSummary:
        """Aggregate 24 hourly scores into daily summary.

        Args:
            date: Date for the summary.
            hourly_scores: List of hourly mood scores.

        Returns:
            DailyMoodSummary with aggregated statistics.
        """
        if not hourly_scores:
            return DailyMoodSummary(date=date)

        # Extract overall scores
        overall_scores = [s.overall_score for s in hourly_scores]

        # Calculate daily statistics
        daily_mean = np.mean(overall_scores)
        daily_min = np.min(overall_scores)
        daily_max = np.max(overall_scores)
        daily_std = np.std(overall_scores)

        # Find peak hours for each emotion
        anxiety_scores = [(s.hour.hour, s.anxiety_score) for s in hourly_scores]
        joy_scores = [(s.hour.hour, s.joy_score) for s in hourly_scores]
        frustration_scores = [(s.hour.hour, s.frustration_score) for s in hourly_scores]

        peak_anxiety_hour = max(anxiety_scores, key=lambda x: x[1])[0] if anxiety_scores else None
        peak_joy_hour = max(joy_scores, key=lambda x: x[1])[0] if joy_scores else None
        peak_frustration_hour = max(frustration_scores, key=lambda x: x[1])[0] if frustration_scores else None

        # Find most volatile 3-hour window
        if len(hourly_scores) >= 3:
            windows = []
            for i in range(len(hourly_scores) - 2):
                window_scores = overall_scores[i:i+3]
                window_std = np.std(window_scores)
                windows.append((i, i+2, window_std))

            most_volatile = max(windows, key=lambda x: x[2])
            most_volatile_window = f"{most_volatile[0]:02d}:00-{most_volatile[1]+1:02d}:00"
        else:
            most_volatile_window = ""

        # Determine dominant emotion
        # Use average dimension scores to determine dominant emotion
        avg_anxiety = np.mean([s.anxiety_score for s in hourly_scores])
        avg_joy = np.mean([s.joy_score for s in hourly_scores])
        avg_frustration = np.mean([s.frustration_score for s in hourly_scores])
        avg_fatigue = np.mean([s.fatigue_score for s in hourly_scores])
        avg_anger = np.mean([s.anger_score for s in hourly_scores])

        emotions = {
            "anxiety": avg_anxiety,
            "joy": avg_joy,
            "frustration": avg_frustration,
            "fatigue": avg_fatigue,
            "anger": avg_anger,
        }

        # Dominant emotion is the one furthest from neutral (50)
        dominant_emotion = max(emotions.items(), key=lambda x: abs(x[1] - 50))[0]

        return DailyMoodSummary(
            date=date,
            daily_mean=float(daily_mean),
            daily_min=float(daily_min),
            daily_max=float(daily_max),
            daily_std=float(daily_std),
            peak_anxiety_hour=peak_anxiety_hour,
            peak_joy_hour=peak_joy_hour,
            peak_frustration_hour=peak_frustration_hour,
            most_volatile_window=most_volatile_window,
            dominant_emotion=dominant_emotion,
            mood_scores=[],  # Can be populated if needed
        )

    def update_historical_baseline(
        self,
        hour_of_week: int,
        mean: float,
        std: float,
    ) -> None:
        """Update historical baseline for a specific hour.

        Args:
            hour_of_week: Hour of week (0-167).
            mean: New mean value.
            std: New standard deviation.
        """
        self._historical_baselines[hour_of_week] = {
            "mean": mean,
            "std": std,
        }

    async def save_mood_score(self, mood_score: MoodScoreData) -> None:
        """Save mood score to database.

        Args:
            mood_score: Mood score to save.
        """
        async with self.db_manager.get_db_session() as session:
            model = mood_score.to_model()
            session.add(model)

        LOGGER.info(
            "mood score saved to database",
            source="mood_scorer",
            hour=mood_score.hour.isoformat(),
            overall_score=mood_score.overall_score,
        )


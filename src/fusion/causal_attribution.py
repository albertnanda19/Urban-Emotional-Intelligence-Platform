"""Causal attribution engine for explaining mood drivers.

This module provides narrative generation, factor extraction, and historical
comparison for understanding what drives Jakarta's city mood.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.database.connection import get_database_manager
from src.fusion.mood_scorer import MoodScoreData
from src.fusion.signal_normalizers import SignalVector
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class Factor:
    """A contributing factor to the city mood.

    Attributes:
        factor_name: Human-readable name of the factor.
        factor_type: Type of factor (traffic/weather/social/news/event).
        direction: Direction of effect (positive/negative).
        magnitude: Contribution strength [0, 1].
        detail: One-sentence explanation.
    """

    factor_name: str
    factor_type: str
    direction: str
    magnitude: float
    detail: str


@dataclass
class MoodAlert:
    """Alert for unusual mood conditions.

    Attributes:
        level: Alert level (critical/high/anomaly).
        message: Alert message.
        reason: Reason for the alert.
        recommended_action: Suggested action.
    """

    level: str
    message: str
    reason: str
    recommended_action: str


@dataclass
class AttributionReport:
    """Full attribution report for a mood score.

    Attributes:
        narrative_id: Unique ID for the narrative.
        hour: Timestamp for the report.
        narrative_text: Human-readable narrative in Indonesian.
        contributing_factors: List of contributing factors.
        alert: Mood alert if applicable.
        signal_vectors: Original signal vectors.
        mood_score: Associated mood score.
    """

    narrative_id: str
    hour: datetime
    narrative_text: str
    contributing_factors: list[Factor] = field(default_factory=list)
    alert: MoodAlert | None = None
    signal_vectors: dict[str, SignalVector] = field(default_factory=dict)
    mood_score: MoodScoreData | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "narrative_id": self.narrative_id,
            "hour": self.hour.isoformat(),
            "narrative_text": self.narrative_text,
            "contributing_factors": [
                {
                    "factor_name": f.factor_name,
                    "factor_type": f.factor_type,
                    "direction": f.direction,
                    "magnitude": f.magnitude,
                    "detail": f.detail,
                }
                for f in self.contributing_factors
            ],
            "alert": {
                "level": self.alert.level,
                "message": self.alert.message,
                "reason": self.alert.reason,
                "recommended_action": self.alert.recommended_action,
            } if self.alert else None,
        }


@dataclass
class HistoricalComparison:
    """Comparison of current mood to historical values.

    Attributes:
        hour: Hour being compared.
        current_mood: Current mood score.
        yesterday_same_hour: Mood score from yesterday.
        last_week_same_hour: Mood score from last week.
        last_month_average: Average mood from last month.
        all_time_high: All-time high for this hour.
        all_time_low: All-time low for this hour.
        percentile_rank: Percentile rank (0-100).
        delta_from_yesterday: Change from yesterday.
        delta_from_last_week: Change from last week.
    """

    hour: datetime
    current_mood: float
    yesterday_same_hour: float | None
    last_week_same_hour: float | None
    last_month_average: float | None
    all_time_high: float | None
    all_time_low: float | None
    percentile_rank: float
    delta_from_yesterday: float | None
    delta_from_last_week: float | None


class CausalAttributionEngine:
    """Generates causal attribution reports for mood scores.

    This engine provides:
    - Factor extraction from all data sources
    - Narrative generation in Indonesian
    - Alert generation for critical conditions
    - Historical comparison
    """

    def __init__(self) -> None:
        """Initialize the attribution engine."""
        self.config = load_config()
        self.db_manager = get_database_manager()

        LOGGER.info(
            "attribution engine initialized",
            source="causal_attribution",
        )

    def generate_attribution_report(
        self,
        mood_score: MoodScoreData,
        signals: dict[str, SignalVector],
        hour: datetime,
        topics: list[dict[str, Any]] | None = None,
        worst_districts: list[dict[str, Any]] | None = None,
        top_news: list[dict[str, Any]] | None = None,
        active_events: list[dict[str, Any]] | None = None,
    ) -> AttributionReport:
        """Generate a full attribution report.

        Args:
            mood_score: The computed mood score.
            signals: Dictionary of signal vectors.
            hour: Target hour.
            topics: Optional list of top topics.
            worst_districts: Optional list of worst congested districts.
            top_news: Optional list of top news articles.
            active_events: Optional list of active events.

        Returns:
            AttributionReport with narrative and factors.
        """
        # Step 1: Extract factors from signals
        factors = self._extract_factors(
            signals,
            topics,
            worst_districts,
            top_news,
            active_events,
        )

        # Step 2: Generate narrative
        narrative = self._generate_narrative(mood_score, factors, hour)

        # Step 3: Generate alert if needed
        alert = self._generate_alert(mood_score, factors)

        # Step 4: Create narrative ID
        narrative_id = f"attr_{hour.strftime('%Y%m%d%H%M%S')}_{int(mood_score.overall_score)}"

        return AttributionReport(
            narrative_id=narrative_id,
            hour=hour,
            narrative_text=narrative,
            contributing_factors=factors,
            alert=alert,
            signal_vectors=signals,
            mood_score=mood_score,
        )

    def _extract_factors(
        self,
        signals: dict[str, SignalVector],
        topics: list[dict[str, Any]] | None,
        worst_districts: list[dict[str, Any]] | None,
        top_news: list[dict[str, Any]] | None,
        active_events: list[dict[str, Any]] | None,
    ) -> list[Factor]:
        """Extract contributing factors from all signals.

        Args:
            signals: Dictionary of signal vectors.
            topics: Optional list of topics.
            worst_districts: Optional list of districts.
            top_news: Optional list of news.
            active_events: Optional list of events.

        Returns:
            List of Factor objects.
        """
        factors = []

        # Traffic factors
        traffic_signal = signals.get("traffic")
        if traffic_signal and worst_districts:
            # Top 3 worst congested districts
            for district in worst_districts[:3]:
                district_name = district.get("district_name", "Unknown")
                congestion = district.get("congestion_index", 0)

                if congestion > 0.7:
                    factors.append(Factor(
                        factor_name=f"Kemacetan Parah {district_name}",
                        factor_type="traffic",
                        direction="negative",
                        magnitude=min(congestion, 1.0),
                        detail=f"Indeks kemacetan di {district_name} mencapai {congestion:.2f}, melebihi ambang kritis",
                    ))

        # Weather factors
        weather_signal = signals.get("weather")
        if weather_signal:
            weather_meta = weather_signal.metadata

            # Temperature
            temp = weather_meta.get("temp_celsius", 28)
            if temp > 35:
                factors.append(Factor(
                    factor_name=f"Suhu Ekstrem {temp:.0f}°C",
                    factor_type="weather",
                    direction="negative",
                    magnitude=min((temp - 35) / 5, 1.0),
                    detail=f"Suhu udara mencapai {temp:.0f}°C, jauh di atas rata-rata nyaman",
                ))

            # AQI
            aqi = weather_meta.get("aqi", 50)
            if aqi > 150:
                factors.append(Factor(
                    factor_name=f"Kualitas Udara Buruk (AQI {aqi})",
                    factor_type="weather",
                    direction="negative",
                    magnitude=min((aqi - 150) / 150, 1.0),
                    detail=f"Indeks kualitas udara {aqi}, berdampak pada kenyamanan pernapasan",
                ))

            # Heavy rain
            precip = weather_meta.get("precipitation_mm", 0)
            if precip > 20:
                factors.append(Factor(
                    factor_name=f"Hujan Deras ({precip:.0f}mm/jam)",
                    factor_type="weather",
                    direction="negative",
                    magnitude=min(precip / 50, 1.0),
                    detail=f"Curah hujan tinggi menimbulkan kekhawatiran banjir",
                ))

        # Social factors
        social_signal = signals.get("social_media")
        if topics:
            for topic in topics[:3]:
                topic_label = topic.get("label", "Unknown")
                topic_keywords = topic.get("keywords", [])

                factors.append(Factor(
                    factor_name=f"Trending: {topic_label}",
                    factor_type="social",
                    direction="negative" if "macet" in topic_label.lower() or "banjir" in topic_label.lower() else "neutral",
                    magnitude=0.6,
                    detail=f"Topik '{topic_label}' banyak dibicarakan warga di media sosial",
                ))

        # News factors
        if top_news:
            for article in top_news[:3]:
                title = article.get("title", "Unknown")
                sentiment = article.get("sentiment", "neutral")

                direction = "negative" if sentiment in ["negative", "anger", "frustration", "fear"] else "positive" if sentiment == "positive" else "neutral"

                factors.append(Factor(
                    factor_name=f"Berita: {title[:50]}...",
                    factor_type="news",
                    direction=direction,
                    magnitude=0.5,
                    detail=f"Berita dengan sentimen {sentiment} mempengaruhi suasana hati",
                ))

        # Event factors
        if active_events:
            for event in active_events:
                event_type = event.get("event_type", "Unknown")
                event_name = event.get("title", "Unknown")

                if event_type == "public_holiday":
                    factors.append(Factor(
                        factor_name=f"Hari Libur: {event_name}",
                        factor_type="event",
                        direction="positive",
                        magnitude=0.7,
                        detail="Hari libur nasional memberikan suasana santai dan gembira",
                    ))
                elif event_type == "transit_disruption":
                    factors.append(Factor(
                        factor_name=f"Gangguan Transportasi: {event_name}",
                        factor_type="event",
                        direction="negative",
                        magnitude=0.8,
                        detail="Gangguan transportasi umum menyebabkan frustrasi perjalanan",
                    ))

        # Sort by magnitude (descending)
        factors.sort(key=lambda f: f.magnitude, reverse=True)

        return factors

    def _generate_narrative(
        self,
        mood_score: MoodScoreData,
        factors: list[Factor],
        hour: datetime,
    ) -> str:
        """Generate human-readable narrative in Indonesian.

        Args:
            mood_score: The mood score.
            factors: List of contributing factors.
            hour: Target hour (will be converted to WIB for display).

        Returns:
            Narrative string in Indonesian.
        """
        # Convert to WIB (UTC+7)
        hour_wib = hour + timedelta(hours=7)
        hour_str = hour_wib.strftime("%H:%M")

        overall_score = mood_score.overall_score

        # Get top factors by magnitude
        negative_factors = [f for f in factors if f.direction == "negative"]
        positive_factors = [f for f in factors if f.direction == "positive"]

        top_negative = negative_factors[:2] if negative_factors else []
        top_positive = positive_factors[:1] if positive_factors else []

        # Generate narrative based on score ranges
        if overall_score < 35:  # High stress
            narrative = self._generate_high_stress_narrative(
                hour_str, overall_score, top_negative, top_positive
            )
        elif overall_score < 50:  # Mild stress
            narrative = self._generate_mild_stress_narrative(
                hour_str, overall_score, top_negative, top_positive
            )
        elif overall_score < 65:  # Neutral to mild positive
            narrative = self._generate_neutral_narrative(
                hour_str, overall_score, top_negative, top_positive
            )
        else:  # Positive mood
            narrative = self._generate_positive_narrative(
                hour_str, overall_score, top_negative, top_positive
            )

        return narrative

    def _generate_high_stress_narrative(
        self,
        hour_str: str,
        score: float,
        negative_factors: list[Factor],
        positive_factors: list[Factor],
    ) -> str:
        """Generate narrative for high stress condition."""
        primary = negative_factors[0].factor_name if negative_factors else "Beberapa faktor"
        primary_pct = int(negative_factors[0].magnitude * 100) if negative_factors else 30

        secondary = negative_factors[1].factor_name if len(negative_factors) > 1 else "faktor lainnya"

        narrative = (
            f"Kota Jakarta sedang mengalami tekanan tinggi pada pukul {hour_str} WIB "
            f"(Skor Suasana Hati: {score:.0f}/100). "
            f"{primary} menjadi pemicu utama dengan kontribusi {primary_pct}%. "
            f"{secondary} juga memperburuk situasi."
        )

        return narrative

    def _generate_mild_stress_narrative(
        self,
        hour_str: str,
        score: float,
        negative_factors: list[Factor],
        positive_factors: list[Factor],
    ) -> str:
        """Generate narrative for mild stress condition."""
        if negative_factors:
            primary = negative_factors[0].factor_name
            narrative = (
                f"Suasana kota Jakarta cenderung kurang kondusif pada pukul {hour_str} WIB "
                f"(Skor Suasana Hati: {score:.0f}/100). "
                f"{primary} menjadi faktor dominan yang mempengaruhi mood warga."
            )
        else:
            narrative = (
                f"Suasana kota Jakarta pada pukul {hour_str} WIB berada di bawah normal "
                f"(Skor Suasana Hati: {score:.0f}/100). "
                f"Beberapa kondisi eksternal sedikit menurunkan semangat warga."
            )

        return narrative

    def _generate_neutral_narrative(
        self,
        hour_str: str,
        score: float,
        negative_factors: list[Factor],
        positive_factors: list[Factor],
    ) -> str:
        """Generate narrative for neutral condition."""
        narrative = (
            f"Jakarta berada dalam kondisi normal pada pukul {hour_str} WIB "
            f"(Skor Suasana Hati: {score:.0f}/100). "
        )

        if positive_factors:
            narrative += f"{positive_factors[0].detail} memberikan kontribusi positif."
        else:
            narrative += "Tidak ada faktor signifikan yang memengaruhi suasana hati kota."

        return narrative

    def _generate_positive_narrative(
        self,
        hour_str: str,
        score: float,
        negative_factors: list[Factor],
        positive_factors: list[Factor],
    ) -> str:
        """Generate narrative for positive mood condition."""
        if positive_factors:
            primary = positive_factors[0].factor_name
            narrative = (
                f"Warga Jakarta tampak dalam suasana cukup baik pada pukul {hour_str} WIB "
                f"(Skor Suasana Hati: {score:.0f}/100). "
                f"{primary} berkontribusi positif terhadap mood kota."
            )
        else:
            narrative = (
                f"Warga Jakarta tampak dalam suasana cukup baik pada pukul {hour_str} WIB "
                f"(Skor Suasana Hati: {score:.0f}/100). "
                f"Kondisi umum yang stabil mendukung suasana hati positif."
            )

        return narrative

    def _generate_alert(
        self,
        mood_score: MoodScoreData,
        factors: list[Factor],
    ) -> MoodAlert | None:
        """Generate mood alert if conditions warrant.

        Args:
            mood_score: The mood score.
            factors: List of factors.

        Returns:
            MoodAlert if applicable, None otherwise.
        """
        score = mood_score.overall_score
        z_score = mood_score.z_score
        is_anomaly = mood_score.is_anomaly

        # Critical alert: score < 25
        if score < 25:
            top_factor = factors[0].factor_name if factors else "beberapa kondisi ekstrem"
            return MoodAlert(
                level="critical",
                message=f"Kondisi kritis: Skor suasana hati Jakarta sangat rendah ({score:.0f}/100)",
                reason=f"{top_factor} dan faktor lainnya menciptakan tekanan berat pada warga",
                recommended_action="Pantau media sosial untuk tanda ketegangan sosial. Pertimbangkan pengumuman resmi dari pemerintah untuk menenangkan warga.",
            )

        # High alert: score < 35
        if score < 35:
            return MoodAlert(
                level="high",
                message=f"Peringatan tinggi: Skor suasana hati Jakarta rendah ({score:.0f}/100)",
                reason="Kombinasi beberapa faktor negatif sedang mempengaruhi warga",
                recommended_action="Pantau situasi dan bersiap untuk respons cepat jika kondisi memburuk.",
            )

        # Anomaly alert
        if is_anomaly and abs(z_score) > 2.5:
            direction = "jauh di atas" if z_score > 0 else "jauh di bawah"
            return MoodAlert(
                level="anomaly",
                message=f"Anomali terdeteksi: Skor suasana hati {direction} normal",
                reason=f"Z-score = {z_score:.2f}, melebihi ambang batas 2.5 standar deviasi",
                recommended_action="Investigasi penyebab anomali. Periksa adanya event tidak terduga.",
            )

        return None

    def compare_to_historical(
        self,
        hour: datetime,
        mood_score: float,
    ) -> HistoricalComparison:
        """Compare current mood to historical values.

        Args:
            hour: Current hour.
            mood_score: Current mood score.

        Returns:
            HistoricalComparison with delta values and percentile.
        """
        # In production, query database for historical values
        # For now, use placeholder logic

        yesterday_hour = hour - timedelta(days=1)
        last_week_hour = hour - timedelta(weeks=1)

        # Query would look like:
        # SELECT overall_score FROM mood_scores WHERE computed_at = yesterday_hour
        # For placeholder, use mock values

        yesterday_score = 52.0  # Would come from DB
        last_week_score = 48.0  # Would come from DB
        last_month_avg = 50.5   # Would come from DB
        all_time_high = 85.0    # Would come from DB
        all_time_low = 15.0     # Would come from DB

        # Calculate percentile (placeholder)
        percentile_rank = ((mood_score - all_time_low) / (all_time_high - all_time_low)) * 100
        percentile_rank = np.clip(percentile_rank, 0, 100)

        # Calculate deltas
        delta_yesterday = mood_score - yesterday_score if yesterday_score else None
        delta_last_week = mood_score - last_week_score if last_week_score else None

        return HistoricalComparison(
            hour=hour,
            current_mood=mood_score,
            yesterday_same_hour=yesterday_score,
            last_week_same_hour=last_week_score,
            last_month_average=last_month_avg,
            all_time_high=all_time_high,
            all_time_low=all_time_low,
            percentile_rank=percentile_rank,
            delta_from_yesterday=delta_yesterday,
            delta_from_last_week=delta_last_week,
        )

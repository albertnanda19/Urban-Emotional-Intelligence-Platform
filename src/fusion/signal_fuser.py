"""Signal fusion engine for combining multiple data sources.

This module provides confidence-weighted fusion, Kalman smoothing,
temporal modulation, and triple pressure detection for mood prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from pykalman import KalmanFilter

from src.fusion.signal_normalizers import SignalVector
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class FusedSignal:
    """Fused signal from multiple sources.

    Attributes:
        hour: Timestamp for the fused signal.
        anxiety: Fused anxiety level [-1, 1].
        joy: Fused joy level [-1, 1].
        frustration: Fused frustration level [-1, 1].
        fatigue: Fused fatigue level [-1, 1].
        anger: Fused anger level [-1, 1].
        signal_contributions: Contribution percentage by source.
        kalman_uncertainty: Kalman filter uncertainty estimate.
        triple_pressure_active: Whether triple pressure condition is active.
        metadata: Additional fusion metadata.
    """

    hour: datetime
    anxiety: float = 0.0
    joy: float = 0.0
    frustration: float = 0.0
    fatigue: float = 0.0
    anger: float = 0.0
    signal_contributions: dict[str, float] = field(default_factory=dict)
    kalman_uncertainty: float = 0.0
    triple_pressure_active: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate all emotion dimensions are in [-1, 1] range."""
        for dim in ["anxiety", "joy", "frustration", "fatigue", "anger"]:
            value = getattr(self, dim)
            if not -1.0 <= value <= 1.0:
                raise ValueError(
                    f"FusedSignal.{dim}={value} is outside [-1, 1] range"
                )

    def to_signal_vector(self) -> SignalVector:
        """Convert FusedSignal to SignalVector format."""
        return SignalVector(
            source="fused",
            hour=self.hour,
            anxiety=self.anxiety,
            joy=self.joy,
            frustration=self.frustration,
            fatigue=self.fatigue,
            anger=self.anger,
            confidence=1.0 - self.kalman_uncertainty,
            metadata={
                "contributions": self.signal_contributions,
                "triple_pressure": self.triple_pressure_active,
            },
        )


class SignalFuser:
    """Fuses multiple signal sources into a unified mood signal.

    This fuser provides:
    - Confidence-weighted fusion across sources
    - Kalman filter smoothing for temporal noise reduction
    - Temporal modulation based on historical baselines
    - Triple pressure detection (weather + traffic + social stress)
    """

    # Default weights for each source
    DEFAULT_WEIGHTS = {
        "social_media": 0.35,
        "weather": 0.15,
        "traffic": 0.25,
        "news": 0.15,
        "events": 0.10,
    }

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        """Initialize the signal fuser.

        Args:
            weights: Optional custom weights for sources.
        """
        self.config = load_config()
        self.weights = weights or self.DEFAULT_WEIGHTS

        # Initialize Kalman filters for each dimension
        # Kalman filter parameters
        self.transition_matrix = np.array([[1]])  # Random walk assumption
        self.observation_covariance = 0.1
        self.transition_covariance = 0.01

        # Store Kalman filter states for smoothing
        self._kalman_states: dict[str, Any] = {}

        # Load temporal baselines (will be populated from historical data)
        self._temporal_baselines: dict[int, dict[str, float]] = {}
        self._load_temporal_baselines()

        LOGGER.info(
            "signal fuser initialized",
            source="signal_fuser",
            weights=self.weights,
        )

    def _load_temporal_baselines(self) -> None:
        """Load temporal baseline statistics from configuration."""
        # Default baselines based on hour of day
        # These would ideally be computed from historical data
        baselines = self.config.get("fusion", {}).get("temporal_baselines", {})

        for hour in range(24):
            hour_str = str(hour)
            if hour_str in baselines:
                self._temporal_baselines[hour] = baselines[hour_str]
            else:
                # Default baselines based on circadian patterns
                if 0 <= hour <= 5:  # Early morning
                    self._temporal_baselines[hour] = {
                        "fatigue": -0.3,  # Naturally higher fatigue
                        "joy": -0.2,  # Lower joy
                    }
                elif hour in [7, 8, 9, 17, 18, 19]:  # Rush hours
                    self._temporal_baselines[hour] = {
                        "frustration": -0.2,  # Higher frustration baseline
                    }
                elif 21 <= hour <= 23:  # Late evening
                    self._temporal_baselines[hour] = {
                        "joy": 0.1,  # Higher joy (leisure time)
                        "fatigue": -0.1,
                    }
                else:
                    self._temporal_baselines[hour] = {}

    def fuse(
        self,
        signals: dict[str, SignalVector],
        hour: datetime,
    ) -> FusedSignal:
        """Fuse multiple signals into a unified signal.

        Args:
            signals: Dictionary mapping source names to SignalVectors.
            hour: Target hour for fusion.

        Returns:
            FusedSignal with combined emotions.
        """
        # Step 1: Handle missing signals - redistribute weights
        available_sources = set(signals.keys())
        expected_sources = set(self.weights.keys())
        missing_sources = expected_sources - available_sources

        adjusted_weights = self.weights.copy()

        if missing_sources:
            # Redistribute missing weights proportionally
            missing_weight = sum(self.weights[s] for s in missing_sources)
            available_weight = sum(self.weights[s] for s in available_sources)

            if available_weight > 0:
                for source in available_sources:
                    adjusted_weights[source] = (
                        self.weights[source]
                        + missing_weight * self.weights[source] / available_weight
                    )

            LOGGER.warning(
                "missing signals, redistributed weights",
                source="signal_fuser",
                missing=list(missing_sources),
                available=list(available_sources),
            )

        # Step 2: Confidence-weighted fusion for each dimension
        dimensions = ["anxiety", "joy", "frustration", "fatigue", "anger"]
        fused_values: dict[str, float] = {}

        for dim in dimensions:
            weighted_sum = 0.0
            total_confidence_weight = 0.0

            for source_name, signal in signals.items():
                if source_name in adjusted_weights:
                    weight = adjusted_weights[source_name]
                    confidence = signal.confidence
                    value = getattr(signal, dim)

                    weighted_sum += value * confidence * weight
                    total_confidence_weight += confidence * weight

            # Normalize by total confidence-weight
            if total_confidence_weight > 0:
                fused_values[dim] = weighted_sum / total_confidence_weight
            else:
                fused_values[dim] = 0.0

        # Step 3: Calculate signal contributions
        contributions = {}
        total_weight = sum(adjusted_weights.values())

        for source_name in signals.keys():
            if source_name in adjusted_weights:
                contributions[source_name] = (
                    adjusted_weights[source_name] / total_weight * 100
                )

        # Step 4: Check for triple pressure condition
        triple_pressure = self._check_triple_pressure(signals)

        if triple_pressure:
            # Apply 1.2x amplification to negative signals
            for dim in ["anxiety", "frustration", "fatigue", "anger"]:
                if fused_values[dim] < 0:
                    fused_values[dim] *= 1.2
                    fused_values[dim] = np.clip(fused_values[dim], -1.0, 0.0)

        # Step 5: Apply temporal modulation
        hour_of_day = hour.hour
        baseline = self._temporal_baselines.get(hour_of_day, {})

        for dim, adjustment in baseline.items():
            if dim in fused_values:
                # Subtract baseline to normalize
                fused_values[dim] -= adjustment
                fused_values[dim] = np.clip(fused_values[dim], -1.0, 1.0)

        # Step 6: Apply Kalman smoothing
        smoothed_values, uncertainty = self._apply_kalman_smoothing(
            fused_values, hour
        )

        return FusedSignal(
            hour=hour,
            anxiety=smoothed_values["anxiety"],
            joy=smoothed_values["joy"],
            frustration=smoothed_values["frustration"],
            fatigue=smoothed_values["fatigue"],
            anger=smoothed_values["anger"],
            signal_contributions=contributions,
            kalman_uncertainty=uncertainty,
            triple_pressure_active=triple_pressure,
            metadata={
                "raw_fused": fused_values,
                "applied_baselines": baseline,
                "missing_sources": list(missing_sources) if missing_sources else [],
            },
        )

    def _check_triple_pressure(self, signals: dict[str, SignalVector]) -> bool:
        """Check for triple pressure condition.

        Triple pressure occurs when weather, traffic, and social signals
        are all strongly negative simultaneously.

        Args:
            signals: Dictionary of signal vectors.

        Returns:
            True if triple pressure condition is met.
        """
        weather = signals.get("weather")
        traffic = signals.get("traffic")
        social = signals.get("social_media")

        if not all([weather, traffic, social]):
            return False

        # Check if all three are strongly negative
        weather_anxiety = weather.anxiety < -0.5 if weather else False
        traffic_frustration = traffic.frustration < -0.5 if traffic else False
        social_anger = social.anger < -0.5 if social else False

        return weather_anxiety and traffic_frustration and social_anger

    def _apply_kalman_smoothing(
        self,
        values: dict[str, float],
        hour: datetime,
    ) -> tuple[dict[str, float], float]:
        """Apply Kalman filter smoothing to reduce temporal noise.

        Args:
            values: Dictionary of raw fused values.
            hour: Current hour.

        Returns:
            Tuple of (smoothed_values, uncertainty).
        """
        smoothed = {}
        uncertainties = []

        for dim in ["anxiety", "joy", "frustration", "fatigue", "anger"]:
            state_key = f"{dim}_state"

            # Get or initialize Kalman filter for this dimension
            if state_key not in self._kalman_states:
                kf = KalmanFilter(
                    transition_matrices=self.transition_matrix,
                    observation_matrices=np.array([[1]]),
                    initial_state_mean=0.0,
                    initial_state_covariance=1.0,
                    observation_covariance=self.observation_covariance,
                    transition_covariance=self.transition_covariance,
                )
                self._kalman_states[state_key] = {
                    "filter": kf,
                    "mean": 0.0,
                    "covariance": 1.0,
                }

            state = self._kalman_states[state_key]
            kf = state["filter"]

            # Update with new observation
            new_mean, new_covariance = kf.filter_update(
                filtered_state_mean=state["mean"],
                filtered_state_covariance=state["covariance"],
                observation=np.array([values[dim]]),
            )

            # Store updated state
            state["mean"] = new_mean[0]
            state["covariance"] = new_covariance[0, 0]

            smoothed[dim] = float(new_mean[0])
            uncertainties.append(float(new_covariance[0, 0]))

        # Overall uncertainty is average of dimension uncertainties
        avg_uncertainty = np.mean(uncertainties)

        return smoothed, avg_uncertainty

    def get_fusion_weights(self) -> dict[str, float]:
        """Get current fusion weights.

        Returns:
            Dictionary of source weights.
        """
        return self.weights.copy()

    def update_weights(self, new_weights: dict[str, float]) -> None:
        """Update fusion weights.

        Args:
            new_weights: New weights dictionary.
        """
        # Normalize to sum to 1
        total = sum(new_weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in new_weights.items()}

        LOGGER.info(
            "fusion weights updated",
            source="signal_fuser",
            weights=self.weights,
        )


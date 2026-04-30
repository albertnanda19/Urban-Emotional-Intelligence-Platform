"""Feature engineering for UEIP mood prediction models.

This module provides temporal features, rolling statistics, lag features,
weather interaction features, and event-based features for the mood prediction pipeline.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import holidays
import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

# Indonesia holidays
ID_HOLIDAYS = holidays.Indonesia()


class FeatureEngineer:
    """Feature engineer for UEIP mood prediction.

    This class provides comprehensive feature engineering including:
    - Temporal features (hour, day, weekend, rush hour)
    - Rolling window statistics
    - Lag features for time series
    - Weather interaction features
    - Event-based features
    """

    def __init__(self) -> None:
        """Initialize the feature engineer."""
        pass

    def add_temporal_features(
        self,
        df: pd.DataFrame,
        timestamp_col: str,
    ) -> pd.DataFrame:
        """Add temporal features to a DataFrame.

        Args:
            df: Input DataFrame.
            timestamp_col: Name of the timestamp column.

        Returns:
            DataFrame with added temporal feature columns.
        """
        result_df = df.copy()

        # Ensure timestamp column is datetime
        if not is_datetime64_any_dtype(result_df[timestamp_col]):
            result_df[timestamp_col] = pd.to_datetime(result_df[timestamp_col], utc=True)

        # Extract basic temporal features
        result_df["hour_of_day"] = result_df[timestamp_col].dt.hour
        result_df["day_of_week"] = result_df[timestamp_col].dt.dayofweek  # 0=Monday
        result_df["is_weekend"] = result_df["day_of_week"].isin([5, 6])

        # Rush hour: 6-9 AM and 4-7 PM on weekdays
        result_df["is_rush_hour"] = (
            (~result_df["is_weekend"]) &
            (result_df["hour_of_day"].isin([6, 7, 8, 9, 16, 17, 18, 19]))
        )

        # Peak commute: 7-8 AM and 5-6 PM on weekdays
        result_df["is_peak_commute"] = (
            (~result_df["is_weekend"]) &
            (result_df["hour_of_day"].isin([7, 8, 17, 18]))
        )

        # Time of day category
        def get_time_category(hour: int) -> str:
            if hour <= 5:
                return "early_morning"
            elif hour <= 9:
                return "morning"
            elif hour <= 14:
                return "midday"
            elif hour <= 18:
                return "afternoon"
            elif hour <= 22:
                return "evening"
            else:
                return "night"

        result_df["time_of_day_category"] = result_df["hour_of_day"].apply(
            get_time_category
        )

        # Week and month features
        result_df["week_of_year"] = result_df[timestamp_col].dt.isocalendar().week
        result_df["month"] = result_df[timestamp_col].dt.month

        # Indonesian "gajian" (salary day) period - first 3 days of month
        result_df["is_month_start"] = result_df[timestamp_col].dt.day <= 3

        # Last 3 days of month
        days_in_month = result_df[timestamp_col].dt.days_in_month
        result_df["is_month_end"] = (days_in_month - result_df[timestamp_col].dt.day) < 3

        return result_df

    def add_rolling_features(
        self,
        df: pd.DataFrame,
        value_col: str,
        windows: list[int] | None = None,
    ) -> pd.DataFrame:
        """Add rolling window statistics.

        Args:
            df: Input DataFrame (must be sorted by time).
            value_col: Column to compute rolling stats on.
            windows: List of window sizes in hours (default: [1, 3, 6, 12, 24]).

        Returns:
            DataFrame with added rolling feature columns.
        """
        if windows is None:
            windows = [1, 3, 6, 12, 24]

        result_df = df.copy()

        for window in windows:
            # Rolling mean
            result_df[f"{value_col}_rolling_mean_{window}h"] = (
                result_df[value_col]
                .rolling(window=window, min_periods=1)
                .mean()
            )

            # Rolling std
            result_df[f"{value_col}_rolling_std_{window}h"] = (
                result_df[value_col]
                .rolling(window=window, min_periods=1)
                .std()
                .fillna(0)
            )

            # Rolling min
            result_df[f"{value_col}_rolling_min_{window}h"] = (
                result_df[value_col]
                .rolling(window=window, min_periods=1)
                .min()
            )

            # Rolling max
            result_df[f"{value_col}_rolling_max_{window}h"] = (
                result_df[value_col]
                .rolling(window=window, min_periods=1)
                .max()
            )

        return result_df

    def add_lag_features(
        self,
        df: pd.DataFrame,
        value_col: str,
        lags: list[int] | None = None,
    ) -> pd.DataFrame:
        """Add lag features for time series.

        Args:
            df: Input DataFrame (must be sorted by time).
            value_col: Column to compute lags on.
            lags: List of lag periods in hours (default: [1, 2, 3, 6, 12, 24, 48, 168]).

        Returns:
            DataFrame with added lag feature columns.
        """
        if lags is None:
            lags = [1, 2, 3, 6, 12, 24, 48, 168]

        result_df = df.copy()

        for lag in lags:
            result_df[f"{value_col}_lag_{lag}h"] = result_df[value_col].shift(lag)

        return result_df

    def add_weather_interaction_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add weather interaction features.

        Args:
            df: Input DataFrame with weather columns.

        Returns:
            DataFrame with added weather interaction features.
        """
        result_df = df.copy()

        # Heat-humidity discomfort index
        if "temp_celsius" in df.columns and "humidity_pct" in df.columns:
            result_df["heat_humidity_index"] = (
                result_df["temp_celsius"] * result_df["humidity_pct"]
            ) / 100

        # Bad weather score (0-1 composite)
        score_components = []

        # High temperature (>35°C is extreme)
        if "temp_celsius" in df.columns:
            temp_score = (result_df["temp_celsius"] - 25).clip(lower=0) / 15
            score_components.append(temp_score)

        # High humidity (>80% is uncomfortable)
        if "humidity_pct" in df.columns:
            humidity_score = (result_df["humidity_pct"] - 60).clip(lower=0) / 40
            score_components.append(humidity_score)

        # Rain (precipitation)
        if "precipitation_mm" in df.columns:
            rain_score = result_df["precipitation_mm"].clip(upper=50) / 50
            score_components.append(rain_score)

        # Low visibility
        if "visibility_m" in df.columns:
            visibility_score = (10000 - result_df["visibility_m"].clip(upper=10000)) / 10000
            score_components.append(visibility_score)

        # High AQI
        if "aqi" in df.columns:
            aqi_score = result_df["aqi"].clip(upper=300) / 300
            score_components.append(aqi_score)

        if score_components:
            result_df["bad_weather_score"] = np.mean(score_components, axis=0).clip(0, 1)
            result_df["weather_stress_flag"] = result_df["bad_weather_score"] > 0.7

        return result_df

    def add_event_features(
        self,
        df: pd.DataFrame,
        events_df: pd.DataFrame,
        timestamp_col: str = "timestamp",
    ) -> pd.DataFrame:
        """Add event-based features.

        Args:
            df: Input DataFrame with timestamps.
            events_df: DataFrame with city events (must have start_time, end_time, severity).
            timestamp_col: Name of timestamp column.

        Returns:
            DataFrame with added event features.
        """
        result_df = df.copy()

        # Ensure datetime columns
        if not is_datetime64_any_dtype(result_df[timestamp_col]):
            result_df[timestamp_col] = pd.to_datetime(result_df[timestamp_col], utc=True)

        # Check for active events at each timestamp
        def get_event_features(timestamp: datetime) -> dict[str, Any]:
            active_events = events_df[
                (events_df["start_time"] <= timestamp) &
                (events_df["end_time"] >= timestamp)
            ]

            has_active = len(active_events) > 0

            # Map severity to numeric
            severity_map = {"low": 1, "medium": 2, "high": 3, "critical": 4}
            max_severity = 0
            if has_active and "severity" in active_events.columns:
                severities = active_events["severity"].map(severity_map).fillna(0)
                max_severity = severities.max()

            return {
                "has_active_event": has_active,
                "active_event_severity": max_severity,
            }

        # Apply to each row
        event_features = result_df[timestamp_col].apply(get_event_features)
        event_df = pd.DataFrame(event_features.tolist())
        result_df = pd.concat([result_df, event_df], axis=1)

        # Hours to next holiday
        def hours_to_next_holiday(timestamp: datetime) -> int:
            # Check next 30 days for holidays
            for i in range(30 * 24):  # 30 days in hours
                check_time = timestamp + timedelta(hours=i)
                if check_time.date() in ID_HOLIDAYS:
                    return i
            return -1  # No holiday found in next 30 days

        result_df["hours_to_next_holiday"] = result_df[timestamp_col].apply(
            hours_to_next_holiday
        )

        # Is day before holiday (cuti bersama effect)
        def is_day_before_holiday(timestamp: datetime) -> bool:
            tomorrow = (timestamp + timedelta(days=1)).date()
            return tomorrow in ID_HOLIDAYS

        result_df["is_day_before_holiday"] = result_df[timestamp_col].apply(
            is_day_before_holiday
        )

        return result_df

    def create_feature_matrix(
        self,
        tweets_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        traffic_df: pd.DataFrame,
        news_df: pd.DataFrame,
        events_df: pd.DataFrame,
        target_col: str = "mood_score",
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Create a unified feature matrix from all data sources.

        Args:
            tweets_df: DataFrame with tweet sentiment data.
            weather_df: DataFrame with weather readings.
            traffic_df: DataFrame with traffic readings.
            news_df: DataFrame with news sentiment data.
            events_df: DataFrame with city events.
            target_col: Name of target column.

        Returns:
            Tuple of (feature_matrix X, target y).
        """
        # Ensure all dataframes have timestamp columns
        for df in [tweets_df, weather_df, traffic_df, news_df]:
            if "timestamp" not in df.columns:
                # Try to find timestamp column
                for col in df.columns:
                    if "time" in col.lower() or "at" in col.lower():
                        df["timestamp"] = pd.to_datetime(df[col], utc=True)
                        break

        # Resample all to hourly and aggregate
        def resample_hourly(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
            if "timestamp" not in df.columns:
                return pd.DataFrame()
            df = df.set_index("timestamp")
            hourly = df[value_cols].resample("H").mean()
            return hourly.reset_index()

        # Aggregate tweets (sentiment scores)
        if "sentiment_score" in tweets_df.columns:
            tweets_hourly = resample_hourly(tweets_df, ["sentiment_score"])
        else:
            tweets_hourly = tweets_df

        # Aggregate weather
        weather_cols = ["temp_celsius", "humidity_pct", "aqi", "precipitation_mm"]
        available_weather = [c for c in weather_cols if c in weather_df.columns]
        weather_hourly = resample_hourly(weather_df, available_weather)

        # Aggregate traffic
        traffic_cols = ["congestion_index", "avg_speed_kmh"]
        available_traffic = [c for c in traffic_cols if c in traffic_df.columns]
        traffic_hourly = resample_hourly(traffic_df, available_traffic)

        # Aggregate news
        if "sentiment_score" in news_df.columns:
            news_hourly = resample_hourly(news_df, ["sentiment_score"])
        else:
            news_hourly = news_df

        # Merge all dataframes on timestamp
        merged = tweets_hourly
        if not weather_hourly.empty:
            merged = merged.merge(weather_hourly, on="timestamp", how="outer")
        if not traffic_hourly.empty:
            merged = merged.merge(traffic_hourly, on="timestamp", how="outer")
        if not news_hourly.empty:
            merged = merged.merge(news_hourly, on="timestamp", how="outer")

        # Apply all feature transformations
        if "timestamp" in merged.columns:
            merged = self.add_temporal_features(merged, "timestamp")

        if "temp_celsius" in merged.columns:
            merged = self.add_weather_interaction_features(merged)

        if not events_df.empty and "timestamp" in merged.columns:
            merged = self.add_event_features(merged, events_df)

        # Fill missing values
        merged = merged.fillna(method="ffill").fillna(method="bfill")

        # Split into X and y
        if target_col in merged.columns:
            y = merged[target_col]
            X = merged.drop(columns=[target_col])
        else:
            y = pd.Series(index=merged.index)
            X = merged

        # Keep only numeric columns for features
        X = X.select_dtypes(include=[np.number])

        return X, y

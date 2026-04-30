"""Feature engineering pipeline for TFT time-series forecasting.

This module provides data loading, feature engineering, and dataset creation
for the Temporal Fusion Transformer model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import holidays
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import GroupNormalizer, TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from torch.utils.data import DataLoader

from src.database.connection import get_database_manager
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Indonesia holidays
ID_HOLIDAYS = holidays.Indonesia()


@dataclass
class DatasetSplit:
    """Container for train/val/test datasets.

    Attributes:
        train: Training TimeSeriesDataSet.
        val: Validation TimeSeriesDataSet.
        test: Test TimeSeriesDataSet.
    """

    train: TimeSeriesDataSet
    val: TimeSeriesDataSet
    test: TimeSeriesDataSet


class TFTFeaturePipeline:
    """Feature pipeline for TFT model.

    This pipeline:
    - Queries and merges all data sources
    - Creates time-varying known and unknown features
    - Handles categorical encoding
    - Creates TimeSeriesDataSet with proper configuration
    """

    def __init__(self) -> None:
        """Initialize the feature pipeline."""
        self.config = load_config()
        self.db_manager = get_database_manager()
        self._dataset_cache: dict[str, TimeSeriesDataSet] = {}

    def build_feature_set(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Build complete feature set from all data sources.

        Args:
            start_date: Start of time range.
            end_date: End of time range.

        Returns:
            DataFrame with all features at hourly frequency.
        """
        LOGGER.info(
            "building feature set",
            source="feature_pipeline",
            start=start_date.isoformat(),
            end=end_date.isoformat(),
        )

        # Generate hourly time index
        hours = pd.date_range(
            start=start_date,
            end=end_date,
            freq="H",
            tz=timezone.utc,
        )

        df = pd.DataFrame({"hour": hours})
        df["time_idx"] = np.arange(len(df))
        df["city_id"] = "jakarta"  # Static categorical

        # Time-varying known features (always knowable)
        df["hour_of_day"] = df["hour"].dt.hour.astype(str)
        df["day_of_week"] = df["hour"].dt.dayofweek.astype(str)
        df["month"] = df["hour"].dt.month.astype(str)
        df["is_weekend"] = (df["hour"].dt.dayofweek >= 5).astype(int)
        df["is_rush_hour"] = (
            (df["hour"].dt.hour.isin([7, 8, 9, 17, 18, 19])) &
            (~df["is_weekend"].astype(bool))
        ).astype(int)

        # Holiday features
        df["is_public_holiday"] = df["hour"].apply(
            lambda x: 1 if x.date() in ID_HOLIDAYS else 0
        )
        df["is_day_before_holiday"] = df["hour"].apply(
            lambda x: 1 if (x + timedelta(days=1)).date() in ID_HOLIDAYS else 0
        )

        # Static categorical
        df["day_type"] = df["is_weekend"].apply(lambda x: "weekend" if x else "weekday")

        # Load mood scores (target variable + unknown features)
        mood_df = self._load_mood_scores(start_date, end_date)
        if not mood_df.empty:
            df = df.merge(mood_df, on="hour", how="left")
        else:
            # Create empty columns if no mood data
            for col in ["overall_score", "anxiety_score", "joy_score",
                       "frustration_score", "fatigue_score", "anger_score"]:
                df[col] = np.nan

        # Load tweet volume
        tweet_df = self._load_tweet_volume(start_date, end_date)
        if not tweet_df.empty:
            df = df.merge(tweet_df, on="hour", how="left")
        else:
            df["tweet_volume"] = 0
        df["tweet_volume_log"] = np.log1p(df["tweet_volume"].fillna(0))

        # Load news sentiment
        news_df = self._load_news_sentiment(start_date, end_date)
        if not news_df.empty:
            df = df.merge(news_df, on="hour", how="left")
        else:
            df["news_sentiment_score"] = 0.0

        # Load traffic congestion
        traffic_df = self._load_traffic_congestion(start_date, end_date)
        if not traffic_df.empty:
            df = df.merge(traffic_df, on="hour", how="left")
        else:
            df["city_congestion_index"] = 0.0

        # Load weather (actual + forecast)
        weather_df = self._load_weather(start_date, end_date)
        if not weather_df.empty:
            df = df.merge(weather_df, on="hour", how="left")
        else:
            df["weather_temp_actual"] = 28.0
            df["weather_humidity"] = 70.0
            df["weather_aqi_actual"] = 50
            df["weather_forecast_temp"] = 28.0
            df["weather_forecast_rain_mm"] = 0.0
            df["weather_forecast_aqi"] = 50

        # Load scheduled events (known features)
        events_df = self._load_scheduled_events(start_date, end_date)
        if not events_df.empty:
            df = df.merge(events_df, on="hour", how="left")
        else:
            df["scheduled_events_count"] = 0
            df["max_event_severity"] = 0

        # Load dominant topic
        topic_df = self._load_dominant_topic(start_date, end_date)
        if not topic_df.empty:
            df = df.merge(topic_df, on="hour", how="left")
        else:
            df["dominant_topic_id"] = "0"

        # Handle missing values with forward fill then backward fill
        df = df.sort_values("time_idx").reset_index(drop=True)

        # Forward fill for time series continuity
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != "time_idx":
                df[col] = df[col].ffill().bfill()

        # Fill remaining with defaults
        defaults = {
            "overall_score": 50.0,
            "anxiety_score": 50.0,
            "joy_score": 50.0,
            "frustration_score": 50.0,
            "fatigue_score": 50.0,
            "anger_score": 50.0,
            "tweet_volume": 0,
            "tweet_volume_log": 0.0,
            "news_sentiment_score": 0.0,
            "city_congestion_index": 0.0,
            "weather_temp_actual": 28.0,
            "weather_humidity": 70.0,
            "weather_aqi_actual": 50,
            "weather_forecast_temp": 28.0,
            "weather_forecast_rain_mm": 0.0,
            "weather_forecast_aqi": 50,
            "scheduled_events_count": 0,
            "max_event_severity": 0,
            "dominant_topic_id": "0",
        }

        for col, default in defaults.items():
            if col in df.columns:
                df[col] = df[col].fillna(default)

        LOGGER.info(
            "feature set built",
            source="feature_pipeline",
            rows=len(df),
            columns=len(df.columns),
        )

        return df

    def _load_mood_scores(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load mood scores from database."""
        # In production, query database
        # For now, return empty - will be filled from parquet if available
        try:
            parquet_path = "data/features/fusion_features_30d.parquet"
            if pd.io.common.file_exists(parquet_path):
                df = pd.read_parquet(parquet_path)
                df["hour"] = pd.to_datetime(df["hour"], utc=True)
                mask = (df["hour"] >= start_date) & (df["hour"] <= end_date)
                df = df[mask].copy()
                return df[["hour", "overall_score", "anxiety_score", "joy_score",
                          "frustration_score", "fatigue_score", "anger_score"]]
        except Exception as e:
            LOGGER.warning(
                "failed to load mood scores from parquet",
                source="feature_pipeline",
                error=str(e),
            )

        return pd.DataFrame()

    def _load_tweet_volume(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load tweet volume from database."""
        # Placeholder - would query raw_tweets table
        return pd.DataFrame()

    def _load_news_sentiment(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load news sentiment from database."""
        # Placeholder - would query news_articles table
        return pd.DataFrame()

    def _load_traffic_congestion(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load traffic congestion from database."""
        # Placeholder - would query traffic_readings table
        return pd.DataFrame()

    def _load_weather(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load weather data from database."""
        # Placeholder - would query weather_readings table
        return pd.DataFrame()

    def _load_scheduled_events(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load scheduled events from database."""
        # Placeholder - would query city_events table
        return pd.DataFrame()

    def _load_dominant_topic(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load dominant topic from database."""
        # Placeholder - would query topic_assignments table
        return pd.DataFrame()

    def create_pytorch_forecasting_dataset(
        self,
        df: pd.DataFrame,
        prediction_length: int = 72,
    ) -> TimeSeriesDataSet:
        """Create PyTorch Forecasting TimeSeriesDataSet.

        Args:
            df: Feature DataFrame.
            prediction_length: Hours to predict (default 72 = 3 days).

        Returns:
            Configured TimeSeriesDataSet.
        """
        # Define known categorical features
        time_varying_known_categoricals = [
            "hour_of_day",
            "day_of_week",
            "month",
        ]

        # Define known real features (knowable in future)
        time_varying_known_reals = [
            "is_weekend",
            "is_rush_hour",
            "is_public_holiday",
            "is_day_before_holiday",
            "weather_forecast_temp",
            "weather_forecast_rain_mm",
            "weather_forecast_aqi",
            "scheduled_events_count",
            "max_event_severity",
        ]

        # Define unknown real features (only known at present time)
        time_varying_unknown_reals = [
            "overall_score",
            "anxiety_score",
            "joy_score",
            "frustration_score",
            "fatigue_score",
            "anger_score",
            "tweet_volume_log",
            "news_sentiment_score",
            "city_congestion_index",
            "weather_temp_actual",
            "weather_humidity",
            "weather_aqi_actual",
        ]

        # Define static categoricals
        static_categoricals = ["city_id", "day_type"]

        # Ensure all categorical columns are properly typed as strings
        for col in time_varying_known_categoricals + static_categoricals:
            if col in df.columns:
                df[col] = df[col].astype(str)

        # Create dataset
        dataset = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target="overall_score",
            group_ids=["city_id"],
            max_encoder_length=168,  # 7 days lookback
            max_prediction_length=prediction_length,
            static_categoricals=static_categoricals,
            time_varying_known_categoricals=time_varying_known_categoricals,
            time_varying_known_reals=time_varying_known_reals,
            time_varying_unknown_categoricals=["dominant_topic_id"],
            time_varying_unknown_reals=time_varying_unknown_reals,
            target_normalizer=GroupNormalizer(
                groups=["city_id"],
                transformation="softplus",
            ),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
            categorical_encoders={col: NaNLabelEncoder().fit(df[col]) for col in
                                time_varying_known_categoricals + static_categoricals + ["dominant_topic_id"]},
        )

        LOGGER.info(
            "TimeSeriesDataSet created",
            source="feature_pipeline",
            encoder_length=168,
            prediction_length=prediction_length,
            num_features=len(time_varying_known_reals) + len(time_varying_unknown_reals),
        )

        return dataset

    def split_dataset(
        self,
        df: pd.DataFrame,
        val_start: datetime,
        test_start: datetime,
    ) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet]:
        """Split dataset temporally into train/val/test.

        Args:
            df: Complete feature DataFrame.
            val_start: Start of validation period.
            test_start: Start of test period.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        # Temporal split
        train_df = df[df["hour"] < val_start].copy()
        val_df = df[(df["hour"] >= val_start) & (df["hour"] < test_start)].copy()
        test_df = df[df["hour"] >= test_start].copy()

        LOGGER.info(
            "temporal split",
            source="feature_pipeline",
            train_hours=len(train_df),
            val_hours=len(val_df),
            test_hours=len(test_df),
        )

        # Create prediction dataset for training
        prediction_length = 72
        training_dataset = self.create_pytorch_forecasting_dataset(
            train_df,
            prediction_length=prediction_length,
        )

        # Create validation and test datasets from the same structure
        val_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset,
            val_df,
            predict=True,
            stop_randomization=True,
        )

        test_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset,
            test_df,
            predict=True,
            stop_randomization=True,
        )

        return training_dataset, val_dataset, test_dataset

    def create_dataloaders(
        self,
        train_dataset: TimeSeriesDataSet,
        val_dataset: TimeSeriesDataSet,
        test_dataset: TimeSeriesDataSet,
        batch_size: int = 64,
    ) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Create PyTorch DataLoaders.

        Args:
            train_dataset: Training dataset.
            val_dataset: Validation dataset.
            test_dataset: Test dataset.
            batch_size: Batch size.

        Returns:
            Tuple of (train_loader, val_loader, test_loader).
        """
        # Check for GPU
        pin_memory = torch.cuda.is_available()

        train_loader = train_dataset.to_dataloader(
            train=True,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=pin_memory,
        )

        val_loader = val_dataset.to_dataloader(
            train=False,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=pin_memory,
        )

        test_loader = test_dataset.to_dataloader(
            train=False,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=pin_memory,
        )

        LOGGER.info(
            "dataloaders created",
            source="feature_pipeline",
            batch_size=batch_size,
            pin_memory=pin_memory,
        )

        return train_loader, val_loader, test_loader

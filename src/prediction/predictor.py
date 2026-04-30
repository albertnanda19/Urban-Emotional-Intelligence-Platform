"""City Mood Predictor for 72-hour ahead forecasting.

This module provides prediction capabilities with SHAP explanations,
model monitoring, and automatic retraining triggers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import shap
import torch
from mlflow.tracking import MlflowClient

from src.database.connection import get_database_manager
from src.database.models import MoodPrediction
from src.prediction.feature_pipeline import TFTFeaturePipeline
from src.prediction.tft_model import UEIPTemporalFusionTransformer
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class HourlyPrediction:
    """Single hourly prediction result.

    Attributes:
        target_hour: Target hour (in WIB).
        point_estimate: Median prediction (0-100).
        confidence_lower: q10 prediction.
        confidence_upper: q90 prediction.
        stress_level: Categorized stress level.
        horizon_hours: Forecast horizon.
    """

    target_hour: datetime
    point_estimate: float
    confidence_lower: float
    confidence_upper: float
    stress_level: str
    horizon_hours: int


@dataclass
class PredictionResult:
    """Complete 72-hour prediction result.

    Attributes:
        generated_at: When prediction was generated.
        as_of: Data timestamp used for prediction.
        predictions: List of 72 hourly predictions.
        feature_importance: Top features with SHAP values.
        model_version: Model version identifier.
        confidence_score: Overall confidence metric.
    """

    generated_at: datetime
    as_of: datetime
    predictions: list[HourlyPrediction]
    feature_importance: dict[str, float]
    model_version: str
    confidence_score: float


class CityMoodPredictor:
    """Predictor for city mood 72 hours into the future.

    This predictor:
    - Loads TFT model from MLflow Registry
    - Caches last 7 days of features
    - Generates quantile predictions with SHAP explanations
    - Saves to database and Redis
    - Monitors performance and triggers retraining
    """

    def __init__(self) -> None:
        """Initialize the predictor."""
        self.config = load_config()
        self.settings = get_settings()
        self.db_manager = get_database_manager()

        # Initialize components
        self._feature_pipeline = TFTFeaturePipeline()
        self._model: UEIPTemporalFusionTransformer | None = None
        self._model_version: str = "unknown"
        self._dataset: Any = None

        # Feature cache (last 7 days)
        self._feature_cache: pd.DataFrame | None = None
        self._cache_timestamp: datetime | None = None

        # Load model
        self._load_model()

        LOGGER.info(
            "city mood predictor initialized",
            source="predictor",
            model_version=self._model_version,
        )

    def _load_model(self) -> None:
        """Load TFT model from MLflow Registry."""
        try:
            client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)

            # Search for Production stage model
            model_name = "ueip-tft-forecaster"
            versions = client.search_model_versions(f"name='{model_name}'")

            prod_versions = [v for v in versions if v.current_stage == "Production"]

            if prod_versions:
                # Use latest Production version
                latest = max(prod_versions, key=lambda v: int(v.version))
                model_uri = f"models:/{model_name}/{latest.version}"
                self._model_version = latest.version

                LOGGER.info(
                    "loading model from MLflow",
                    source="predictor",
                    version=latest.version,
                )

                # Load the model
                model = mlflow.pytorch.load_model(model_uri)
                self._model = UEIPTemporalFusionTransformer.__new__(UEIPTemporalFusionTransformer)
                self._model.model = model
                self._model.model.eval()

            else:
                LOGGER.warning(
                    "no Production model found in MLflow",
                    source="predictor",
                )
                # Will use lazy loading during first prediction

        except Exception as e:
            LOGGER.exception(
                "failed to load model from MLflow",
                source="predictor",
                error=str(e),
            )
            # Will use lazy loading during first prediction

    def predict_next_72h(
        self,
        as_of: datetime | None = None,
    ) -> PredictionResult | None:
        """Generate 72-hour ahead predictions.

        Args:
            as_of: Base time for prediction. If None, uses latest available data.

        Returns:
            PredictionResult or None if failed.
        """
        generated_at = datetime.now(timezone.utc)

        # Determine as_of time
        if as_of is None:
            # Use latest hour in feature cache or current time
            if self._feature_cache is not None and not self._feature_cache.empty:
                as_of = self._feature_cache["hour"].max()
            else:
                as_of = generated_at.replace(minute=0, second=0, microsecond=0)

        LOGGER.info(
            "generating predictions",
            source="predictor",
            as_of=as_of.isoformat(),
        )

        try:
            # Build feature window (last 168 hours = 7 days)
            lookback_start = as_of - timedelta(hours=168)
            df = self._feature_pipeline.build_feature_set(lookback_start, as_of + timedelta(hours=72))

            # Ensure model is loaded
            if self._model is None:
                LOGGER.error(
                    "model not available",
                    source="predictor",
                )
                return None

            # Create prediction dataset
            prediction_dataset = self._feature_pipeline.create_pytorch_forecasting_dataset(
                df,
                prediction_length=72,
            )

            # Get last sample for prediction
            prediction_loader = prediction_dataset.to_dataloader(
                train=False,
                batch_size=1,
                shuffle=False,
            )

            # Generate predictions with quantiles
            with torch.no_grad():
                predictions = self._model.model.predict(
                    prediction_loader,
                    mode="quantiles",
                )

            # Extract quantile predictions
            quantiles = self._model.QUANTILES
            q02_idx = quantiles.index(0.02)
            q10_idx = quantiles.index(0.1)
            q50_idx = quantiles.index(0.5)
            q90_idx = quantiles.index(0.9)
            q98_idx = quantiles.index(0.98)

            # Process predictions
            hourly_predictions = []
            confidence_score = 0.0

            for h in range(72):
                if h < predictions.shape[1]:
                    point_estimate = float(predictions[0, h, q50_idx])
                    q10 = float(predictions[0, h, q10_idx])
                    q90 = float(predictions[0, h, q90_idx])

                    # Ensure monotonicity
                    q10 = min(q10, point_estimate)
                    q90 = max(q90, point_estimate)

                    # Denormalize to [0, 100] scale if needed
                    point_estimate = np.clip(point_estimate, 0, 100)
                    q10 = np.clip(q10, 0, 100)
                    q90 = np.clip(q90, 0, 100)

                    # Calculate stress level
                    if point_estimate < 35:
                        stress_level = "critical"
                    elif point_estimate < 45:
                        stress_level = "high_stress"
                    elif point_estimate < 55:
                        stress_level = "neutral"
                    elif point_estimate < 65:
                        stress_level = "positive"
                    else:
                        stress_level = "very_positive"

                    # Target hour in WIB
                    target_hour_wib = as_of + timedelta(hours=h + 1, minutes=0)

                    hourly_predictions.append(HourlyPrediction(
                        target_hour=target_hour_wib,
                        point_estimate=point_estimate,
                        confidence_lower=q10,
                        confidence_upper=q90,
                        stress_level=stress_level,
                        horizon_hours=h + 1,
                    ))

                    # Accumulate confidence
                    confidence_score += 1.0 - (q90 - q10) / 100.0

            # Average confidence across all horizons
            confidence_score = confidence_score / 72 if hourly_predictions else 0.0

            # Compute SHAP feature importance (sample-based)
            feature_importance = self._compute_shap_importance(prediction_loader)

            result = PredictionResult(
                generated_at=generated_at,
                as_of=as_of,
                predictions=hourly_predictions,
                feature_importance=feature_importance,
                model_version=self._model_version,
                confidence_score=confidence_score,
            )

            # Save to database
            self._save_predictions(result)

            # Update cache
            self._update_cache(result)

            LOGGER.info(
                "predictions generated",
                source="predictor",
                count=len(hourly_predictions),
                confidence=confidence_score,
            )

            return result

        except Exception as e:
            LOGGER.exception(
                "prediction failed",
                source="predictor",
                error=str(e),
            )
            return None

    def _compute_shap_importance(
        self,
        prediction_loader: Any,
        max_samples: int = 100,
    ) -> dict[str, float]:
        """Compute SHAP feature importance.

        Args:
            prediction_loader: DataLoader for prediction.
            max_samples: Maximum background samples for SHAP.

        Returns:
            Dictionary of feature → importance.
        """
        try:
            if self._model is None:
                return {}

            # Sample background data (max 100 samples)
            background_samples = []
            for i, batch in enumerate(prediction_loader):
                if i >= max_samples:
                    break
                background_samples.append(batch)

            if not background_samples:
                return {}

            # Use DeepExplainer for neural network
            explainer = shap.DeepExplainer(
                self._model.model,
                torch.cat([b[0] for b in background_samples[:10]] if background_samples else []),
            )

            # Compute SHAP values for last sample
            last_batch = background_samples[-1]
            shap_values = explainer.shap_values(last_batch[0])

            # Map to feature names
            feature_names = [
                "overall_score", "anxiety_score", "joy_score",
                "frustration_score", "fatigue_score", "anger_score",
                "tweet_volume_log", "news_sentiment_score",
                "city_congestion_index", "weather_temp_actual",
            ]

            # Calculate mean absolute SHAP value per feature
            importance = {}
            if isinstance(shap_values, list):
                # For multi-output (quantiles), use median (q50)
                shap_values = shap_values[len(shap_values) // 2]

            for i, name in enumerate(feature_names[:shap_values.shape[1] if len(shap_values.shape) > 1 else len(feature_names)]):
                if i < shap_values.shape[1] if len(shap_values.shape) > 1 else i < len(shap_values):
                    importance[name] = float(np.abs(shap_values[:, i]).mean())

            # Sort and take top 10
            importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10])

            return importance

        except Exception as e:
            LOGGER.warning(
                "SHAP computation failed",
                source="predictor",
                error=str(e),
            )
            return {}

    async def _save_predictions(self, result: PredictionResult) -> None:
        """Save predictions to database.

        Args:
            result: Prediction result to save.
        """
        async with self.db_manager.get_db_session() as session:
            for pred in result.predictions:
                prediction = MoodPrediction(
                    prediction_id=f"pred_{result.as_of.strftime('%Y%m%d%H')}_{pred.horizon_hours}",
                    computed_at=result.as_of,
                    target_hour=pred.target_hour,
                    predicted_score=pred.point_estimate,
                    confidence_lower=pred.confidence_lower,
                    confidence_upper=pred.confidence_upper,
                    model_version=result.model_version,
                    horizon_hours=pred.horizon_hours,
                    feature_importance=result.feature_importance,
                    actual_score=None,  # Will be updated later
                    mae=None,
                )
                session.add(prediction)

        LOGGER.info(
            "predictions saved to database",
            source="predictor",
            count=len(result.predictions),
        )

    async def _update_cache(self, result: PredictionResult) -> None:
        """Update Redis cache with predictions.

        Args:
            result: Prediction result to cache.
        """
        cache_data = {
            "generated_at": result.generated_at.isoformat(),
            "as_of": result.as_of.isoformat(),
            "model_version": result.model_version,
            "confidence_score": result.confidence_score,
            "predictions": [
                {
                    "target_hour": p.target_hour.isoformat(),
                    "point_estimate": p.point_estimate,
                    "confidence_lower": p.confidence_lower,
                    "confidence_upper": p.confidence_upper,
                    "stress_level": p.stress_level,
                    "horizon_hours": p.horizon_hours,
                }
                for p in result.predictions
            ],
            "feature_importance": result.feature_importance,
        }

        await self.db_manager.redis.setex(
            "ueip:predictions_72h",
            3600,  # TTL 1 hour
            json.dumps(cache_data),
        )

    async def update_actuals_and_score(self) -> None:
        """Update predictions with actual scores and compute MAE."""
        async with self.db_manager.get_db_session() as session:
            from sqlalchemy import select
            from datetime import datetime

            now = datetime.now(timezone.utc)

            # Find predictions where target hour has passed but no actual
            stmt = select(MoodPrediction).where(
                MoodPrediction.target_hour < now,
                MoodPrediction.actual_score.is_(None),
            )
            result = await session.execute(stmt)
            predictions = result.scalars().all()

            updated_count = 0

            for pred in predictions:
                # Look up actual mood score
                # This would query mood_scores table
                # For now, placeholder
                actual_score = None  # Would be: await self._get_actual_score(pred.target_hour)

                if actual_score is not None:
                    pred.actual_score = actual_score
                    pred.mae = abs(pred.predicted_score - actual_score)
                    updated_count += 1

            LOGGER.info(
                "updated predictions with actuals",
                source="predictor",
                updated=updated_count,
            )

    def should_retrain(self) -> bool:
        """Check if model should be retrained.

        Returns:
            True if retraining is recommended.
        """
        try:
            # Check rolling MAE over last 7 days
            # This would query mood_predictions table
            # For now, placeholder logic

            # Get threshold from config
            threshold = self.config.get("monitoring", {}).get("performance", {}).get(
                "retrain_trigger_mae", 15.0
            )

            # Check last 7-day MAE
            # Placeholder: would compute from database
            last_7d_mae = 12.0  # Placeholder

            if last_7d_mae > threshold:
                LOGGER.warning(
                    "model performance degraded, retraining recommended",
                    source="predictor",
                    mae=last_7d_mae,
                    threshold=threshold,
                )
                return True

            # Check model age
            # Placeholder: would check from MLflow
            model_age_days = 25  # Placeholder

            if model_age_days > 30:
                LOGGER.warning(
                    "model is old, retraining recommended",
                    source="predictor",
                    age_days=model_age_days,
                )
                return True

            return False

        except Exception as e:
            LOGGER.error(
                "failed to check retrain condition",
                source="predictor",
                error=str(e),
            )
            return False

    def get_latest_predictions(self) -> PredictionResult | None:
        """Get latest predictions from cache or database.

        Returns:
            Latest PredictionResult or None.
        """
        # Try cache first
        try:
            cache_raw = self.db_manager.redis.get("ueip:predictions_72h")
            if cache_raw:
                cache_data = json.loads(cache_raw)

                predictions = [
                    HourlyPrediction(
                        target_hour=datetime.fromisoformat(p["target_hour"]),
                        point_estimate=p["point_estimate"],
                        confidence_lower=p["confidence_lower"],
                        confidence_upper=p["confidence_upper"],
                        stress_level=p["stress_level"],
                        horizon_hours=p["horizon_hours"],
                    )
                    for p in cache_data["predictions"]
                ]

                return PredictionResult(
                    generated_at=datetime.fromisoformat(cache_data["generated_at"]),
                    as_of=datetime.fromisoformat(cache_data["as_of"]),
                    predictions=predictions,
                    feature_importance=cache_data["feature_importance"],
                    model_version=cache_data["model_version"],
                    confidence_score=cache_data["confidence_score"],
                )
        except Exception as e:
            LOGGER.warning(
                "cache read failed",
                source="predictor",
                error=str(e),
            )

        return None


# Backward compatibility
StressPredictor = CityMoodPredictor

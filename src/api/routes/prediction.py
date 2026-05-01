"""Prediction endpoint definitions for the UEIP API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_db
from src.api.schemas.models import (
    HourlyPredictionResponse, PredictionRequest, PredictionResponse,
)
from src.database.connection import get_database_manager
from src.database.models import MoodPrediction
from src.prediction.predictor import CityMoodPredictor
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)
router = APIRouter(prefix="/prediction", tags=["Prediction"])


def _get_stress_level(score: float) -> str:
    if score < 35:
        return "critical"
    elif score < 45:
        return "high_stress"
    elif score < 55:
        return "neutral"
    elif score < 65:
        return "positive"
    else:
        return "very_positive"


@router.post("/generate", response_model=PredictionResponse)
async def generate_prediction(
    request: PredictionRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PredictionResponse:
    """Generate 72-hour mood forecast."""
    try:
        db_manager = get_database_manager()

        # Check cache first
        cache_raw = await db_manager.redis.get("ueip:predictions_72h")

        if cache_raw:
            try:
                cache_data = json.loads(cache_raw)
                generated_at = datetime.fromisoformat(cache_data["generated_at"])
                now = datetime.now(timezone.utc)
                cache_age_minutes = (now - generated_at).total_seconds() / 60

                # If cache < 1 hour old, return cached
                if cache_age_minutes < 60:
                    predictions = [
                        HourlyPredictionResponse(
                            target_hour=datetime.fromisoformat(p["target_hour"]),
                            point_estimate=p["point_estimate"],
                            confidence_lower_80=p["confidence_lower"],
                            confidence_upper_80=p["confidence_upper"],
                            confidence_lower_95=p["confidence_lower"] * 0.9,
                            confidence_upper_95=p["confidence_upper"] * 1.1,
                            stress_level=p["stress_level"],
                            horizon_hours=p["horizon_hours"],
                        )
                        for p in cache_data["predictions"][:request.horizon_hours]
                    ]

                    # Check if model performance degraded
                    warning = None
                    if cache_data.get("confidence_score", 1.0) < 0.5:
                        warning = "Model performance may be degraded"

                    return PredictionResponse(
                        generated_at=generated_at,
                        as_of=datetime.fromisoformat(cache_data["as_of"]),
                        predictions=predictions,
                        feature_importance=cache_data.get("feature_importance", {}),
                        model_version=cache_data["model_version"],
                        confidence_score=cache_data["confidence_score"],
                        warning=warning,
                    )
            except (json.JSONDecodeError, KeyError):
                pass

        # Generate new prediction
        predictor = CityMoodPredictor()
        result = predictor.predict_next_72h()

        if not result:
            raise HTTPException(status_code=500, detail="Prediction generation failed")

        # Slice to requested horizon
        sliced_predictions = result.predictions[:request.horizon_hours]

        predictions = [
            HourlyPredictionResponse(
                target_hour=p.target_hour,
                point_estimate=p.point_estimate,
                confidence_lower_80=p.confidence_lower,
                confidence_upper_80=p.confidence_upper,
                confidence_lower_95=p.confidence_lower * 0.9,
                confidence_upper_95=p.confidence_upper * 1.1,
                stress_level=p.stress_level,
                horizon_hours=p.horizon_hours,
            )
            for p in sliced_predictions
        ]

        # Filter feature importance if not requested
        feature_importance = result.feature_importance if request.include_feature_importance else {}

        return PredictionResponse(
            generated_at=result.generated_at,
            as_of=result.as_of,
            predictions=predictions,
            feature_importance=feature_importance,
            model_version=result.model_version,
            confidence_score=result.confidence_score,
            warning=None,
        )

    except HTTPException:
        raise
    except Exception as e:
        LOGGER.exception("Failed to generate prediction")
        raise HTTPException(status_code=500, detail="Prediction generation failed")


@router.get("/latest", response_model=PredictionResponse)
async def get_latest_prediction(db: Annotated[AsyncSession, Depends(get_db)]) -> PredictionResponse:
    """Get most recent prediction from cache or database."""
    db_manager = get_database_manager()
    cache_raw = await db_manager.redis.get("ueip:predictions_72h")

    if cache_raw:
        try:
            cache_data = json.loads(cache_raw)
            predictions = [
                HourlyPredictionResponse(
                    target_hour=datetime.fromisoformat(p["target_hour"]),
                    point_estimate=p["point_estimate"],
                    confidence_lower_80=p["confidence_lower"],
                    confidence_upper_80=p["confidence_upper"],
                    confidence_lower_95=p["confidence_lower"] * 0.9,
                    confidence_upper_95=p["confidence_upper"] * 1.1,
                    stress_level=p["stress_level"],
                    horizon_hours=p["horizon_hours"],
                )
                for p in cache_data["predictions"]
            ]
            return PredictionResponse(
                generated_at=datetime.fromisoformat(cache_data["generated_at"]),
                as_of=datetime.fromisoformat(cache_data["as_of"]),
                predictions=predictions,
                feature_importance=cache_data.get("feature_importance", {}),
                model_version=cache_data["model_version"],
                confidence_score=cache_data["confidence_score"],
                warning=None,
            )
        except (json.JSONDecodeError, KeyError) as e:
            LOGGER.error("Failed to parse cached prediction", error=str(e))
            # Fall through to database query

    # Query from database when cache is empty or invalid
    # Get latest prediction batch
    stmt = select(MoodPrediction.prediction_made_at).distinct().order_by(desc(MoodPrediction.prediction_made_at)).limit(1)
    result = await db.execute(stmt)
    latest_batch = result.scalar_one_or_none()

    if not latest_batch:
        raise HTTPException(status_code=404, detail="No predictions available")

    # Get all predictions from that batch
    stmt = select(MoodPrediction).where(MoodPrediction.prediction_made_at == latest_batch).order_by(MoodPrediction.target_hour)
    result = await db.execute(stmt)
    predictions_db = result.scalars().all()

    if not predictions_db:
        raise HTTPException(status_code=404, detail="No predictions available")

    predictions = [
        HourlyPredictionResponse(
            target_hour=p.target_hour,
            point_estimate=float(p.predicted_overall_score) if p.predicted_overall_score else 50.0,
            confidence_lower_80=float(p.confidence_lower) if p.confidence_lower else 40.0,
            confidence_upper_80=float(p.confidence_upper) if p.confidence_upper else 60.0,
            confidence_lower_95=float(p.confidence_q10) if p.confidence_q10 else 35.0,
            confidence_upper_95=float(p.confidence_q90) if p.confidence_q90 else 65.0,
            stress_level="medium",
            horizon_hours=p.horizon_hours or 1,
        )
        for p in predictions_db[:72]  # Limit to 72 hours
    ]

    return PredictionResponse(
        generated_at=latest_batch,
        as_of=latest_batch,
        predictions=predictions,
        feature_importance={},
        model_version="tft-v1-synthetic",
        confidence_score=0.8,
        warning=None,
    )


@router.get("/accuracy")
async def get_prediction_accuracy(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Get model accuracy metrics by horizon."""
    # Query predictions with actual scores
    stmt = select(MoodPrediction).where(MoodPrediction.actual_score.is_not(None))
    result = await db.execute(stmt)
    predictions = result.scalars().all()

    if not predictions:
        return {
            "message": "No accuracy data available yet",
            "buckets": {},
        }

    # Group by horizon buckets
    buckets = {
        "1-6h": [],
        "7-24h": [],
        "25-48h": [],
        "49-72h": [],
    }

    for p in predictions:
        mae = abs(p.predicted_score - p.actual_score)
        if p.horizon_hours <= 6:
            buckets["1-6h"].append(mae)
        elif p.horizon_hours <= 24:
            buckets["7-24h"].append(mae)
        elif p.horizon_hours <= 48:
            buckets["25-48h"].append(mae)
        else:
            buckets["49-72h"].append(mae)

    return {
        "total_predictions": len(predictions),
        "buckets": {
            bucket: {
                "mae": sum(maes) / len(maes) if maes else None,
                "count": len(maes),
            }
            for bucket, maes in buckets.items()
        },
    }

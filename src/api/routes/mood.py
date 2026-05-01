"""Mood endpoint definitions for the UEIP API."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_db
from src.api.schemas.models import (
    CurrentMoodResponse, DistrictMoodResponse, EmotionScoresResponse, FactorResponse,
    HourlyMoodResponse, MoodHistoryRequest, MoodHistoryResponse,
    SignalContributionResponse, SpatialMoodResponse, TopicResponse,
)
from src.database.connection import get_database_manager
from src.database.models import MoodScore, TrafficReading
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)
router = APIRouter(prefix="/mood", tags=["Mood"])


def _get_stress_level(score: float) -> str:
    if score < 35:
        return "critical"
    elif score < 45:
        return "high_stress"
    elif score < 50:
        return "elevated"
    elif score < 55:
        return "neutral"
    elif score < 65:
        return "positive"
    else:
        return "very_positive"


@router.get("/current", response_model=CurrentMoodResponse)
async def get_current_mood(response: Response, db: Annotated[AsyncSession, Depends(get_db)]) -> CurrentMoodResponse:
    """Get current city mood with attribution."""
    try:
        db_manager = get_database_manager()
        cache_raw = await db_manager.redis.get("ueip:latest_mood")
        mood_data = json.loads(cache_raw) if cache_raw else None

        if not mood_data:
            stmt = select(MoodScore).order_by(desc(MoodScore.scored_at)).limit(1)
            result = await db.execute(stmt)
            mood_record = result.scalar_one_or_none()
            if not mood_record:
                raise HTTPException(status_code=404, detail="No mood data available")
            mood_data = {
                "scored_at": mood_record.scored_at.isoformat(),
                "overall_score": float(mood_record.overall_score) if mood_record.overall_score else 50.0,
                "anxiety_score": float(mood_record.anxiety_score) if mood_record.anxiety_score else 50.0,
                "joy_score": float(mood_record.joy_score) if mood_record.joy_score else 50.0,
                "frustration_score": float(mood_record.frustration_score) if mood_record.frustration_score else 50.0,
                "fatigue_score": float(mood_record.fatigue_score) if mood_record.fatigue_score else 50.0,
                "anger_score": float(mood_record.anger_score) if mood_record.anger_score else 50.0,
                "signal_contributions": {
                    "weather": {"direction": "neutral", "magnitude_pct": float(mood_record.weather_contribution or 0)},
                    "traffic": {"direction": "neutral", "magnitude_pct": float(mood_record.traffic_contribution or 0)},
                    "social": {"direction": "neutral", "magnitude_pct": float(mood_record.social_contribution or 0)},
                    "news": {"direction": "neutral", "magnitude_pct": float(mood_record.news_contribution or 0)},
                    "events": {"direction": "neutral", "magnitude_pct": float(mood_record.events_contribution or 0)},
                },
                "contributing_factors": mood_record.contributing_factors or [],
                "narrative": "Data available",
                "is_anomaly": False,
            }

        scored_at = datetime.fromisoformat(mood_data["scored_at"])
        now = datetime.now(timezone.utc)
        freshness_minutes = int((now - scored_at).total_seconds() / 60)

        if freshness_minutes > 30:
            response.headers["X-Data-Staleness"] = "true"

        emotion_scores = EmotionScoresResponse(
            anxiety=mood_data.get("anxiety_score", 50),
            joy=mood_data.get("joy_score", 50),
            frustration=mood_data.get("frustration_score", 50),
            fatigue=mood_data.get("fatigue_score", 50),
            anger=mood_data.get("anger_score", 50),
        )

        signal_contributions = [
            SignalContributionResponse(
                source=source,
                direction=contrib.get("direction", "neutral"),
                magnitude_pct=contrib.get("magnitude_pct", 0),
                detail=f"{source} contribution",
            )
            for source, contrib in mood_data.get("signal_contributions", {}).items()
        ]

        contributing_factors = [
            FactorResponse(
                factor_name=f.get("factor_name", "Unknown"),
                factor_type=f.get("factor_type", "traffic"),
                direction=f.get("direction", "negative"),
                magnitude=f.get("magnitude", 0.5),
                detail=f.get("detail", ""),
            )
            for f in mood_data.get("contributing_factors", [])[:5]
        ]

        return CurrentMoodResponse(
            scored_at=scored_at,
            overall_score=mood_data["overall_score"],
            stress_level=_get_stress_level(mood_data["overall_score"]),
            emotion_scores=emotion_scores,
            dominant_emotion="joy" if emotion_scores.joy > 55 else "neutral",
            tweet_volume=0,
            signal_contributions=signal_contributions,
            contributing_factors=contributing_factors,
            narrative=mood_data.get("narrative", "Mood data available"),
            is_anomaly=mood_data.get("is_anomaly", False),
            model_version="1.0.0",
            data_freshness_minutes=freshness_minutes,
        )
    except HTTPException:
        raise
    except Exception as e:
        LOGGER.exception(f"Failed to get current mood: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(e).__name__}: {str(e)[:100]}")


@router.get("/history", response_model=MoodHistoryResponse)
async def get_mood_history(
    request: Annotated[MoodHistoryRequest, Query()],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MoodHistoryResponse:
    """Get mood history with configurable granularity."""
    to_time = datetime.now(timezone.utc)
    from_time = to_time - timedelta(hours=request.hours)

    stmt = select(MoodScore).where(
        MoodScore.scored_at >= from_time,
        MoodScore.scored_at <= to_time,
    ).order_by(MoodScore.scored_at)

    result = await db.execute(stmt)
    records = result.scalars().all()

    if request.granularity == "daily":
        daily_data = {}
        for r in records:
            day = r.scored_at.date()
            if day not in daily_data:
                daily_data[day] = []
            daily_data[day].append(r.overall_score)

        data_points = [
            HourlyMoodResponse(
                scored_at=datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc),
                overall_score=sum(scores) / len(scores),
                anxiety_score=50, joy_score=50, frustration_score=50, tweet_volume=0,
            )
            for day, scores in sorted(daily_data.items())
        ]
    else:
        data_points = [
            HourlyMoodResponse(
                scored_at=r.scored_at,
                overall_score=r.overall_score,
                anxiety_score=r.anxiety_score,
                joy_score=r.joy_score,
                frustration_score=r.frustration_score,
                tweet_volume=0,
            )
            for r in records
        ]

    scores = [dp.overall_score for dp in data_points]
    summary = {
        "mean": sum(scores) / len(scores) if scores else 0,
        "min": min(scores) if scores else 0,
        "max": max(scores) if scores else 0,
        "std": (sum((s - sum(scores)/len(scores))**2 for s in scores) / len(scores))**0.5 if scores else 0,
    }

    return MoodHistoryResponse(
        city="jakarta",
        timezone="Asia/Jakarta",
        from_time=from_time,
        to_time=to_time,
        granularity=request.granularity,
        data_points=data_points,
        summary=summary,
    )


@router.get("/timeline", response_model=list[HourlyMoodResponse])
async def get_mood_timeline(db: Annotated[AsyncSession, Depends(get_db)]) -> list[HourlyMoodResponse]:
    """Get simplified last 24h timeline for visualization."""
    db_manager = get_database_manager()
    cache_raw = await db_manager.redis.get("ueip:mood_history_24h")

    if cache_raw:
        try:
            cache_data = json.loads(cache_raw)
            return [
                HourlyMoodResponse(
                    scored_at=datetime.fromisoformat(d["hour"]),
                    overall_score=d["overall_score"],
                    anxiety_score=50, joy_score=50, frustration_score=50, tweet_volume=0,
                )
                for d in cache_data
            ]
        except (json.JSONDecodeError, KeyError):
            pass

    to_time = datetime.now(timezone.utc)
    from_time = to_time - timedelta(hours=24)

    stmt = select(MoodScore).where(
        MoodScore.scored_at >= from_time,
    ).order_by(MoodScore.scored_at)

    result = await db.execute(stmt)
    records = result.scalars().all()

    return [
        HourlyMoodResponse(
            scored_at=r.scored_at,
            overall_score=r.overall_score,
            anxiety_score=r.anxiety_score,
            joy_score=r.joy_score,
            frustration_score=r.frustration_score,
            tweet_volume=0,
        )
        for r in records
    ]


@router.get("/spatial", response_model=SpatialMoodResponse)
async def get_spatial_mood(db: Annotated[AsyncSession, Depends(get_db)]) -> SpatialMoodResponse:
    """Get spatial mood/congestion data for all districts."""
    db_manager = get_database_manager()
    cache_raw = await db_manager.redis.get("ueip:spatial_mood")

    if cache_raw:
        try:
            return SpatialMoodResponse.parse_raw(cache_raw)
        except Exception:
            pass

    try:
        stmt = select(TrafficReading).order_by(desc(TrafficReading.recorded_at))
        result = await db.execute(stmt)
        records = result.scalars().all()

        # Group by district, get latest per district
        district_data = {}
        for r in records:
            if r.district_id not in district_data:
                district_data[r.district_id] = r

        def _category(idx: float) -> str:
            if idx < 0.2:
                return "free_flow"
            elif idx < 0.4:
                return "light"
            elif idx < 0.6:
                return "moderate"
            elif idx < 0.8:
                return "heavy"
            else:
                return "standstill"

        districts = [
            DistrictMoodResponse(
                district_id=r.district_id,
                district_name=r.district_name or r.district_id,
                lat=float(r.lat) if r.lat else -6.2,
                lon=float(r.lon) if r.lon else 106.8,
                congestion_index=float(r.congestion_index) if r.congestion_index else 0.0,
                congestion_category=_category(float(r.congestion_index) if r.congestion_index else 0.0),
                recorded_at=r.recorded_at,
            )
            for r in district_data.values()
        ]

        sorted_by_congestion = sorted(districts, key=lambda d: d.congestion_index, reverse=True)
        worst = [d.district_name for d in sorted_by_congestion[:5]]
        best = [d.district_name for d in sorted_by_congestion[-5:]]

        city_index = sum(d.congestion_index for d in districts) / len(districts) if districts else 0.0

        response = SpatialMoodResponse(
            recorded_at=datetime.now(timezone.utc),
            districts=districts,
            city_congestion_index=city_index,
            worst_districts=worst,
            best_districts=best,
        )

        await db_manager.redis.setex("ueip:spatial_mood", 900, response.model_dump_json())
        return response
    except Exception as e:
        LOGGER.exception(f"Failed to get spatial mood: {e}")
        raise HTTPException(status_code=500, detail=f"Spatial data error: {str(e)[:100]}")


@router.get("/topics", response_model=list[TopicResponse])
async def get_active_topics() -> list[TopicResponse]:
    """Get top active topics with sentiment analysis."""
    db_manager = get_database_manager()
    cache_raw = await db_manager.redis.get("ueip:active_topics")

    if cache_raw:
        try:
            data = json.loads(cache_raw)
            return [TopicResponse(**t) for t in data]
        except Exception:
            pass

    # Placeholder - would query topic_assignments
    topics = [
        TopicResponse(
            topic_id=1,
            topic_label="Kemacetan Lalu Lintas",
            keywords=["macet", "jalan", "kemacetan", "tol"],
            frequency_pct=25.5,
            sentiment_tendency="negative",
            mood_impact="Increases frustration levels",
        ),
        TopicResponse(
            topic_id=2,
            topic_label="Cuaca Panas Ekstrem",
            keywords=["panas", "cuaca", "bmkg", "terik"],
            frequency_pct=18.3,
            sentiment_tendency="negative",
            mood_impact="Contributes to fatigue",
        ),
        TopicResponse(
            topic_id=3,
            topic_label="Weekend Activities",
            keywords=["libur", "weekend", "jalan-jalan", "hiburan"],
            frequency_pct=15.2,
            sentiment_tendency="positive",
            mood_impact="Boosts joy levels",
        ),
    ]

    await db_manager.redis.setex("ueip:active_topics", 3600, json.dumps([t.model_dump() for t in topics]))
    return topics

"""Pipeline orchestrator for running the complete fusion pipeline.

This module coordinates all components: data loading, NLP processing,
signal normalization, fusion, mood scoring, attribution, and caching.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.database.connection import get_database_manager
from src.database.models import PipelineRun, RawTweet, NewsArticle, WeatherReading, TrafficReading, CityEvent
from src.fusion.causal_attribution import AttributionReport, CausalAttributionEngine, Factor
from src.fusion.mood_scorer import MoodScoreData, MoodScorer
from src.fusion.signal_fuser import FusedSignal, SignalFuser
from src.fusion.signal_normalizers import (
    EventsMoodNormalizer,
    NewsSentimentNormalizer,
    SignalVector,
    TrafficMoodNormalizer,
    TweetSentimentNormalizer,
    WeatherMoodNormalizer,
)
from src.nlp.model_server import get_model_server
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


class FusionPipelineOrchestrator:
    """Main coordinator for the fusion pipeline.

    This orchestrator:
    - Runs the complete hourly pipeline
    - Handles backfill processing
    - Manages Redis caching
    - Tracks pipeline runs in the database
    - Provides error handling and recovery
    """

    def __init__(self) -> None:
        """Initialize the pipeline orchestrator."""
        self.settings = get_settings()
        self.config = load_config()
        self.db_manager = get_database_manager()

        # Initialize components
        self._nlp_server = get_model_server()
        self._tweet_normalizer = TweetSentimentNormalizer()
        self._weather_normalizer = WeatherMoodNormalizer()
        self._traffic_normalizer = TrafficMoodNormalizer()
        self._news_normalizer = NewsSentimentNormalizer()
        self._events_normalizer = EventsMoodNormalizer()
        self._signal_fuser = SignalFuser()
        self._mood_scorer = MoodScorer()
        self._attribution_engine = CausalAttributionEngine()

        LOGGER.info(
            "fusion pipeline orchestrator initialized",
            source="pipeline_orchestrator",
        )

    async def run_hourly_pipeline(
        self,
        target_hour: datetime,
    ) -> MoodScoreData | None:
        """Run the complete hourly pipeline.

        Args:
            target_hour: Hour to process.

        Returns:
            MoodScoreData or None if failed.
        """
        run_id = hashlib.md5(
            f"fusion_{target_hour.isoformat()}".encode()
        ).hexdigest()

        # Log pipeline start
        await self._log_pipeline_start(run_id, target_hour)

        try:
            LOGGER.info(
                "starting hourly fusion pipeline",
                source="pipeline_orchestrator",
                hour=target_hour.isoformat(),
            )

            # Step 1: Load all data for target hour
            LOGGER.info("loading data...", source="pipeline_orchestrator")
            data = await self._load_data(target_hour)

            # Step 2: Run NLP processing on tweets and news
            LOGGER.info("running NLP processing...", source="pipeline_orchestrator")
            processed_data = await self._run_nlp_processing(data)

            # Step 3: Initialize all normalizers
            LOGGER.info("normalizing signals...", source="pipeline_orchestrator")
            signals = self._normalize_signals(processed_data, target_hour)

            # Step 4: Fuse signals
            LOGGER.info("fusing signals...", source="pipeline_orchestrator")
            fused_signal = self._signal_fuser.fuse(signals, target_hour)

            # Step 5: Compute mood score
            LOGGER.info("computing mood score...", source="pipeline_orchestrator")
            mood_score = self._mood_scorer.compute_mood_score(fused_signal)

            # Step 6: Generate attribution report
            LOGGER.info("generating attribution...", source="pipeline_orchestrator")
            attribution = self._generate_attribution(
                mood_score, signals, target_hour, processed_data
            )

            # Attach attribution to mood score
            mood_score.contributing_factors = [
                {
                    "factor_name": f.factor_name,
                    "factor_type": f.factor_type,
                    "direction": f.direction,
                    "magnitude": f.magnitude,
                    "detail": f.detail,
                }
                for f in attribution.contributing_factors
            ]

            # Step 7: Save to database (upsert for idempotency)
            LOGGER.info("saving to database...", source="pipeline_orchestrator")
            await self._save_mood_score(mood_score, run_id)

            # Step 8: Update Redis cache
            LOGGER.info("updating cache...", source="pipeline_orchestrator")
            await self._update_cache(mood_score, attribution)

            # Log pipeline completion
            await self._log_pipeline_complete(
                run_id,
                target_hour,
                "success",
                processed_data.get("tweet_count", 0),
                None,
            )

            LOGGER.info(
                "hourly pipeline completed",
                source="pipeline_orchestrator",
                hour=target_hour.isoformat(),
                overall_score=mood_score.overall_score,
            )

            return mood_score

        except Exception as e:
            LOGGER.exception(
                "hourly pipeline failed",
                source="pipeline_orchestrator",
                hour=target_hour.isoformat(),
                error=str(e),
            )

            await self._log_pipeline_complete(
                run_id,
                target_hour,
                "failed",
                0,
                str(e),
            )

            raise

    async def _load_data(
        self,
        target_hour: datetime,
    ) -> dict[str, Any]:
        """Load all data for the target hour from database.

        Args:
            target_hour: Hour to load data for.

        Returns:
            Dictionary with all loaded data.
        """
        hour_start = target_hour.replace(minute=0, second=0, microsecond=0)
        hour_end = hour_start + timedelta(hours=1)

        async with self.db_manager.get_db_session() as session:
            # Load tweets
            from sqlalchemy import select
            tweet_stmt = select(RawTweet).where(
                RawTweet.collected_at >= hour_start,
                RawTweet.collected_at < hour_end,
            )
            tweet_result = await session.execute(tweet_stmt)
            tweets_df = pd.DataFrame([
                {
                    "tweet_id": t.tweet_id,
                    "text": t.text,
                    "collected_at": t.collected_at,
                    "retweet_count": t.retweet_count,
                    "like_count": t.like_count,
                }
                for t in tweet_result.scalars()
            ])

            # Load weather
            weather_stmt = select(WeatherReading).where(
                WeatherReading.recorded_at >= hour_start,
                WeatherReading.recorded_at < hour_end,
            )
            weather_result = await session.execute(weather_stmt)
            weather_reading = weather_result.scalar_one_or_none()

            # Load traffic
            traffic_stmt = select(TrafficReading).where(
                TrafficReading.recorded_at >= hour_start,
                TrafficReading.recorded_at < hour_end,
            )
            traffic_result = await session.execute(traffic_stmt)
            traffic_df = pd.DataFrame([
                {
                    "district_id": t.district_id,
                    "district_name": t.district_name,
                    "congestion_index": float(t.congestion_index) if t.congestion_index else 0,
                    "recorded_at": t.recorded_at,
                }
                for t in traffic_result.scalars()
            ])

            # Load news (last 6 hours)
            news_start = hour_start - timedelta(hours=6)
            news_stmt = select(NewsArticle).where(
                NewsArticle.published_at >= news_start,
                NewsArticle.published_at < hour_end,
            )
            news_result = await session.execute(news_stmt)
            news_df = pd.DataFrame([
                {
                    "article_id": n.article_id,
                    "title": n.title,
                    "source_name": n.source_name,
                    "published_at": n.published_at,
                    "category": n.category,
                }
                for n in news_result.scalars()
            ])

            # Load events
            events_stmt = select(CityEvent).where(
                CityEvent.start_time <= hour_end,
                CityEvent.end_time >= hour_start,
            )
            events_result = await session.execute(events_stmt)
            active_events = [
                {
                    "event_id": e.event_id,
                    "title": e.title,
                    "event_type": e.event_type,
                    "severity": e.severity,
                    "start_time": e.start_time,
                    "end_time": e.end_time,
                }
                for e in events_result.scalars()
            ]

        return {
            "tweets": tweets_df,
            "weather": weather_reading,
            "traffic": traffic_df,
            "news": news_df,
            "active_events": active_events,
            "tweet_count": len(tweets_df),
            "traffic_district_count": len(traffic_df),
            "news_count": len(news_df),
            "event_count": len(active_events),
        }

    async def _run_nlp_processing(
        self,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Run NLP processing on tweets and news.

        Args:
            data: Dictionary with loaded data.

        Returns:
            Updated dictionary with NLP results.
        """
        processed_data = data.copy()

        # Process tweets
        tweets_df = data.get("tweets", pd.DataFrame())
        if not tweets_df.empty:
            texts = tweets_df["text"].tolist()
            source_ids = tweets_df["tweet_id"].tolist()

            result = self._nlp_server.process_texts_batch(
                texts=texts,
                source_ids=source_ids,
                source_type="tweet",
            )

            # Add sentiment results to tweets dataframe
            tweets_df["emotion_label"] = [r.label for r in result.sentiment_results]
            tweets_df["sentiment_score"] = [r.score for r in result.sentiment_results]
            tweets_df["processed_at"] = datetime.now(timezone.utc)

            processed_data["tweets"] = tweets_df
            processed_data["tweet_sentiments"] = result.sentiment_results
            processed_data["tweet_topics"] = result.topic_assignments

        # Process news
        news_df = data.get("news", pd.DataFrame())
        if not news_df.empty:
            texts = news_df["title"].tolist()
            source_ids = news_df["article_id"].tolist()

            result = self._nlp_server.process_texts_batch(
                texts=texts,
                source_ids=source_ids,
                source_type="news",
            )

            news_df["emotion_label"] = [r.label for r in result.sentiment_results]
            news_df["sentiment_score"] = [r.score for r in result.sentiment_results]

            processed_data["news"] = news_df
            processed_data["news_sentiments"] = result.sentiment_results

        return processed_data

    def _normalize_signals(
        self,
        data: dict[str, Any],
        hour: datetime,
    ) -> dict[str, SignalVector]:
        """Normalize all data sources into signal vectors.

        Args:
            data: Processed data dictionary.
            hour: Target hour.

        Returns:
            Dictionary of signal vectors.
        """
        signals = {}

        # Normalize tweets
        tweets_df = data.get("tweets", pd.DataFrame())
        if not tweets_df.empty:
            signals["social_media"] = self._tweet_normalizer.normalize(tweets_df, hour)
        else:
            signals["social_media"] = SignalVector(
                source="social_media",
                hour=hour,
                confidence=0.0,
            )

        # Normalize weather
        weather = data.get("weather")
        if weather:
            signals["weather"] = self._weather_normalizer.normalize(weather)
        else:
            signals["weather"] = SignalVector(
                source="weather",
                hour=hour,
                confidence=0.0,
            )

        # Normalize traffic
        traffic_df = data.get("traffic", pd.DataFrame())
        if not traffic_df.empty:
            signals["traffic"] = self._traffic_normalizer.normalize(traffic_df, hour)
        else:
            signals["traffic"] = SignalVector(
                source="traffic",
                hour=hour,
                confidence=0.0,
            )

        # Normalize news
        news_df = data.get("news", pd.DataFrame())
        if not news_df.empty:
            signals["news"] = self._news_normalizer.normalize(news_df, hour)
        else:
            signals["news"] = SignalVector(
                source="news",
                hour=hour,
                confidence=0.0,
            )

        # Normalize events
        active_events = data.get("active_events", [])
        # Get upcoming events (next 24 hours)
        upcoming_events = []  # Would query from database

        signals["events"] = self._events_normalizer.normalize(
            active_events, upcoming_events, hour
        )

        return signals

    def _generate_attribution(
        self,
        mood_score: MoodScoreData,
        signals: dict[str, SignalVector],
        hour: datetime,
        data: dict[str, Any],
    ) -> AttributionReport:
        """Generate attribution report.

        Args:
            mood_score: The mood score.
            signals: Signal vectors.
            hour: Target hour.
            data: Processed data.

        Returns:
            AttributionReport.
        """
        # Extract topics from tweet topics
        topics = data.get("tweet_topics", [])

        # Extract worst districts from traffic
        traffic_df = data.get("traffic", pd.DataFrame())
        if not traffic_df.empty:
            worst_districts = traffic_df.nlargest(3, "congestion_index").to_dict("records")
        else:
            worst_districts = []

        # Extract top news
        news_df = data.get("news", pd.DataFrame())
        if not news_df.empty and "sentiment_score" in news_df.columns:
            top_news = news_df.nlargest(3, "sentiment_score").to_dict("records")
        else:
            top_news = []

        # Get active events
        active_events = data.get("active_events", [])

        return self._attribution_engine.generate_attribution_report(
            mood_score=mood_score,
            signals=signals,
            hour=hour,
            topics=topics,
            worst_districts=worst_districts,
            top_news=top_news,
            active_events=active_events,
        )

    async def _save_mood_score(
        self,
        mood_score: MoodScoreData,
        run_id: str,
    ) -> None:
        """Save mood score to database with upsert for idempotency.

        Args:
            mood_score: Mood score to save.
            run_id: Pipeline run ID.
        """
        async with self.db_manager.get_db_session() as session:
            from sqlalchemy import select, update
            from src.database.models import MoodScore as MoodScoreModel

            # Check for existing record
            stmt = select(MoodScoreModel).where(
                MoodScoreModel.computed_at == mood_score.hour
            )
            result = await session.execute(stmt)
            existing = result.scalar_one_or_none()

            if existing:
                # Update existing record
                existing.overall_score = mood_score.overall_score
                existing.anxiety_score = mood_score.anxiety_score
                existing.joy_score = mood_score.joy_score
                existing.frustration_score = mood_score.frustration_score
                existing.fatigue_score = mood_score.fatigue_score
                existing.anger_score = mood_score.anger_score
                existing.raw_weights = mood_score.signal_contributions
                existing.contributing_factors = mood_score.contributing_factors
            else:
                # Insert new record
                model = mood_score.to_model()
                session.add(model)

    async def _update_cache(
        self,
        mood_score: MoodScoreData,
        attribution: AttributionReport,
    ) -> None:
        """Update Redis cache with latest mood and history.

        Args:
            mood_score: Mood score to cache.
            attribution: Attribution report.
        """
        # Update latest mood cache
        cache_data = {
            "hour": mood_score.hour.isoformat(),
            "overall_score": mood_score.overall_score,
            "anxiety_score": mood_score.anxiety_score,
            "joy_score": mood_score.joy_score,
            "frustration_score": mood_score.frustration_score,
            "fatigue_score": mood_score.fatigue_score,
            "anger_score": mood_score.anger_score,
            "is_anomaly": mood_score.is_anomaly,
            "z_score": mood_score.z_score,
            "narrative": attribution.narrative_text,
            "contributing_factors": [
                {
                    "name": f.factor_name,
                    "type": f.factor_type,
                    "direction": f.direction,
                }
                for f in attribution.contributing_factors[:3]
            ],
        }

        await self.db_manager.redis.setex(
            "ueip:latest_mood",
            3600,  # TTL 1 hour
            json.dumps(cache_data),
        )

        # Update 24h history cache
        try:
            # Get existing history
            history_raw = await self.db_manager.redis.get("ueip:mood_history_24h")
            if history_raw:
                history = json.loads(history_raw)
            else:
                history = []

            # Add new entry and keep only last 24
            history.append({
                "hour": mood_score.hour.isoformat(),
                "overall_score": mood_score.overall_score,
            })
            history = history[-24:]

            await self.db_manager.redis.setex(
                "ueip:mood_history_24h",
                7200,  # TTL 2 hours
                json.dumps(history),
            )
        except Exception as e:
            LOGGER.warning(
                "failed to update history cache",
                source="pipeline_orchestrator",
                error=str(e),
            )

    async def _log_pipeline_start(
        self,
        run_id: str,
        target_hour: datetime,
    ) -> None:
        """Log pipeline start to database.

        Args:
            run_id: Run identifier.
            target_hour: Target hour.
        """
        async with self.db_manager.get_db_session() as session:
            run = PipelineRun(
                run_id=run_id,
                pipeline_name="fusion_pipeline",
                status="running",
                started_at=datetime.now(timezone.utc),
                finished_at=None,
                records_processed=0,
                records_failed=0,
                error_message=None,
                metadata_json={"target_hour": target_hour.isoformat()},
            )
            session.add(run)

    async def _log_pipeline_complete(
        self,
        run_id: str,
        target_hour: datetime,
        status: str,
        records_processed: int,
        error_message: str | None,
    ) -> None:
        """Log pipeline completion to database.

        Args:
            run_id: Run identifier.
            target_hour: Target hour.
            status: Final status.
            records_processed: Number of records processed.
            error_message: Error message if failed.
        """
        async with self.db_manager.get_db_session() as session:
            from sqlalchemy import select, update

            stmt = select(PipelineRun).where(PipelineRun.run_id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()

            if run:
                run.status = status
                run.finished_at = datetime.now(timezone.utc)
                run.records_processed = records_processed
                run.error_message = error_message

    async def run_backfill(
        self,
        start_date: date,
        end_date: date,
    ) -> list[MoodScoreData]:
        """Run backfill for a date range.

        Args:
            start_date: Start date.
            end_date: End date.

        Returns:
            List of MoodScoreData objects.
        """
        LOGGER.info(
            "starting backfill",
            source="pipeline_orchestrator",
            start=start_date.isoformat(),
            end=end_date.isoformat(),
        )

        mood_scores = []
        current = datetime.combine(start_date, datetime.min.time(), tzinfo=timezone.utc)
        end = datetime.combine(end_date, datetime.max.time(), tzinfo=timezone.utc)

        # Calculate total hours
        total_hours = int((end - current).total_seconds() / 3600) + 1

        # Process each hour with progress bar
        pbar = tqdm(total=total_hours, desc="Backfill progress")

        hours_processed = 0
        hours_since_last_log = 0

        while current <= end:
            try:
                mood_score = await self.run_hourly_pipeline(current)
                if mood_score:
                    mood_scores.append(mood_score)

                hours_processed += 1
                hours_since_last_log += 1

                # Log progress every 24 hours
                if hours_since_last_log >= 24:
                    LOGGER.info(
                        f"backfill progress: {hours_processed}/{total_hours} hours processed",
                        source="pipeline_orchestrator",
                    )
                    hours_since_last_log = 0

            except Exception as e:
                LOGGER.error(
                    f"backfill failed for hour {current.isoformat()}",
                    source="pipeline_orchestrator",
                    error=str(e),
                )
                # Continue with next hour

            current += timedelta(hours=1)
            pbar.update(1)

        pbar.close()

        LOGGER.info(
            "backfill completed",
            source="pipeline_orchestrator",
            total_scores=len(mood_scores),
        )

        return mood_scores

    async def get_latest_mood(self) -> MoodScoreData | None:
        """Get the latest mood score.

        First tries Redis cache, then queries database.

        Returns:
            MoodScoreData or None.
        """
        # Try cache first
        try:
            cache_raw = await self.db_manager.redis.get("ueip:latest_mood")
            if cache_raw:
                cache_data = json.loads(cache_raw)
                return MoodScoreData(
                    hour=datetime.fromisoformat(cache_data["hour"]),
                    overall_score=cache_data["overall_score"],
                    anxiety_score=cache_data["anxiety_score"],
                    joy_score=cache_data["joy_score"],
                    frustration_score=cache_data["frustration_score"],
                    fatigue_score=cache_data["fatigue_score"],
                    anger_score=cache_data["anger_score"],
                    is_anomaly=cache_data.get("is_anomaly", False),
                    z_score=cache_data.get("z_score", 0.0),
                )
        except Exception as e:
            LOGGER.warning(
                "cache read failed",
                source="pipeline_orchestrator",
                error=str(e),
            )

        # Query database
        async with self.db_manager.get_db_session() as session:
            from sqlalchemy import select, desc
            from src.database.models import MoodScore as MoodScoreModel

            stmt = select(MoodScoreModel).order_by(desc(MoodScoreModel.computed_at)).limit(1)
            result = await session.execute(stmt)
            model = result.scalar_one_or_none()

            if model:
                return MoodScoreData(
                    hour=model.computed_at,
                    overall_score=model.overall_score,
                    anxiety_score=model.anxiety_score,
                    joy_score=model.joy_score,
                    frustration_score=model.frustration_score,
                    fatigue_score=model.fatigue_score,
                    anger_score=model.anger_score,
                    is_anomaly=False,
                    z_score=0.0,
                    signal_contributions=model.raw_weights or {},
                    contributing_factors=model.contributing_factors or [],
                )

        return None

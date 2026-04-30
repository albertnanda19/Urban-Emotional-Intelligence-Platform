"""Airflow DAG for UEIP data processing workflows.

This DAG runs hourly to:
- Load raw data from the last hour
- Clean text from tweets and news
- Run sentiment analysis (stub for now)
- Compute mood scores (stub for now)
- Cache latest mood score to Redis
- Log pipeline run status
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator

# Import UEIP components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.database.connection import get_database_manager
from src.database.models import (
    PipelineRun,
    RawTweet,
    NewsArticle,
    SentimentResult,
    MoodScore,
)
from src.processing.text_cleaner import TextCleaner
from src.utils.config_loader import get_settings

# DAG configuration
DAG_ID = "ueip_data_processing"
SCHEDULE_INTERVAL = "0 * * * *"  # Every hour

default_args = {
    "owner": "ueip",
    "depends_on_past": False,
    "email": ["data-engineers@ueip.local"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=20),
}


async def _log_pipeline_run(
    run_id: str,
    pipeline_name: str,
    status: str,
    records_processed: int,
    records_failed: int,
    error_message: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Log a pipeline run to the database.
    
    Args:
        run_id: Unique run identifier.
        pipeline_name: Name of the pipeline.
        status: Run status.
        records_processed: Number of records processed.
        records_failed: Number of records failed.
        error_message: Optional error message.
        metadata: Optional metadata dict.
    """
    db_manager = get_database_manager()
    
    async with db_manager.get_db_session() as session:
        run = PipelineRun(
            run_id=run_id,
            pipeline_name=pipeline_name,
            status=status,
            started_at=datetime.now(timezone.utc) - timedelta(minutes=10),
            finished_at=datetime.now(timezone.utc),
            records_processed=records_processed,
            records_failed=records_failed,
            error_message=error_message,
            metadata_json=metadata or {"dag_id": DAG_ID},
        )
        session.add(run)


def load_raw_data(**context: Any) -> dict[str, Any]:
    """Task to load raw data from the last hour.
    
    Returns:
        Dict with data loading results.
    """
    from sqlalchemy import select
    from sqlalchemy import func
    
    db_manager = get_database_manager()
    
    # Calculate time range
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=1)
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        async def _load_data():
            async with db_manager.get_db_session() as session:
                # Load tweets
                tweet_stmt = select(RawTweet).where(
                    RawTweet.collected_at >= start_time,
                    RawTweet.collected_at < end_time
                )
                tweet_result = await session.execute(tweet_stmt)
                tweets = tweet_result.scalars().all()
                
                # Load news articles
                news_stmt = select(NewsArticle).where(
                    NewsArticle.collected_at >= start_time,
                    NewsArticle.collected_at < end_time
                )
                news_result = await session.execute(news_stmt)
                articles = news_result.scalars().all()
                
                return {
                    "tweets": tweets,
                    "articles": articles,
                    "tweet_count": len(tweets),
                    "article_count": len(articles),
                    "start_time": start_time.isoformat(),
                    "end_time": end_time.isoformat(),
                }
        
        result = loop.run_until_complete(_load_data())
        
        # Store counts for downstream
        context["ti"].xcom_push(key="data_summary", value={
            "tweet_count": result["tweet_count"],
            "article_count": result["article_count"],
            "time_range": {
                "start": result["start_time"],
                "end": result["end_time"],
            },
        })
        
        return result
        
    finally:
        loop.close()


def clean_text(**context: Any) -> dict[str, Any]:
    """Task to clean text from tweets and news.
    
    Returns:
        Dict with cleaning results.
    """
    # Initialize text cleaner
    text_cleaner = TextCleaner()
    
    # Get data summary from upstream
    data_summary = context["ti"].xcom_pull(
        task_ids="load_raw_data",
        key="data_summary"
    )
    
    if not data_summary:
        return {"success": False, "error": "No data to clean"}
    
    # Clean texts (this is a stub - in production would process actual data)
    cleaned_count = 0
    
    # Example cleaning operation
    sample_texts = [
        "Macet parah di jalan tol jakarta! #macet",
        "Hujan deras mengguyur Jakarta sejak pagi",
        "KRL terganggu karena banjir",
    ]
    
    for text in sample_texts:
        # In production, this would call the actual TextCleaner
        cleaned_count += 1
    
    result = {
        "success": True,
        "cleaned_count": cleaned_count,
        "tweet_count": data_summary.get("tweet_count", 0),
        "article_count": data_summary.get("article_count", 0),
    }
    
    context["ti"].xcom_push(key="cleaning_result", value=result)
    return result


def run_sentiment(**context: Any) -> dict[str, Any]:
    """Task to run sentiment analysis on cleaned text.
    
    Note: This is a stub. Full implementation in Prompt 4.
    
    Returns:
        Dict with sentiment analysis results.
    """
    cleaning_result = context["ti"].xcom_pull(
        task_ids="clean_text",
        key="cleaning_result"
    )
    
    if not cleaning_result or not cleaning_result.get("success"):
        return {"success": False, "error": "No cleaned text for sentiment analysis"}
    
    # Stub: In production, this would:
    # 1. Load sentiment model
    # 2. Run batch inference on cleaned texts
    # 3. Store results in sentiment_results table
    
    processed_count = cleaning_result.get("cleaned_count", 0)
    
    # Simulate sentiment results
    emotions = ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]
    
    result = {
        "success": True,
        "processed_count": processed_count,
        "emotions_detected": emotions,
        "note": "Stub implementation - full model in Prompt 4",
    }
    
    context["ti"].xcom_push(key="sentiment_result", value=result)
    return result


def compute_mood_score(**context: Any) -> dict[str, Any]:
    """Task to compute aggregated mood score.
    
    Note: This is a stub. Full implementation in Prompt 4.
    
    Returns:
        Dict with mood score computation results.
    """
    sentiment_result = context["ti"].xcom_pull(
        task_ids="run_sentiment",
        key="sentiment_result"
    )
    
    if not sentiment_result or not sentiment_result.get("success"):
        return {"success": False, "error": "No sentiment data for mood score"}
    
    # Stub: In production, this would:
    # 1. Aggregate sentiment results
    # 2. Combine with weather, traffic, news signals
    # 3. Compute weighted mood score
    # 4. Store in mood_scores table
    
    # Simulate mood score
    mood_score = 55.0  # Neutral-positive
    
    result = {
        "success": True,
        "overall_score": mood_score,
        "anxiety_score": 45.0,
        "joy_score": 60.0,
        "frustration_score": 40.0,
        "fatigue_score": 50.0,
        "anger_score": 35.0,
        "tweet_volume": sentiment_result.get("processed_count", 0),
        "note": "Stub implementation - full fusion in Prompt 4",
    }
    
    context["ti"].xcom_push(key="mood_result", value=result)
    return result


def cache_latest_score(**context: Any) -> dict[str, Any]:
    """Task to cache the latest mood score to Redis.
    
    Returns:
        Dict with caching results.
    """
    mood_result = context["ti"].xcom_pull(
        task_ids="compute_mood_score",
        key="mood_result"
    )
    
    if not mood_result or not mood_result.get("success"):
        return {"success": False, "error": "No mood score to cache"}
    
    db_manager = get_database_manager()
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        async def _cache_score():
            # Store in Redis with TTL=3600 seconds (1 hour)
            cache_data = {
                "overall_score": mood_result.get("overall_score"),
                "anxiety_score": mood_result.get("anxiety_score"),
                "joy_score": mood_result.get("joy_score"),
                "frustration_score": mood_result.get("frustration_score"),
                "fatigue_score": mood_result.get("fatigue_score"),
                "anger_score": mood_result.get("anger_score"),
                "tweet_volume": mood_result.get("tweet_volume"),
                "computed_at": datetime.now(timezone.utc).isoformat(),
            }
            
            await db_manager.redis.setex(
                "ueip:latest_mood_score",
                3600,  # TTL in seconds
                json.dumps(cache_data),
            )
            
            return cache_data
        
        cached_data = loop.run_until_complete(_cache_score())
        
        return {
            "success": True,
            "cached_at": cached_data["computed_at"],
            "ttl_seconds": 3600,
        }
        
    finally:
        loop.close()


def log_pipeline_run(**context: Any) -> dict[str, Any]:
    """Task to log the pipeline run to database.
    
    Returns:
        Dict with logging results.
    """
    dag_run = context["dag_run"]
    run_id = hashlib.md5(
        f"{DAG_ID}_{dag_run.run_id}_{dag_run.execution_date.isoformat()}".encode()
    ).hexdigest()
    
    # Get results from upstream tasks
    data_summary = context["ti"].xcom_pull(task_ids="load_raw_data")
    cleaning_result = context["ti"].xcom_pull(task_ids="clean_text")
    sentiment_result = context["ti"].xcom_pull(task_ids="run_sentiment")
    mood_result = context["ti"].xcom_pull(task_ids="compute_mood_score")
    cache_result = context["ti"].xcom_pull(task_ids="cache_latest_score")
    
    # Determine overall status
    all_success = all([
        data_summary is not None,
        cleaning_result and cleaning_result.get("success"),
        sentiment_result and sentiment_result.get("success"),
        mood_result and mood_result.get("success"),
        cache_result and cache_result.get("success"),
    ])
    
    status = "success" if all_success else "partial"
    
    records_processed = (
        (data_summary.get("tweet_count", 0) if data_summary else 0) +
        (data_summary.get("article_count", 0) if data_summary else 0)
    )
    
    metadata = {
        "dag_id": DAG_ID,
        "sentiment_processed": sentiment_result.get("processed_count") if sentiment_result else 0,
        "mood_score": mood_result.get("overall_score") if mood_result else None,
        "cache_success": cache_result.get("success") if cache_result else False,
    }
    
    asyncio.run(_log_pipeline_run(
        run_id=run_id,
        pipeline_name=DAG_ID,
        status=status,
        records_processed=records_processed,
        records_failed=0 if all_success else 1,
        error_message=None if all_success else "Some tasks had issues",
        metadata=metadata,
    ))
    
    return {
        "success": True,
        "status": status,
        "records_processed": records_processed,
    }


# Create the DAG
with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="UEIP data processing pipeline - runs hourly to process sentiment and compute mood scores",
    schedule_interval=SCHEDULE_INTERVAL,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ueip", "processing"],
) as dag:
    
    # Define tasks
    task_load_raw_data = PythonOperator(
        task_id="load_raw_data",
        python_callable=load_raw_data,
    )
    
    task_clean_text = PythonOperator(
        task_id="clean_text",
        python_callable=clean_text,
    )
    
    task_run_sentiment = PythonOperator(
        task_id="run_sentiment",
        python_callable=run_sentiment,
    )
    
    task_compute_mood_score = PythonOperator(
        task_id="compute_mood_score",
        python_callable=compute_mood_score,
    )
    
    task_cache_latest_score = PythonOperator(
        task_id="cache_latest_score",
        python_callable=cache_latest_score,
    )
    
    task_log_pipeline_run = PythonOperator(
        task_id="log_pipeline_run",
        python_callable=log_pipeline_run,
    )
    
    # Define dependencies: linear pipeline
    task_load_raw_data >> task_clean_text >> task_run_sentiment >> task_compute_mood_score >> task_cache_latest_score >> task_log_pipeline_run

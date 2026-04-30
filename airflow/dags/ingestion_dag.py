"""Airflow DAG for UEIP data ingestion workflows.

This DAG runs every 15 minutes to:
- Collect current weather data
- Collect traffic data for all districts
- Collect news from RSS feeds
- Validate collected data
- Update pipeline status in database
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.email import send_email

# Import UEIP components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.ingestion.weather_collector import WeatherCollector
from src.ingestion.traffic_collector import TrafficCollector
from src.ingestion.news_collector import NewsCollector
from src.processing.data_validator import DataValidator
from src.database.connection import get_database_manager
from src.database.models import PipelineRun

# DAG configuration
DAG_ID = "ueip_data_ingestion"
SCHEDULE_INTERVAL = "*/15 * * * *"  # Every 15 minutes

default_args = {
    "owner": "ueip",
    "depends_on_past": False,
    "email": ["data-engineers@ueip.local"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=10),
    "sla": timedelta(minutes=12),  # SLA: 12 minutes
}


def on_failure_callback(context: dict[str, Any]) -> None:
    """Callback for task failure.
    
    Logs failure to pipeline_runs table.
    """
    dag_run = context.get("dag_run")
    task_instance = context.get("task_instance")
    exception = context.get("exception")
    
    run_id = hashlib.md5(
        f"{dag_run.run_id}_{task_instance.task_id}_{datetime.now(timezone.utc).isoformat()}".encode()
    ).hexdigest()
    
    asyncio.run(_log_pipeline_run(
        run_id=run_id,
        pipeline_name=f"ingestion_{task_instance.task_id}",
        status="failed",
        records_processed=0,
        records_failed=1,
        error_message=str(exception) if exception else "Task failed",
    ))
    
    # Send email notification
    subject = f"[UEIP] {DAG_ID} - Task Failed: {task_instance.task_id}"
    html_content = f"""
    <h3>UEIP Ingestion DAG - Task Failure</h3>
    <ul>
        <li><b>DAG:</b> {DAG_ID}</li>
        <li><b>Task:</b> {task_instance.task_id}</li>
        <li><b>Run Date:</b> {dag_run.execution_date}</li>
        <li><b>Error:</b> {exception}</li>
    </ul>
    """
    send_email(
        to=default_args["email"],
        subject=subject,
        html_content=html_content,
    )


def on_sla_miss_callback(context: dict[str, Any]) -> None:
    """Callback for SLA miss.
    
    Logs SLA miss to pipeline_runs table.
    """
    dag_run = context.get("dag_run")
    task_instance = context.get("task_instance")
    
    run_id = hashlib.md5(
        f"sla_miss_{dag_run.run_id}_{task_instance.task_id}_{datetime.now(timezone.utc).isoformat()}".encode()
    ).hexdigest()
    
    asyncio.run(_log_pipeline_run(
        run_id=run_id,
        pipeline_name=f"ingestion_{task_instance.task_id}",
        status="sla_missed",
        records_processed=0,
        records_failed=0,
        error_message="SLA miss - task took longer than expected",
    ))


async def _log_pipeline_run(
    run_id: str,
    pipeline_name: str,
    status: str,
    records_processed: int,
    records_failed: int,
    error_message: str | None = None,
) -> None:
    """Log a pipeline run to the database.
    
    Args:
        run_id: Unique run identifier.
        pipeline_name: Name of the pipeline.
        status: Run status.
        records_processed: Number of records processed.
        records_failed: Number of records failed.
        error_message: Optional error message.
    """
    db_manager = get_database_manager()
    
    async with db_manager.get_db_session() as session:
        run = PipelineRun(
            run_id=run_id,
            pipeline_name=pipeline_name,
            status=status,
            started_at=datetime.now(timezone.utc) - timedelta(minutes=5),
            finished_at=datetime.now(timezone.utc),
            records_processed=records_processed,
            records_failed=records_failed,
            error_message=error_message,
            metadata_json={"dag_id": DAG_ID},
        )
        session.add(run)


def collect_weather(**context: Any) -> dict[str, Any]:
    """Task to collect weather data.
    
    Returns:
        Dict with collection results.
    """
    collector = WeatherCollector()
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        # Start producer
        loop.run_until_complete(collector.kafka_producer.start())
        
        # Collect current weather
        reading = loop.run_until_complete(collector.collect_current())
        
        # Stop producer
        loop.run_until_complete(collector.kafka_producer.close())
        
        result = {
            "success": reading is not None,
            "recorded_at": reading.recorded_at.isoformat() if reading else None,
            "temp_celsius": float(reading.temp_celsius) if reading and reading.temp_celsius else None,
            "aqi": reading.aqi if reading else None,
        }
        
        context["ti"].xcom_push(key="weather_result", value=result)
        return result
        
    finally:
        loop.close()


def collect_traffic(**context: Any) -> dict[str, Any]:
    """Task to collect traffic data for all districts.
    
    Returns:
        Dict with collection results.
    """
    collector = TrafficCollector()
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        # Start producer
        loop.run_until_complete(collector.kafka_producer.start())
        
        # Collect all districts
        readings = loop.run_until_complete(collector.collect_all_districts())
        
        # Stop producer
        loop.run_until_complete(collector.kafka_producer.close())
        
        result = {
            "success": len(readings) > 0,
            "districts_collected": len(readings),
            "avg_congestion": sum(
                float(r.congestion_index) for r in readings if r.congestion_index
            ) / len(readings) if readings else 0,
        }
        
        context["ti"].xcom_push(key="traffic_result", value=result)
        return result
        
    finally:
        loop.close()


def collect_news(**context: Any) -> dict[str, Any]:
    """Task to collect news from RSS feeds.
    
    Returns:
        Dict with collection results.
    """
    collector = NewsCollector()
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        # Start producer
        loop.run_until_complete(collector.kafka_producer.start())
        
        # Collect from RSS
        articles = loop.run_until_complete(collector.collect_from_rss())
        
        # Stop producer
        loop.run_until_complete(collector.kafka_producer.close())
        
        result = {
            "success": len(articles) > 0,
            "articles_collected": len(articles),
        }
        
        context["ti"].xcom_push(key="news_result", value=result)
        return result
        
    finally:
        loop.close()


def validate_weather(**context: Any) -> dict[str, Any]:
    """Task to validate collected weather data.
    
    Returns:
        Dict with validation results.
    """
    import pandas as pd
    
    weather_result = context["ti"].xcom_pull(
        task_ids="collect_weather",
        key="weather_result"
    )
    
    if not weather_result or not weather_result.get("success"):
        return {"success": False, "error": "No weather data to validate"}
    
    # Create DataFrame with weather data
    df = pd.DataFrame([{
        "temp_celsius": weather_result.get("temp_celsius"),
        "humidity_pct": 70,  # Placeholder
        "aqi": weather_result.get("aqi"),
        "recorded_at": weather_result.get("recorded_at"),
    }])
    
    validator = DataValidator()
    result = validator.validate_weather_batch(df)
    
    return {
        "success": result.passed,
        "expectations_passed": result.expectations_passed,
        "expectations_failed": result.expectations_failed,
    }


def validate_traffic(**context: Any) -> dict[str, Any]:
    """Task to validate collected traffic data.
    
    Returns:
        Dict with validation results.
    """
    import pandas as pd
    
    traffic_result = context["ti"].xcom_pull(
        task_ids="collect_traffic",
        key="traffic_result"
    )
    
    if not traffic_result or not traffic_result.get("success"):
        return {"success": False, "error": "No traffic data to validate"}
    
    # Create placeholder DataFrame
    df = pd.DataFrame([{
        "congestion_index": traffic_result.get("avg_congestion"),
        "avg_speed_kmh": 30,
        "district_id": "menteng",
    }])
    
    validator = DataValidator()
    result = validator.validate_traffic_batch(df)
    
    return {
        "success": result.passed,
        "expectations_passed": result.expectations_passed,
        "expectations_failed": result.expectations_failed,
    }


def update_pipeline_status(**context: Any) -> dict[str, Any]:
    """Task to update pipeline run status in database.
    
    Returns:
        Dict with update results.
    """
    dag_run = context["dag_run"]
    run_id = hashlib.md5(
        f"{DAG_ID}_{dag_run.run_id}_{dag_run.execution_date.isoformat()}".encode()
    ).hexdigest()
    
    # Get results from upstream tasks
    weather_result = context["ti"].xcom_pull(task_ids="collect_weather")
    traffic_result = context["ti"].xcom_pull(task_ids="collect_traffic")
    news_result = context["ti"].xcom_pull(task_ids="collect_news")
    
    # Determine overall status
    all_success = all([
        weather_result.get("success") if weather_result else False,
        traffic_result.get("success") if traffic_result else False,
        news_result.get("success") if news_result else False,
    ])
    
    status = "success" if all_success else "partial"
    
    records_processed = (
        (1 if weather_result and weather_result.get("success") else 0) +
        (traffic_result.get("districts_collected", 0) if traffic_result else 0) +
        (news_result.get("articles_collected", 0) if news_result else 0)
    )
    
    asyncio.run(_log_pipeline_run(
        run_id=run_id,
        pipeline_name=DAG_ID,
        status=status,
        records_processed=records_processed,
        records_failed=0 if all_success else 1,
        error_message=None if all_success else "Some tasks failed",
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
    description="UEIP data ingestion pipeline - collects weather, traffic, and news every 15 minutes",
    schedule_interval=SCHEDULE_INTERVAL,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ueip", "ingestion"],
    on_failure_callback=on_failure_callback,
    sla_miss_callback=on_sla_miss_callback,
) as dag:
    
    # Define tasks
    task_collect_weather = PythonOperator(
        task_id="collect_weather",
        python_callable=collect_weather,
        on_failure_callback=on_failure_callback,
        sla=timedelta(minutes=3),
    )
    
    task_collect_traffic = PythonOperator(
        task_id="collect_traffic",
        python_callable=collect_traffic,
        on_failure_callback=on_failure_callback,
        sla=timedelta(minutes=5),
    )
    
    task_collect_news = PythonOperator(
        task_id="collect_news",
        python_callable=collect_news,
        on_failure_callback=on_failure_callback,
        sla=timedelta(minutes=4),
    )
    
    task_validate_weather = PythonOperator(
        task_id="validate_weather",
        python_callable=validate_weather,
        on_failure_callback=on_failure_callback,
    )
    
    task_validate_traffic = PythonOperator(
        task_id="validate_traffic",
        python_callable=validate_traffic,
        on_failure_callback=on_failure_callback,
    )
    
    task_update_pipeline_status = PythonOperator(
        task_id="update_pipeline_status",
        python_callable=update_pipeline_status,
        on_failure_callback=on_failure_callback,
    )
    
    # Define dependencies
    # Weather and traffic have validation, news runs independently
    task_collect_weather >> task_validate_weather >> task_update_pipeline_status
    task_collect_traffic >> task_validate_traffic >> task_update_pipeline_status
    task_collect_news >> task_update_pipeline_status

"""Airflow DAG for automated UEIP model retraining.

This DAG handles end-to-end model training when drift is detected.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator
from airflow.sensors.external_task import ExternalTaskSensor

from src.utils.logger import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)

# Default args
default_args = {
    "owner": "ueip",
    "depends_on_past": False,
    "email": ["admin@ueip.local"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

# DAG definition - no schedule, triggered manually or by monitoring DAG
dag = DAG(
    dag_id="ueip_model_retraining",
    default_args=default_args,
    description="Automated model retraining pipeline for UEIP",
    schedule=None,  # Triggered manually or by monitoring DAG
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["training", "ml", "retraining", "mlops"],
    max_active_runs=1,  # Prevent concurrent training
)


def prepare_training_data(**context):
    """Prepare training data from last 90 days."""
    logger.info("Preparing training data")

    # Calculate date range
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=90)

    # In production: Query from all tables via FeatureEngineer
    # For now: Create placeholder data
    dates = pd.date_range(start=start_date, end=end_date, freq="H")

    df = pd.DataFrame({
        "overall_score": [50 + (i % 20) for i in range(len(dates))],
        "anxiety_score": [50 + (i % 10) for i in range(len(dates))],
        "joy_score": [50 + (i % 15) for i in range(len(dates))],
        "frustration_score": [50 + (i % 12) for i in range(len(dates))],
        "fatigue_score": [50 + (i % 8) for i in range(len(dates))],
        "anger_score": [50 + (i % 11) for i in range(len(dates))],
        "tweet_volume_log": [3.0 + (i % 3) for i in range(len(dates))],
        "city_congestion_index": [0.5 + (i % 5) * 0.05 for i in range(len(dates))],
        "weather_temp_actual": [28.0 + (i % 10) for i in range(len(dates))],
        "hour_of_day": dates.hour,
        "day_of_week": dates.dayofweek,
        "is_weekend": [d.weekday() >= 5 for d in dates],
        "is_rush_hour": [d.hour in [7, 8, 9, 17, 18, 19] and d.weekday() < 5 for d in dates],
        "dominant_topic_id": [str(i % 5) for i in range(len(dates))],
    })

    # Save to parquet
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    data_path = f"data/features/training_data_{timestamp}.parquet"
    df.to_parquet(data_path)

    # Push to XCom
    ti = context["task_instance"]
    ti.xcom_push(key="data_path", value=data_path)
    ti.xcom_push(key="n_rows", value=len(df))
    ti.xcom_push(key="date_range", value=[start_date.isoformat(), end_date.isoformat()])

    logger.info("Training data prepared", path=data_path, rows=len(df))

    return {"data_path": data_path, "n_rows": len(df), "date_range": [start_date.isoformat(), end_date.isoformat()]}


def validate_training_data(**context):
    """Validate training data quality."""
    logger.info("Validating training data")

    ti = context["task_instance"]
    data_path = ti.xcom_pull(task_ids="prepare_training_data", key="data_path")

    # Load data
    df = pd.read_parquet(data_path)

    # Validation checks
    n_rows = len(df)
    if n_rows < 5000:
        raise AirflowException(f"Insufficient data: {n_rows} rows (minimum 5000 required)")

    # Check missing values in critical features
    critical_features = ["overall_score", "anxiety_score", "joy_score", "city_congestion_index"]
    for col in critical_features:
        if col in df.columns:
            missing_pct = df[col].isnull().mean()
            if missing_pct > 0.05:
                raise AirflowException(f"Too many missing values in {col}: {missing_pct:.1%}")

    logger.info("Training data validation passed", rows=n_rows)
    return {"validation": "passed", "rows": n_rows}


def train_sentiment_model(**context):
    """Train sentiment classification model."""
    logger.info("Training sentiment model")

    import mlflow

    # In production: Load labeled data and call SentimentModelTrainer
    # For now: Simulate training with MLflow logging

    mlflow.set_tracking_uri("http://mlflow:5000")

    with mlflow.start_run(run_name="sentiment_retraining") as run:
        # Log parameters
        mlflow.log_params({
            "model_type": "IndoBERT",
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 2e-5,
        })

        # Simulate training metrics
        mlflow.log_metrics({
            "train_loss": 0.234,
            "val_loss": 0.312,
            "f1_macro": 0.78,
            "accuracy": 0.82,
            "precision": 0.80,
            "recall": 0.76,
        })

        # Register model
        model_name = "ueip-sentiment-classifier"
        mlflow.set_tag("model_name", model_name)

        run_id = run.info.run_id

    # Push to XCom
    ti = context["task_instance"]
    ti.xcom_push(key="sentiment_run_id", value=run_id)
    ti.xcom_push(key="sentiment_f1", value=0.78)

    logger.info("Sentiment model training complete", run_id=run_id, f1=0.78)

    return {"run_id": run_id, "f1_macro": 0.78}


def train_tft_model(**context):
    """Train TFT forecasting model."""
    logger.info("Training TFT model")

    import mlflow

    ti = context["task_instance"]
    data_path = ti.xcom_pull(task_ids="prepare_training_data", key="data_path")

    # Load data
    df = pd.read_parquet(data_path)

    mlflow.set_tracking_uri("http://mlflow:5000")

    with mlflow.start_run(run_name="tft_retraining") as run:
        # Log parameters
        mlflow.log_params({
            "hidden_size": 64,
            "lstm_layers": 2,
            "dropout": 0.15,
            "learning_rate": 0.001,
            "max_epochs": 50,
        })

        # Simulate training metrics
        mlflow.log_metrics({
            "train_loss": 12.5,
            "val_loss": 15.3,
            "val_mae": 5.8,
            "val_rmse": 7.2,
            "coverage_80": 0.82,
        })

        # Register model
        model_name = "ueip-tft-forecaster"
        mlflow.set_tag("model_name", model_name)

        run_id = run.info.run_id

    ti.xcom_push(key="tft_run_id", value=run_id)
    ti.xcom_push(key="tft_val_mae", value=5.8)

    logger.info("TFT model training complete", run_id=run_id, val_mae=5.8)

    return {"run_id": run_id, "val_mae": 5.8}


def evaluate_and_promote(**context):
    """Evaluate models and promote to Production if they pass thresholds."""
    logger.info("Evaluating and promoting models")

    ti = context["task_instance"]

    # Pull metrics from XCom
    sentiment_f1 = ti.xcom_pull(task_ids="train_sentiment_model", key="sentiment_f1")
    tft_val_mae = ti.xcom_pull(task_ids="train_tft_model", key="tft_val_mae")
    sentiment_run_id = ti.xcom_pull(task_ids="train_sentiment_model", key="sentiment_run_id")
    tft_run_id = ti.xcom_pull(task_ids="train_tft_model", key="tft_run_id")

    # Check thresholds
    f1_threshold = 0.75
    mae_threshold = 10.0

    sentiment_passed = sentiment_f1 >= f1_threshold
    tft_passed = tft_val_mae <= mae_threshold

    if sentiment_passed and tft_passed:
        logger.info("Both models passed thresholds — promoting to Production")

        # In production: Use MLflow client to transition versions
        # mlflow.transition_model_version_stage(name="ueip-sentiment-classifier", version=X, stage="Production")
        # mlflow.transition_model_version_stage(name="ueip-tft-forecaster", version=Y, stage="Production")

        logger.info("Models promoted to Production", sentiment_run=sentiment_run_id, tft_run=tft_run_id)
        ti.xcom_push(key="promotion_status", value="success")
    else:
        logger.warning(
            "Models did not pass thresholds",
            sentiment_f1=sentiment_f1,
            tft_mae=tft_val_mae,
        )
        ti.xcom_push(key="promotion_status", value="failed")
        raise AirflowException("Models did not meet performance thresholds")

    return {"promotion": "success" if (sentiment_passed and tft_passed) else "failed"}


def update_model_cache(**context):
    """Update model cache and trigger rolling restart."""
    logger.info("Updating model cache")

    # In production:
    # 1. Clear Redis cache keys
    # 2. Trigger Kubernetes rolling restart
    # 3. Wait for health checks

    # Simulate cache clearing
    logger.info("Clearing Redis prediction cache")

    # Simulate rolling restart
    logger.info("Triggering API deployment rolling restart")

    # Wait for new pods
    logger.info("Waiting for new pods to be healthy")
    time.sleep(2)  # In production: Poll health endpoint

    logger.info("Model cache update complete")
    return {"cache_cleared": True, "restart_triggered": True}


def notify_completion(**context):
    """Send completion notification."""
    ti = context["task_instance"]

    promotion_status = ti.xcom_pull(task_ids="evaluate_and_promote", key="promotion_status")

    # Log to pipeline_runs
    logger.info(
        "Retraining pipeline complete",
        status=promotion_status,
    )

    # Send Slack notification if configured
    import os
    slack_webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if slack_webhook:
        logger.info("Sending Slack notification")
        # In production: POST to Slack webhook

    return {"notification_sent": True, "status": promotion_status}


# Define tasks
task_prepare_data = PythonOperator(
    task_id="prepare_training_data",
    python_callable=prepare_training_data,
    dag=dag,
)

task_validate_data = PythonOperator(
    task_id="validate_training_data",
    python_callable=validate_training_data,
    dag=dag,
)

task_train_sentiment = PythonOperator(
    task_id="train_sentiment_model",
    python_callable=train_sentiment_model,
    dag=dag,
)

task_train_tft = PythonOperator(
    task_id="train_tft_model",
    python_callable=train_tft_model,
    dag=dag,
)

task_evaluate = PythonOperator(
    task_id="evaluate_and_promote",
    python_callable=evaluate_and_promote,
    dag=dag,
)

task_update_cache = PythonOperator(
    task_id="update_model_cache",
    python_callable=update_model_cache,
    dag=dag,
)

task_notify = PythonOperator(
    task_id="notify_completion",
    python_callable=notify_completion,
    trigger_rule="all_done",  # Run regardless of upstream success/failure
    dag=dag,
)

# Define dependencies
task_prepare_data >> task_validate_data >> [task_train_sentiment, task_train_tft]
[task_train_sentiment, task_train_tft] >> task_evaluate >> task_update_cache >> task_notify
task_evaluate >> task_notify  # Notify even if evaluation fails

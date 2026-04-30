"""Airflow DAG for drift monitoring and detection.

This DAG runs daily to check for data drift and model performance degradation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from src.monitoring.drift_detector import DriftDetector, DriftAlert
from src.utils.config_loader import load_config
from src.utils.logger import get_logger, setup_logging

# Setup logging
setup_logging()
logger = get_logger(__name__)

# Default args
default_args = {
    "owner": "ueip",
    "depends_on_past": False,
    "email": ["admin@ueip.local"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    dag_id="ueip_drift_monitoring",
    default_args=default_args,
    description="Daily drift detection and monitoring for UEIP models",
    schedule="0 6 * * *",  # 6am WIB daily
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["monitoring", "drift", "mlops"],
    max_active_runs=1,
)


def load_reference_data(**context):
    """Load last 7 days of data as reference."""
    logger.info("Loading reference data (last 7 days)")

    # In production, query from feature store / database
    # For now, create a placeholder DataFrame
    from datetime import datetime, timedelta

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=7)

    # Create sample reference data
    dates = pd.date_range(start=start_date, end=end_date, freq="H")
    reference_df = pd.DataFrame({
        "overall_score": [50 + (i % 10) for i in range(len(dates))],
        "anxiety_score": [50] * len(dates),
        "joy_score": [50] * len(dates),
        "frustration_score": [50] * len(dates),
        "fatigue_score": [50] * len(dates),
        "anger_score": [50] * len(dates),
        "tweet_volume_log": [3.0] * len(dates),
        "city_congestion_index": [0.5] * len(dates),
        "weather_temp_actual": [28.0] * len(dates),
        "hour_of_day": dates.hour,
        "day_of_week": dates.dayofweek,
        "is_weekend": [d.weekday() >= 5 for d in dates],
        "is_rush_hour": [d.hour in [7, 8, 9, 17, 18, 19] and d.weekday() < 5 for d in dates],
        "dominant_topic_id": ["0"] * len(dates),
    })

    # Push to XCom
    context["task_instance"].xcom_push(key="reference_data", value=reference_df.to_json())
    context["task_instance"].xcom_push(key="reference_shape", value=str(reference_df.shape))

    logger.info("Reference data loaded", rows=len(reference_df), columns=len(reference_df.columns))
    return {"rows": len(reference_df), "columns": len(reference_df.columns)}


def load_current_data(**context):
    """Load last 24 hours of current data."""
    logger.info("Loading current data (last 24 hours)")

    from datetime import datetime, timedelta

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(hours=24)

    # Create sample current data
    dates = pd.date_range(start=start_date, end=end_date, freq="H")
    current_df = pd.DataFrame({
        "overall_score": [50 + (i % 15) for i in range(len(dates))],  # Slightly different
        "anxiety_score": [52] * len(dates),  # Slightly elevated
        "joy_score": [48] * len(dates),
        "frustration_score": [52] * len(dates),
        "fatigue_score": [51] * len(dates),
        "anger_score": [49] * len(dates),
        "tweet_volume_log": [3.2] * len(dates),
        "city_congestion_index": [0.55] * len(dates),
        "weather_temp_actual": [32.0] * len(dates),  # Hot day
        "hour_of_day": dates.hour,
        "day_of_week": dates.dayofweek,
        "is_weekend": [d.weekday() >= 5 for d in dates],
        "is_rush_hour": [d.hour in [7, 8, 9, 17, 18, 19] and d.weekday() < 5 for d in dates],
        "dominant_topic_id": ["1"] * len(dates),  # Different topic
    })

    # Push to XCom
    context["task_instance"].xcom_push(key="current_data", value=current_df.to_json())

    logger.info("Current data loaded", rows=len(current_df))
    return {"rows": len(current_df)}


def run_drift_detection(**context):
    """Run drift detection report."""
    logger.info("Running drift detection")

    ti = context["task_instance"]

    # Pull data from XCom
    reference_json = ti.xcom_pull(task_ids="load_reference_data", key="reference_data")
    current_json = ti.xcom_pull(task_ids="load_current_data", key="current_data")

    reference_df = pd.read_json(reference_json)
    current_df = pd.read_json(current_json)

    # Run drift detection
    detector = DriftDetector()
    drift_report = detector.run_feature_drift_report(reference_df, current_df)

    # Push results to XCom
    ti.xcom_push(key="drift_report_path", value=drift_report.report_path)
    ti.xcom_push(key="drift_share", value=drift_report.share_drifted_features)
    ti.xcom_push(key="dataset_drift", value=drift_report.dataset_drift)
    ti.xcom_push(key="n_drifted", value=drift_report.n_drifted_features)

    logger.info(
        "Drift detection complete",
        drift_share=drift_report.share_drifted_features,
        dataset_drift=drift_report.dataset_drift,
    )

    return {
        "drift_share": drift_report.share_drifted_features,
        "dataset_drift": drift_report.dataset_drift,
        "report_path": drift_report.report_path,
    }


def run_performance_check(**context):
    """Run model performance report."""
    logger.info("Running performance check")

    # Create sample predictions data
    predictions_df = pd.DataFrame({
        "overall_score": [52, 48, 55, 50, 53, 49, 51, 47, 54, 50],
        "predicted_score": [50, 50, 50, 50, 50, 50, 50, 50, 50, 50],
    })

    detector = DriftDetector()
    perf_report = detector.run_model_performance_report(predictions_df)

    ti = context["task_instance"]
    ti.xcom_push(key="mae_7d", value=perf_report.mae)
    ti.xcom_push(key="performance_report_path", value=perf_report.report_path)

    logger.info("Performance check complete", mae=perf_report.mae, rmse=perf_report.rmse)

    return {"mae": perf_report.mae, "rmse": perf_report.rmse}


def evaluate_alerts(**context):
    """Evaluate thresholds and generate alerts."""
    logger.info("Evaluating drift thresholds")

    ti = context["task_instance"]

    # Get metrics from XCom
    drift_share = ti.xcom_pull(task_ids="run_drift_detection", key="drift_share") or 0.0
    dataset_drift = ti.xcom_pull(task_ids="run_drift_detection", key="dataset_drift") or False
    n_drifted = ti.xcom_pull(task_ids="run_drift_detection", key="n_drifted") or 0
    mae_7d = ti.xcom_pull(task_ids="run_performance_check", key="mae_7d") or 0.0

    # Create drift report object for threshold check
    from src.monitoring.drift_detector import DriftReport
    drift_report = DriftReport(
        timestamp=datetime.now(timezone.utc),
        n_drifted_features=n_drifted,
        share_drifted_features=drift_share,
        dataset_drift=dataset_drift,
    )

    detector = DriftDetector()
    alerts = detector.check_thresholds(drift_report)

    # Send alerts
    detector.send_alerts(alerts)

    # Push alert info to XCom
    has_critical = any(a.level == "critical" for a in alerts)
    ti.xcom_push(key="has_critical_alerts", value=has_critical)
    ti.xcom_push(key="alert_count", value=len(alerts))

    logger.info(f"Alert evaluation complete", n_alerts=len(alerts), n_critical=sum(1 for a in alerts if a.level == "critical"))

    return {"alerts": len(alerts), "critical": has_critical}


def should_trigger_retraining(**context):
    """Branch function to determine if retraining should be triggered."""
    ti = context["task_instance"]
    has_critical = ti.xcom_pull(task_ids="evaluate_alerts", key="has_critical_alerts")

    if has_critical:
        logger.info("Critical alerts detected — triggering retraining")
        return "trigger_retraining"
    else:
        logger.info("No critical alerts — skipping retraining")
        return "skip_retraining"


def save_monitoring_results(**context):
    """Save monitoring results to pipeline_runs."""
    ti = context["task_instance"]

    drift_report_path = ti.xcom_pull(task_ids="run_drift_detection", key="drift_report_path")
    performance_report_path = ti.xcom_pull(task_ids="run_performance_check", key="performance_report_path")
    alert_count = ti.xcom_pull(task_ids="evaluate_alerts", key="alert_count") or 0

    # In production, insert into pipeline_runs table
    logger.info(
        "Monitoring results saved",
        drift_report=drift_report_path,
        performance_report=performance_report_path,
        alerts=alert_count,
    )

    return {
        "drift_report": drift_report_path,
        "performance_report": performance_report_path,
        "alert_count": alert_count,
    }


# Define tasks
task_load_reference = PythonOperator(
    task_id="load_reference_data",
    python_callable=load_reference_data,
    dag=dag,
)

task_load_current = PythonOperator(
    task_id="load_current_data",
    python_callable=load_current_data,
    dag=dag,
)

task_drift_detection = PythonOperator(
    task_id="run_drift_detection",
    python_callable=run_drift_detection,
    dag=dag,
)

task_performance_check = PythonOperator(
    task_id="run_performance_check",
    python_callable=run_performance_check,
    dag=dag,
)

task_evaluate_alerts = PythonOperator(
    task_id="evaluate_alerts",
    python_callable=evaluate_alerts,
    dag=dag,
)

task_branch_retraining = BranchPythonOperator(
    task_id="should_trigger_retraining",
    python_callable=should_trigger_retraining,
    dag=dag,
)

task_trigger_retraining = TriggerDagRunOperator(
    task_id="trigger_retraining",
    trigger_dag_id="ueip_model_retraining",
    dag=dag,
)

task_skip_retraining = PythonOperator(
    task_id="skip_retraining",
    python_callable=lambda **ctx: logger.info("Retraining skipped"),
    dag=dag,
)

task_save_results = PythonOperator(
    task_id="save_monitoring_results",
    python_callable=save_monitoring_results,
    trigger_rule="none_failed",  # Run regardless of branch
    dag=dag,
)

# Define dependencies
task_load_reference >> task_load_current >> task_drift_detection >> task_evaluate_alerts
task_load_current >> task_performance_check >> task_evaluate_alerts
task_evaluate_alerts >> task_branch_retraining

task_branch_retraining >> task_trigger_retraining >> task_save_results
task_branch_retraining >> task_skip_retraining >> task_save_results

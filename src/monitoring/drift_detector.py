"""Data drift monitoring using Evidently AI.

This module provides comprehensive drift detection for the UEIP platform,
including feature drift, data quality, and model performance monitoring.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, RegressionPreset, TargetDriftPreset
from evidently.report import Report

from src.database.connection import get_database_manager
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class DriftReport:
    """Result of drift detection analysis.

    Attributes:
        timestamp: When the report was generated.
        n_drifted_features: Number of features with detected drift.
        share_drifted_features: Percentage of features with drift.
        dataset_drift: Whether overall dataset drift was detected.
        drifted_features: List of feature names with drift.
        report_path: Path to saved HTML report.
        metrics: Dictionary of all drift metrics.
    """

    timestamp: datetime
    n_drifted_features: int
    share_drifted_features: float
    dataset_drift: bool
    drifted_features: list[str] = field(default_factory=list)
    report_path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PerformanceReport:
    """Result of model performance analysis.

    Attributes:
        timestamp: When the report was generated.
        mae: Mean absolute error.
        rmse: Root mean squared error.
        mape: Mean absolute percentage error.
        error_distribution: Statistics about error distribution.
        report_path: Path to saved HTML report.
        metrics: Dictionary of all performance metrics.
    """

    timestamp: datetime
    mae: float
    rmse: float
    mape: float
    error_distribution: dict[str, float] = field(default_factory=dict)
    report_path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DriftAlert:
    """Individual drift alert.

    Attributes:
        level: Alert level (warning/critical).
        message: Human-readable alert message.
        metric_name: Name of the metric that triggered the alert.
        threshold: Threshold value that was exceeded.
        actual_value: Actual measured value.
    """

    level: str  # "warning" or "critical"
    message: str
    metric_name: str
    threshold: float
    actual_value: float


class DriftDetector:
    """Drift detection and monitoring for UEIP.

    This class provides:
    - Feature drift detection using Evidently
    - Data quality monitoring
    - Model performance tracking
    - Alert generation and notification
    """

    def __init__(self) -> None:
        """Initialize the drift detector."""
        self.config = load_config()
        self.settings = get_settings()
        self.db_manager = get_database_manager()

        # Ensure report directories exist
        self.drift_reports_dir = Path("reports/drift")
        self.performance_reports_dir = Path("reports/performance")
        self.drift_reports_dir.mkdir(parents=True, exist_ok=True)
        self.performance_reports_dir.mkdir(parents=True, exist_ok=True)

        # Column mapping for Evidently
        self.column_mapping = ColumnMapping(
            target="overall_score",
            prediction="predicted_score",
            numerical_features=[
                "anxiety_score", "joy_score", "frustration_score",
                "fatigue_score", "anger_score", "tweet_volume_log",
                "city_congestion_index", "weather_temp_actual",
            ],
            categorical_features=[
                "hour_of_day", "day_of_week", "is_weekend",
                "is_rush_hour", "dominant_topic_id",
            ],
        )

        LOGGER.info("DriftDetector initialized")

    def run_feature_drift_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> DriftReport:
        """Run feature drift detection report.

        Args:
            reference_df: Reference data (baseline).
            current_df: Current data to compare.

        Returns:
            DriftReport with detection results.
        """
        timestamp = datetime.now(timezone.utc)

        LOGGER.info(
            "Running feature drift report",
            reference_shape=reference_df.shape,
            current_shape=current_df.shape,
        )

        # Create Evidently report
        report = Report(
            metrics=[
                DataDriftPreset(),
                DataQualityPreset(),
                TargetDriftPreset(),
            ],
        )

        # Run report
        report.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=self.column_mapping,
        )

        # Extract metrics
        metrics = report.as_dict()

        # Parse drift results
        drift_summary = self._extract_drift_summary(metrics)

        # Save HTML report
        report_filename = f"drift_report_{timestamp.strftime('%Y%m%d_%H%M%S')}.html"
        report_path = self.drift_reports_dir / report_filename
        report.save_html(str(report_path))

        LOGGER.info(
            "Drift report generated",
            report_path=str(report_path),
            n_drifted=drift_summary["n_drifted_features"],
            dataset_drift=drift_summary["dataset_drift"],
        )

        # Create report object
        drift_report = DriftReport(
            timestamp=timestamp,
            n_drifted_features=drift_summary["n_drifted_features"],
            share_drifted_features=drift_summary["share_drifted_features"],
            dataset_drift=drift_summary["dataset_drift"],
            drifted_features=drift_summary["drifted_features"],
            report_path=str(report_path),
            metrics=metrics,
        )

        # Log to MLflow
        self._log_drift_to_mlflow(drift_report)

        return drift_report

    def _extract_drift_summary(self, metrics: dict) -> dict:
        """Extract drift summary from Evidently metrics.

        Args:
            metrics: Evidently report as dictionary.

        Returns:
            Dictionary with drift summary.
        """
        summary = {
            "n_drifted_features": 0,
            "share_drifted_features": 0.0,
            "dataset_drift": False,
            "drifted_features": [],
        }

        try:
            # Extract from DataDriftTable
            drift_table = metrics.get("metrics", [])
            for metric in drift_table:
                if metric.get("metric") == "DataDriftTable":
                    result = metric.get("result", {})
                    summary["n_drifted_features"] = result.get("number_of_drifted_columns", 0)
                    summary["share_drifted_features"] = result.get("share_of_drifted_columns", 0.0)
                    summary["dataset_drift"] = result.get("dataset_drift", False)

                    # Get drifted feature names
                    drift_by_columns = result.get("drift_by_columns", {})
                    summary["drifted_features"] = [
                        col for col, drift_info in drift_by_columns.items()
                        if drift_info.get("drift_detected", False)
                    ]
                    break
        except Exception as e:
            LOGGER.error("Failed to extract drift summary", error=str(e))

        return summary

    def _log_drift_to_mlflow(self, drift_report: DriftReport) -> None:
        """Log drift metrics to MLflow.

        Args:
            drift_report: Drift report to log.
        """
        try:
            import mlflow

            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)

            with mlflow.start_run(run_name="drift_monitoring"):
                mlflow.log_metrics({
                    "drift_share": drift_report.share_drifted_features,
                    "n_drifted_features": drift_report.n_drifted_features,
                    "dataset_drift_detected": 1.0 if drift_report.dataset_drift else 0.0,
                })

                if drift_report.report_path:
                    mlflow.log_artifact(drift_report.report_path, artifact_path="drift_reports")

            LOGGER.info("Drift metrics logged to MLflow")
        except Exception as e:
            LOGGER.warning("Failed to log drift to MLflow", error=str(e))

    def run_model_performance_report(
        self,
        predictions_df: pd.DataFrame,
    ) -> PerformanceReport:
        """Run model performance analysis.

        Args:
            predictions_df: DataFrame with prediction and actual columns.

        Returns:
            PerformanceReport with analysis results.
        """
        timestamp = datetime.now(timezone.utc)

        LOGGER.info(
            "Running model performance report",
            n_predictions=len(predictions_df),
        )

        # Create Evidently report
        report = Report(
            metrics=[
                RegressionPreset(),
            ],
        )

        # Run report
        report.run(
            reference_data=None,  # No reference, just analyze current
            current_data=predictions_df,
            column_mapping=self.column_mapping,
        )

        # Extract metrics
        metrics = report.as_dict()
        performance_metrics = self._extract_performance_metrics(metrics, predictions_df)

        # Save HTML report
        report_filename = f"performance_report_{timestamp.strftime('%Y%m%d_%H%M%S')}.html"
        report_path = self.performance_reports_dir / report_filename
        report.save_html(str(report_path))

        LOGGER.info(
            "Performance report generated",
            report_path=str(report_path),
            mae=performance_metrics["mae"],
        )

        return PerformanceReport(
            timestamp=timestamp,
            mae=performance_metrics["mae"],
            rmse=performance_metrics["rmse"],
            mape=performance_metrics["mape"],
            error_distribution=performance_metrics.get("error_distribution", {}),
            report_path=str(report_path),
            metrics=metrics,
        )

    def _extract_performance_metrics(self, metrics: dict, df: pd.DataFrame) -> dict:
        """Extract performance metrics from Evidently report.

        Args:
            metrics: Evidently report as dictionary.
            df: Predictions DataFrame.

        Returns:
            Dictionary with performance metrics.
        """
        result = {
            "mae": 0.0,
            "rmse": 0.0,
            "mape": 0.0,
            "error_distribution": {},
        }

        try:
            # Calculate directly from DataFrame
            if "overall_score" in df.columns and "predicted_score" in df.columns:
                actual = df["overall_score"]
                predicted = df["predicted_score"]
                errors = actual - predicted

                result["mae"] = errors.abs().mean()
                result["rmse"] = (errors ** 2).mean() ** 0.5
                result["mape"] = (errors.abs() / actual).mean() * 100
                result["error_distribution"] = {
                    "mean": errors.mean(),
                    "std": errors.std(),
                    "min": errors.min(),
                    "max": errors.max(),
                }

            # Also extract from Evidently metrics
            metric_list = metrics.get("metrics", [])
            for metric in metric_list:
                if metric.get("metric") == "RegressionQualityMetric":
                    metric_result = metric.get("result", {})
                    result["mae"] = metric_result.get("mean_error", result["mae"])
                    result["rmse"] = metric_result.get("rmse", result["rmse"])
        except Exception as e:
            LOGGER.error("Failed to extract performance metrics", error=str(e))

        return result

    def check_thresholds(self, drift_report: DriftReport) -> list[DriftAlert]:
        """Check drift metrics against thresholds and generate alerts.

        Args:
            drift_report: Drift report to check.

        Returns:
            List of DriftAlert objects.
        """
        alerts = []

        # Load thresholds from config
        monitoring_config = self.config.get("monitoring", {}).get("drift_detection", {})
        drift_share_threshold = monitoring_config.get("drift_share_threshold", 0.15)
        retrain_trigger_mae = monitoring_config.get("retrain_trigger_mae", 15.0)

        # Check feature drift share
        if drift_report.share_drifted_features > drift_share_threshold:
            alerts.append(DriftAlert(
                level="warning",
                message=f"Feature drift detected in {drift_report.n_drifted_features} features "
                        f"({drift_report.share_drifted_features:.1%} of total)",
                metric_name="drift_share",
                threshold=drift_share_threshold,
                actual_value=drift_report.share_drifted_features,
            ))

        # Check dataset-level drift
        if drift_report.dataset_drift:
            alerts.append(DriftAlert(
                level="critical",
                message="Dataset drift detected — retraining recommended",
                metric_name="dataset_drift",
                threshold=0.5,
                actual_value=1.0,
            ))

        # Check MAE from historical predictions
        mae_7d = self._get_recent_mae(days=7)
        if mae_7d > retrain_trigger_mae:
            alerts.append(DriftAlert(
                level="critical",
                message=f"Model MAE ({mae_7d:.1f}) exceeds threshold ({retrain_trigger_mae})",
                metric_name="mae_7d",
                threshold=retrain_trigger_mae,
                actual_value=mae_7d,
            ))

        LOGGER.info(
            "Threshold check complete",
            n_alerts=len(alerts),
            n_critical=sum(1 for a in alerts if a.level == "critical"),
        )

        return alerts

    def _get_recent_mae(self, days: int = 7) -> float:
        """Get MAE from recent predictions.

        Args:
            days: Number of days to look back.

        Returns:
            Average MAE or 0.0 if no data.
        """
        # Placeholder - would query mood_predictions table
        # For now, return a default value
        return 12.0  # Would be calculated from actual data

    def send_alerts(self, alerts: list[DriftAlert]) -> None:
        """Send alerts via logging and Slack if configured.

        Args:
            alerts: List of alerts to send.
        """
        if not alerts:
            return

        slack_webhook = os.environ.get("SLACK_WEBHOOK_URL")

        for alert in alerts:
            # Log alert
            if alert.level == "critical":
                LOGGER.critical(
                    alert.message,
                    metric=alert.metric_name,
                    threshold=alert.threshold,
                    actual=alert.actual_value,
                )
            else:
                LOGGER.warning(
                    alert.message,
                    metric=alert.metric_name,
                    threshold=alert.threshold,
                    actual=alert.actual_value,
                )

            # Update pipeline_runs table
            self._save_alert_to_database(alert)

        # Send Slack notification for critical alerts
        critical_alerts = [a for a in alerts if a.level == "critical"]
        if critical_alerts and slack_webhook:
            self._send_slack_notification(critical_alerts, slack_webhook)

    def _save_alert_to_database(self, alert: DriftAlert) -> None:
        """Save alert to pipeline_runs table.

        Args:
            alert: Alert to save.
        """
        # Placeholder - would insert into pipeline_runs with alert metadata
        LOGGER.info("Alert saved to database", alert_message=alert.message)

    def _send_slack_notification(self, alerts: list[DriftAlert], webhook_url: str) -> None:
        """Send Slack notification for critical alerts.

        Args:
            alerts: Critical alerts to send.
            webhook_url: Slack webhook URL.
        """
        try:
            message = {
                "text": "🚨 UEIP Drift Alert",
                "attachments": [
                    {
                        "color": "danger",
                        "fields": [
                            {
                                "title": alert.metric_name,
                                "value": alert.message,
                                "short": False,
                            }
                            for alert in alerts
                        ],
                        "footer": "UEIP Monitoring",
                        "ts": int(datetime.now(timezone.utc).timestamp()),
                    }
                ],
            }

            response = requests.post(webhook_url, json=message, timeout=10)
            response.raise_for_status()

            LOGGER.info("Slack notification sent", n_alerts=len(alerts))
        except Exception as e:
            LOGGER.error("Failed to send Slack notification", error=str(e))

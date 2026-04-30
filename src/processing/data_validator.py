"""Data validation layer for UEIP using Great Expectations.

This module provides data quality validation for:
- Tweet batches: ID uniqueness, text length, freshness, language
- Weather batches: Temperature/humidity ranges, AQI bounds
- Traffic batches: Congestion index bounds, district ID validation
- Results logging to pipeline_runs table
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import Any

import great_expectations as gx
import pandas as pd
from great_expectations.core.expectation_suite import ExpectationSuite
from great_expectations.expectations import (
    ExpectColumnValuesToBeBetween,
    ExpectColumnValuesToBeOfType,
    ExpectColumnValuesToMatchRegex,
    ExpectColumnValuesToNotBeNull,
    ExpectColumnValuesToBeInSet,
    ExpectColumnUniqueValueCountToBeBetween,
)

from src.database.connection import get_database_manager
from src.database.models import PipelineRun
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Known Jakarta district IDs for traffic validation
JAKARTA_DISTRICT_IDS = {
    "menteng", "gambir", "sawah_besar", "kemayoran", "senen",
    "cempaka_putih", "johar_baru", "tanah_abang",
    "penjaringan", "pademangan", "tanjung_priok", "koja",
    "kelapa_gading", "cilincing", "grogol_petamburan",
    "tambora", "taman_sari", "kembangan", "kebon_jeruk",
    "kalideres", "cengkareng", "palmerah", "tebet",
    "setiabudi", "mampang_prapatan", "pasar_minggu",
    "kebayoran_lama", "kebayoran_baru", "pesanggrahan",
    "cilandak", "jagakarsa", "matraman", "jatinegara",
    "kramat_jati", "pasar_rebo", "cipayung", "ciracas",
    "duren_sawit", "makassar", "pulogadung", "cakung",
}


@dataclass
class ValidationResult:
    """Result of a data validation run.

    Attributes:
        passed: Whether validation passed overall.
        suite_name: Name of the expectation suite used.
        records_validated: Number of records validated.
        expectations_evaluated: Number of expectations checked.
        expectations_passed: Number of expectations that passed.
        expectations_failed: Number of expectations that failed.
        failed_expectations: List of failed expectation descriptions.
        duration_ms: Duration of validation in milliseconds.
        metadata: Additional metadata about the validation.
    """

    passed: bool
    suite_name: str
    records_validated: int
    expectations_evaluated: int = 0
    expectations_passed: int = 0
    expectations_failed: int = 0
    failed_expectations: list[str] = field(default_factory=list)
    duration_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class DataValidator:
    """Data quality validator using Great Expectations.

    This validator provides:
    - Tweet batch validation (uniqueness, length, freshness, language)
    - Weather batch validation (ranges, AQI bounds)
    - Traffic batch validation (congestion index, district IDs)
    - Structured logging to pipeline_runs table
    - Alerting when failure rate exceeds threshold
    """

    def __init__(self, failure_threshold_pct: float = 10.0) -> None:
        """Initialize the data validator.

        Args:
            failure_threshold_pct: Percentage threshold for sending alerts.
        """
        self.settings = get_settings()
        self.config = load_config()
        self.failure_threshold_pct = failure_threshold_pct

        # Initialize Great Expectations context
        try:
            self.ge_context = gx.get_context()
        except Exception:
            # If GE directory doesn't exist, use ephemeral context
            self.ge_context = gx.get_context(mode="ephemeral")

        # Initialize database manager
        self.db_manager = get_database_manager()

        LOGGER.info(
            "data validator initialized",
            source="data_validator",
            failure_threshold_pct=failure_threshold_pct,
        )

    def _create_tweet_suite(self) -> ExpectationSuite:
        """Create expectation suite for tweet validation.

        Returns:
            Great Expectations suite for tweets.
        """
        suite = self.ge_context.suites.add(
            ExpectationSuite(name="tweet_validation_suite")
        )

        # tweet_id: no nulls, unique
        suite.add_expectation(
            ExpectColumnValuesToNotBeNull(column="tweet_id")
        )
        suite.add_expectation(
            ExpectColumnValuesToBeOfType(column="tweet_id", type_="str")
        )

        # text: no nulls, length between 1 and 280
        suite.add_expectation(
            ExpectColumnValuesToNotBeNull(column="text")
        )
        suite.add_expectation(
            ExpectColumnValuesToMatchRegex(
                column="text",
                regex=r"^.{1,280}$",
            )
        )

        # language: in ["id", "en"]
        suite.add_expectation(
            ExpectColumnValuesToBeInSet(
                column="language",
                value_set=["id", "en"],
            )
        )

        # retweet_count, like_count: non-negative integers
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="retweet_count",
                min_value=0,
            )
        )
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="like_count",
                min_value=0,
            )
        )

        return suite

    def _create_weather_suite(self) -> ExpectationSuite:
        """Create expectation suite for weather validation.

        Returns:
            Great Expectations suite for weather.
        """
        suite = self.ge_context.suites.add(
            ExpectationSuite(name="weather_validation_suite")
        )

        # temp_celsius: between -10 and 50
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="temp_celsius",
                min_value=-10,
                max_value=50,
            )
        )

        # humidity_pct: between 0 and 100
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="humidity_pct",
                min_value=0,
                max_value=100,
            )
        )

        # aqi: between 0 and 500
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="aqi",
                min_value=0,
                max_value=500,
            )
        )

        # Critical columns not null
        for col in ["temp_celsius", "humidity_pct", "recorded_at"]:
            suite.add_expectation(
                ExpectColumnValuesToNotBeNull(column=col)
            )

        return suite

    def _create_traffic_suite(self) -> ExpectationSuite:
        """Create expectation suite for traffic validation.

        Returns:
            Great Expectations suite for traffic.
        """
        suite = self.ge_context.suites.add(
            ExpectationSuite(name="traffic_validation_suite")
        )

        # congestion_index: between 0 and 1
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="congestion_index",
                min_value=0.0,
                max_value=1.0,
            )
        )

        # avg_speed_kmh: between 0 and 200
        suite.add_expectation(
            ExpectColumnValuesToBeBetween(
                column="avg_speed_kmh",
                min_value=0,
                max_value=200,
            )
        )

        # district_id: in known set
        suite.add_expectation(
            ExpectColumnValuesToBeInSet(
                column="district_id",
                value_set=list(JAKARTA_DISTRICT_IDS),
            )
        )

        return suite

    def validate_tweet_batch(self, df: pd.DataFrame) -> ValidationResult:
        """Validate a batch of tweets.

        Args:
            df: DataFrame containing tweet data.

        Returns:
            ValidationResult with validation details.
        """
        started_at = perf_counter()

        # Check freshness: collected_at within last 2 hours
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=2)

        freshness_violations = 0
        if "collected_at" in df.columns:
            df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")
            freshness_violations = (df["collected_at"] < cutoff).sum()

        # Create or get suite
        try:
            suite = self._create_tweet_suite()
        except Exception:
            # If suite exists, use it
            suite = self.ge_context.suites.get("tweet_validation_suite")

        # Create batch and validate
        batch = self.ge_context.data_sources.add_pandas("pandas_tweets").add_dataframe(df)
        validator = self.ge_context.get_validator(
            batch_request=batch.batch_request,
            expectation_suite=suite,
        )

        result = validator.validate()

        # Build result
        failed = []
        for res in result.results:
            if not res.success:
                failed.append(str(res.expectation_config.expectation_type))

        # Check uniqueness manually
        if "tweet_id" in df.columns:
            duplicates = df["tweet_id"].duplicated().sum()
            if duplicates > 0:
                failed.append(f"duplicate_tweet_ids: {duplicates}")

        # Include freshness in result
        if freshness_violations > 0:
            failed.append(f"freshness_violations: {freshness_violations}")

        duration = perf_counter() - started_at

        validation_result = ValidationResult(
            passed=len(failed) == 0 and freshness_violations == 0,
            suite_name="tweet_validation_suite",
            records_validated=len(df),
            expectations_evaluated=len(result.results),
            expectations_passed=sum(1 for r in result.results if r.success),
            expectations_failed=sum(1 for r in result.results if not r.success) + (1 if freshness_violations > 0 else 0),
            failed_expectations=failed,
            duration_ms=int(duration * 1000),
            metadata={
                "freshness_violations": int(freshness_violations),
                "duplicate_count": int(duplicates) if "tweet_id" in df.columns else 0,
            },
        )

        self.log_validation_result(validation_result, "tweets")
        return validation_result

    def validate_weather_batch(self, df: pd.DataFrame) -> ValidationResult:
        """Validate a batch of weather readings.

        Args:
            df: DataFrame containing weather data.

        Returns:
            ValidationResult with validation details.
        """
        started_at = perf_counter()

        # Create or get suite
        try:
            suite = self._create_weather_suite()
        except Exception:
            suite = self.ge_context.suites.get("weather_validation_suite")

        # Validate
        batch = self.ge_context.data_sources.add_pandas("pandas_weather").add_dataframe(df)
        validator = self.ge_context.get_validator(
            batch_request=batch.batch_request,
            expectation_suite=suite,
        )

        result = validator.validate()

        failed = []
        for res in result.results:
            if not res.success:
                failed.append(str(res.expectation_config.expectation_type))

        duration = perf_counter() - started_at

        validation_result = ValidationResult(
            passed=len(failed) == 0,
            suite_name="weather_validation_suite",
            records_validated=len(df),
            expectations_evaluated=len(result.results),
            expectations_passed=sum(1 for r in result.results if r.success),
            expectations_failed=sum(1 for r in result.results if not r.success),
            failed_expectations=failed,
            duration_ms=int(duration * 1000),
        )

        self.log_validation_result(validation_result, "weather")
        return validation_result

    def validate_traffic_batch(self, df: pd.DataFrame) -> ValidationResult:
        """Validate a batch of traffic readings.

        Args:
            df: DataFrame containing traffic data.

        Returns:
            ValidationResult with validation details.
        """
        started_at = perf_counter()

        # Create or get suite
        try:
            suite = self._create_traffic_suite()
        except Exception:
            suite = self.ge_context.suites.get("traffic_validation_suite")

        # Validate
        batch = self.ge_context.data_sources.add_pandas("pandas_traffic").add_dataframe(df)
        validator = self.ge_context.get_validator(
            batch_request=batch.batch_request,
            expectation_suite=suite,
        )

        result = validator.validate()

        failed = []
        for res in result.results:
            if not res.success:
                failed.append(str(res.expectation_config.expectation_type))

        # Check district IDs
        invalid_districts = []
        if "district_id" in df.columns:
            invalid = df[~df["district_id"].isin(JAKARTA_DISTRICT_IDS)]
            if len(invalid) > 0:
                invalid_districts = invalid["district_id"].unique().tolist()
                failed.append(f"invalid_districts: {invalid_districts}")

        duration = perf_counter() - started_at

        validation_result = ValidationResult(
            passed=len(failed) == 0,
            suite_name="traffic_validation_suite",
            records_validated=len(df),
            expectations_evaluated=len(result.results),
            expectations_passed=sum(1 for r in result.results if r.success),
            expectations_failed=sum(1 for r in result.results if not r.success) + (1 if invalid_districts else 0),
            failed_expectations=failed,
            duration_ms=int(duration * 1000),
            metadata={"invalid_districts": invalid_districts},
        )

        self.log_validation_result(validation_result, "traffic")
        return validation_result

    async def log_validation_result(
        self,
        result: ValidationResult,
        source: str,
    ) -> None:
        """Log validation result and send alert if needed.

        Args:
            result: The ValidationResult to log.
            source: Data source name (tweets, weather, traffic).
        """
        # Calculate failure percentage
        if result.expectations_evaluated > 0:
            failure_pct = (
                result.expectations_failed / result.expectations_evaluated
            ) * 100
        else:
            failure_pct = 0

        # Determine status
        if not result.passed:
            if failure_pct > self.failure_threshold_pct:
                status = "failed"
            else:
                status = "partial"
        else:
            status = "success"

        # Log to database
        run_id = hashlib.md5(
            f"validation_{source}_{datetime.now(timezone.utc).isoformat()}".encode()
        ).hexdigest()

        try:
            async with self.db_manager.get_db_session() as session:
                pipeline_run = PipelineRun(
                    run_id=run_id,
                    pipeline_name=f"data_validation_{source}",
                    status=status,
                    started_at=datetime.now(timezone.utc) - timedelta(milliseconds=result.duration_ms),
                    finished_at=datetime.now(timezone.utc),
                    records_processed=result.records_validated,
                    records_failed=result.expectations_failed,
                    error_message=json.dumps(result.failed_expectations) if result.failed_expectations else None,
                    metadata_json={
                        "suite_name": result.suite_name,
                        "expectations_evaluated": result.expectations_evaluated,
                        "expectations_passed": result.expectations_passed,
                        "failure_pct": failure_pct,
                        "validation_metadata": result.metadata,
                    },
                )
                session.add(pipeline_run)

            LOGGER.info(
                "validation logged",
                source="data_validator",
                source_data=source,
                status=status,
                failure_pct=failure_pct,
                duration_ms=result.duration_ms,
            )

        except Exception as e:
            LOGGER.exception(
                "failed to log validation result",
                source="data_validator",
                error=str(e),
            )

        # Alert if failure rate exceeds threshold
        if failure_pct > self.failure_threshold_pct:
            LOGGER.error(
                "validation alert: failure rate exceeds threshold",
                source="data_validator",
                source_data=source,
                failure_pct=failure_pct,
                threshold_pct=self.failure_threshold_pct,
                failed_expectations=result.failed_expectations,
            )

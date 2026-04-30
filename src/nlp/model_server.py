"""Model serving layer for UEIP NLP models.

This module provides a unified model server for sentiment analysis
and topic modeling with lazy loading and batch processing support.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import mlflow
import mlflow.transformers
from mlflow.tracking import MlflowClient

from src.nlp.sentiment_model import IndoBERTSentimentClassifier, SentimentResult
from src.nlp.topic_model import UEIPTopicModel
from src.processing.text_cleaner import IndonesianTextCleaner
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class BatchNLPResult:
    """Result of batch NLP processing.

    Attributes:
        sentiment_results: List of SentimentResult objects.
        topic_assignments: List of topic assignment dictionaries.
        processing_summary: Summary of batch processing.
    """

    sentiment_results: list[SentimentResult] = field(default_factory=list)
    topic_assignments: list[dict[str, Any]] = field(default_factory=list)
    processing_summary: dict[str, Any] = field(default_factory=dict)


class NLPModelServer:
    """Unified model server for UEIP NLP models.

    This server provides:
    - Lazy loading of both sentiment and topic models
    - Batch processing of texts
    - Unified result format
    - Model info and health checks
    - Processing metrics tracking

    Implemented as a singleton for resource efficiency.
    """

    _instance: NLPModelServer | None = None
    _initialized: bool = False

    def __new__(cls) -> NLPModelServer:
        """Ensure singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize the model server with lazy loading."""
        if NLPModelServer._initialized:
            return

        self.settings = get_settings()
        self.config = load_config()

        # Lazy-loaded components
        self._text_cleaner: IndonesianTextCleaner | None = None
        self._sentiment_model: IndoBERTSentimentClassifier | None = None
        self._topic_model: UEIPTopicModel | None = None

        # Model tracking
        self._sentiment_model_version: str | None = None
        self._topic_model_version: str | None = None
        self._device: str | None = None

        # Processing metrics
        self._texts_processed_today: int = 0
        self._last_reset_date: datetime = datetime.now(timezone.utc)
        self._total_inference_time_ms: int = 0
        self._total_batches: int = 0

        # MLflow client
        self._mlflow_client: MlflowClient | None = None
        if self.settings.mlflow_tracking_uri:
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            self._mlflow_client = MlflowClient()

        NLPModelServer._initialized = True

        LOGGER.info(
            "model server initialized",
            source="model_server",
            mlflow_uri=self.settings.mlflow_tracking_uri,
        )

    def _reset_daily_counters(self) -> None:
        """Reset daily counters if date changed."""
        current_date = datetime.now(timezone.utc).date()
        if current_date != self._last_reset_date.date():
            self._texts_processed_today = 0
            self._last_reset_date = datetime.now(timezone.utc)

    def _load_text_cleaner(self) -> IndonesianTextCleaner:
        """Lazy load text cleaner."""
        if self._text_cleaner is None:
            self._text_cleaner = IndonesianTextCleaner()
            LOGGER.info(
                "text cleaner loaded",
                source="model_server",
            )
        return self._text_cleaner

    def _load_sentiment_model(self) -> IndoBERTSentimentClassifier:
        """Lazy load sentiment model from MLflow Production stage."""
        if self._sentiment_model is None:
            try:
                # Try to load from MLflow Model Registry (Production stage)
                model_name = "ueip-sentiment-indobert"

                # Search for Production stage model
                if self._mlflow_client:
                    versions = self._mlflow_client.search_model_versions(
                        f"name='{model_name}'"
                    )
                    prod_versions = [
                        v for v in versions if v.current_stage == "Production"
                    ]

                    if prod_versions:
                        # Use latest Production version
                        latest = max(prod_versions, key=lambda v: int(v.version))
                        model_uri = f"models:/{model_name}/{latest.version}"
                        self._sentiment_model_version = latest.version

                        LOGGER.info(
                            "loading sentiment model from MLflow",
                            source="model_server",
                            model_version=latest.version,
                            stage="Production",
                        )

                        self._sentiment_model = IndoBERTSentimentClassifier(
                            model_path=model_uri
                        )
                    else:
                        LOGGER.warning(
                            "no Production model found, using local model",
                            source="model_server",
                        )
                        # Fall back to local model
                        local_path = "data/models/sentiment/best_model"
                        if os.path.exists(local_path):
                            self._sentiment_model = IndoBERTSentimentClassifier(
                                model_path=local_path
                            )
                            self._sentiment_model_version = "local"
                        else:
                            # Fall back to base model
                            self._sentiment_model = IndoBERTSentimentClassifier()
                            self._sentiment_model_version = "base"
                else:
                    # No MLflow, use local model
                    local_path = "data/models/sentiment/best_model"
                    if os.path.exists(local_path):
                        self._sentiment_model = IndoBERTSentimentClassifier(
                            model_path=local_path
                        )
                        self._sentiment_model_version = "local"
                    else:
                        self._sentiment_model = IndoBERTSentimentClassifier()
                        self._sentiment_model_version = "base"

                self._device = str(self._sentiment_model.device)

                LOGGER.info(
                    "sentiment model loaded",
                    source="model_server",
                    version=self._sentiment_model_version,
                    device=self._device,
                )

            except Exception as e:
                LOGGER.exception(
                    "failed to load sentiment model",
                    source="model_server",
                    error=str(e),
                )
                raise

        return self._sentiment_model

    def _load_topic_model(self) -> UEIPTopicModel:
        """Lazy load topic model from disk."""
        if self._topic_model is None:
            try:
                model_path = "data/models/topic_model/bertopic_model"

                if os.path.exists(model_path):
                    self._topic_model = UEIPTopicModel(model_path=model_path)
                    self._topic_model_version = "loaded"
                    LOGGER.info(
                        "topic model loaded from disk",
                        source="model_server",
                        model_path=model_path,
                    )
                else:
                    # Initialize new model (will need to be fitted)
                    self._topic_model = UEIPTopicModel(nr_topics=20)
                    self._topic_model_version = "uninitialized"
                    LOGGER.warning(
                        "topic model not found, initialized new model",
                        source="model_server",
                        model_path=model_path,
                    )

            except Exception as e:
                LOGGER.exception(
                    "failed to load topic model",
                    source="model_server",
                    error=str(e),
                )
                raise

        return self._topic_model

    def process_texts_batch(
        self,
        texts: list[str],
        source_ids: list[str],
        source_type: str = "tweet",
    ) -> BatchNLPResult:
        """Process a batch of texts through cleaning, sentiment, and topic modeling.

        Args:
            texts: List of raw texts to process.
            source_ids: List of source IDs matching the texts.
            source_type: Type of source (tweet, news, etc.).

        Returns:
            BatchNLPResult with sentiment and topic results.
        """
        self._reset_daily_counters()

        if len(texts) != len(source_ids):
            raise ValueError("texts and source_ids must have the same length")

        start_time = time.time()

        # Load models
        cleaner = self._load_text_cleaner()
        sentiment_model = self._load_sentiment_model()
        topic_model = self._load_topic_model()

        # Step 1: Clean texts
        clean_start = time.time()
        cleaned_texts = cleaner.clean_batch(texts)
        clean_time_ms = int((time.time() - clean_start) * 1000)

        # Step 2: Sentiment analysis
        sentiment_start = time.time()
        sentiment_results = sentiment_model.predict_with_metadata(
            cleaned_texts,
            source_ids,
        )
        sentiment_time_ms = int((time.time() - sentiment_start) * 1000)

        # Step 3: Topic modeling
        topic_start = time.time()
        topic_ids, probabilities = topic_model.transform(cleaned_texts)
        topic_time_ms = int((time.time() - topic_start) * 1000)

        # Build topic assignments
        topic_assignments = []
        for i, (tid, prob) in enumerate(zip(topic_ids, probabilities)):
            topic_assignments.append({
                "source_id": source_ids[i],
                "topic_id": tid,
                "topic_label": topic_model.get_topic_label(tid),
                "probability": prob,
                "keywords": topic_model.model.get_topic(tid)[:5] if tid != -1 else [],
            })

        # Update metrics
        total_time_ms = int((time.time() - start_time) * 1000)
        self._texts_processed_today += len(texts)
        self._total_inference_time_ms += total_time_ms
        self._total_batches += 1

        # Build summary
        processing_summary = {
            "batch_size": len(texts),
            "total_time_ms": total_time_ms,
            "cleaning_time_ms": clean_time_ms,
            "sentiment_time_ms": sentiment_time_ms,
            "topic_time_ms": topic_time_ms,
            "avg_time_per_text_ms": total_time_ms // len(texts) if texts else 0,
            "source_type": source_type,
            "sentiment_model_version": self._sentiment_model_version,
            "topic_model_version": self._topic_model_version,
        }

        LOGGER.info(
            "batch processing completed",
            source="model_server",
            batch_size=len(texts),
            total_time_ms=total_time_ms,
        )

        return BatchNLPResult(
            sentiment_results=sentiment_results,
            topic_assignments=topic_assignments,
            processing_summary=processing_summary,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Get information about loaded models.

        Returns:
            Dictionary with model information.
        """
        self._reset_daily_counters()

        # Calculate average inference time
        avg_inference_time_ms = 0
        if self._total_batches > 0:
            avg_inference_time_ms = (
                self._total_inference_time_ms // self._total_batches
            )

        return {
            "sentiment_model_version": self._sentiment_model_version or "not_loaded",
            "topic_model_version": self._topic_model_version or "not_loaded",
            "device": self._device or "unknown",
            "avg_inference_time_ms": avg_inference_time_ms,
            "texts_processed_today": self._texts_processed_today,
            "total_batches_processed": self._total_batches,
            "server_status": "healthy",
        }

    def health_check(self) -> dict[str, Any]:
        """Perform a health check on the model server.

        Returns:
            Dictionary with health status.
        """
        status = {
            "status": "healthy",
            "checks": {},
        }

        # Check text cleaner
        try:
            cleaner = self._load_text_cleaner()
            test_cleaned = cleaner.clean("Test tweet #test @user")
            status["checks"]["text_cleaner"] = "ok"
        except Exception as e:
            status["checks"]["text_cleaner"] = f"error: {str(e)}"
            status["status"] = "degraded"

        # Check sentiment model
        try:
            sentiment_model = self._load_sentiment_model()
            test_pred = sentiment_model.predict_single("Test tweet")
            status["checks"]["sentiment_model"] = "ok"
        except Exception as e:
            status["checks"]["sentiment_model"] = f"error: {str(e)}"
            status["status"] = "degraded"

        # Check topic model
        try:
            topic_model = self._load_topic_model()
            status["checks"]["topic_model"] = "ok"
        except Exception as e:
            status["checks"]["topic_model"] = f"error: {str(e)}"
            status["status"] = "degraded"

        return status

    def reload_models(self) -> None:
        """Force reload of all models."""
        LOGGER.info(
            "reloading models",
            source="model_server",
        )

        self._sentiment_model = None
        self._topic_model = None
        self._text_cleaner = None

        # Reload
        self._load_text_cleaner()
        self._load_sentiment_model()
        self._load_topic_model()

        LOGGER.info(
            "models reloaded successfully",
            source="model_server",
        )

    def update_topic_model(self, new_texts: list[str]) -> None:
        """Update topic model incrementally with new texts.

        Args:
            new_texts: List of new texts to add.
        """
        topic_model = self._load_topic_model()
        topic_model.update_model_incrementally(new_texts)

        LOGGER.info(
            "topic model updated incrementally",
            source="model_server",
            new_texts=len(new_texts),
        )


# Singleton accessor function
def get_model_server() -> NLPModelServer:
    """Get the singleton NLPModelServer instance.

    Returns:
        NLPModelServer instance.
    """
    return NLPModelServer()

"""Async Kafka producer for UEIP with retry logic and metrics.

This module provides a singleton-pattern Kafka producer using aiokafka,
with automatic JSON serialization, retry logic, and Prometheus metrics.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from functools import lru_cache
from typing import Any

from aiokafka import AIOKafkaProducer
from aiokafka.errors import KafkaError
from prometheus_client import Counter
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

KAFKA_MESSAGES_SENT = Counter(
    "ueip_kafka_messages_sent_total",
    "Total Kafka messages sent",
    ["topic", "status"],
)
KAFKA_SEND_ERRORS = Counter(
    "ueip_kafka_send_errors_total",
    "Total Kafka send errors",
    ["topic"],
)


class DateTimeEncoder(json.JSONEncoder):
    """Custom JSON encoder for datetime objects."""

    def default(self, obj: object) -> str:
        """Serialize datetime to ISO 8601 format."""
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


class KafkaProducerManager:
    """Singleton async Kafka producer manager for UEIP.

    This class manages a single AIOKafkaProducer instance with:
    - Automatic JSON serialization with datetime handling
    - Retry logic with exponential backoff (max 3 retries)
    - Prometheus metrics for monitoring
    - Structured logging for all operations

    Example:
        >>> producer = get_kafka_producer()
        >>> await producer.start()
        >>> await producer.send_message("topic", "key", {"data": "value"})
        >>> await producer.close()
    """

    _instance: KafkaProducerManager | None = None
    _lock: asyncio.Lock = asyncio.Lock()

    def __new__(cls) -> KafkaProducerManager:
        """Create or return singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """Initialize the producer manager if not already initialized."""
        if self._initialized:
            return

        self.settings = get_settings()
        self._producer: AIOKafkaProducer | None = None
        self._initialized = True

    async def start(self) -> None:
        """Initialize and start the Kafka producer."""
        if self._producer is not None:
            return

        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(
                v, cls=DateTimeEncoder
            ).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            compression_type="gzip",
            acks="all",
            retries=3,
            retry_backoff_ms=1000,
            max_batch_size=16384,
            linger_ms=100,
        )
        await self._producer.start()
        LOGGER.info(
            "kafka producer started",
            source="kafka_producer",
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
        )

    async def stop(self) -> None:
        """Stop and close the Kafka producer."""
        if self._producer is None:
            return

        await self._producer.stop()
        self._producer = None
        LOGGER.info(
            "kafka producer stopped",
            source="kafka_producer",
            status="closed",
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(KafkaError),
        reraise=True,
    )
    async def send_message(
        self,
        topic: str,
        key: str,
        value: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        """Send a message to a Kafka topic.

        Args:
            topic: The target Kafka topic.
            key: The message key for partitioning.
            value: The message payload as a dictionary.
            headers: Optional message headers.

        Raises:
            KafkaError: If sending fails after all retries.
        """
        if self._producer is None:
            await self.start()

        kafka_headers = [
            (k, v.encode("utf-8")) for k, v in (headers or {}).items()
        ]

        message_size = len(json.dumps(value, cls=DateTimeEncoder))

        try:
            await self._producer.send_and_wait(
                topic=topic,
                key=key,
                value=value,
                headers=kafka_headers,
            )
            KAFKA_MESSAGES_SENT.labels(topic=topic, status="success").inc()
            LOGGER.info(
                "message sent to kafka",
                source="kafka_producer",
                topic=topic,
                key=key,
                message_size_bytes=message_size,
                status="success",
            )
        except KafkaError as e:
            KAFKA_MESSAGES_SENT.labels(topic=topic, status="failed").inc()
            KAFKA_SEND_ERRORS.labels(topic=topic).inc()
            LOGGER.exception(
                "failed to send message to kafka",
                source="kafka_producer",
                topic=topic,
                key=key,
                error=str(e),
                status="failed",
            )
            raise

    async def flush(self) -> None:
        """Flush all pending messages to the broker."""
        if self._producer is not None:
            await self._producer.flush()
            LOGGER.info(
                "kafka producer flushed",
                source="kafka_producer",
                status="flushed",
            )

    async def close(self) -> None:
        """Alias for stop() - close the producer."""
        await self.stop()


@lru_cache(maxsize=1)
def get_kafka_producer() -> KafkaProducerManager:
    """Get the singleton KafkaProducerManager instance.

    Returns:
        The singleton KafkaProducerManager instance.
    """
    return KafkaProducerManager()

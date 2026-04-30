"""Abstract base class for Kafka consumers with dead letter queue support.

This module provides a robust base consumer with:
- Manual commit after successful processing
- Dead letter queue (DLQ) for failed messages
- Backpressure handling via message queue size limits
- Prometheus metrics for monitoring
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from datetime import datetime
from time import perf_counter
from typing import Any

from aiokafka import AIOKafkaConsumer, ConsumerRecord, TopicPartition
from aiokafka.errors import KafkaError
from prometheus_client import Counter, Histogram

from src.ingestion.kafka_producer import get_kafka_producer
from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

KAFKA_MESSAGES_CONSUMED = Counter(
    "ueip_kafka_messages_consumed_total",
    "Total Kafka messages consumed",
    ["topic", "consumer_group"],
)
KAFKA_PROCESSING_DURATION = Histogram(
    "ueip_kafka_processing_duration_seconds",
    "Message processing duration in seconds",
    ["topic"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)


class KafkaConsumerBase(ABC):
    """Abstract base class for robust Kafka consumers.

    This base class provides:
    - Async message consumption with manual commit
    - Automatic retry with exponential backoff (3 attempts)
    - Dead letter queue (DLQ) routing for persistent failures
    - Backpressure handling (pause when queue > 1000 messages)
    - Structured logging and Prometheus metrics

    Subclasses must implement `process_message()`.

    Example:
        >>> class MyConsumer(KafkaConsumerBase):
        ...     async def process_message(self, message: dict) -> None:
        ...         # Process the message
        ...         pass
        ...
        >>> consumer = MyConsumer("topic", "group")
        >>> await consumer.start()
        >>> await consumer.run()
    """

    def __init__(
        self,
        topic: str,
        consumer_group: str,
        max_retries: int = 3,
        max_queue_size: int = 1000,
    ) -> None:
        """Initialize the consumer.

        Args:
            topic: The Kafka topic to consume from.
            consumer_group: The consumer group ID.
            max_retries: Maximum retry attempts before DLQ.
            max_queue_size: Maximum message queue size for backpressure.
        """
        self.topic = topic
        self.consumer_group = consumer_group
        self.max_retries = max_retries
        self.max_queue_size = max_queue_size
        self.settings = get_settings()
        self._consumer: AIOKafkaConsumer | None = None
        self._running = False
        self._message_queue: asyncio.Queue[ConsumerRecord] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._dlq_topic = f"{topic}.dlq"

    async def start(self) -> None:
        """Initialize and start the Kafka consumer."""
        self._consumer = AIOKafkaConsumer(
            self.topic,
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            group_id=self.consumer_group,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
            max_poll_records=100,
            session_timeout_ms=30000,
            heartbeat_interval_ms=10000,
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            key_deserializer=lambda k: k.decode("utf-8") if k else None,
        )
        await self._consumer.start()
        self._running = True
        LOGGER.info(
            "kafka consumer started",
            source="kafka_consumer",
            topic=self.topic,
            consumer_group=self.consumer_group,
        )

    async def stop(self) -> None:
        """Stop the consumer gracefully."""
        self._running = False
        if self._consumer is not None:
            await self._consumer.stop()
        LOGGER.info(
            "kafka consumer stopped",
            source="kafka_consumer",
            topic=self.topic,
            consumer_group=self.consumer_group,
        )

    async def run(self) -> None:
        """Main consumer loop.

        Continuously polls for messages and processes them.
        Handles backpressure by checking queue size before fetching.
        """
        if self._consumer is None:
            await self.start()

        # Start processing task
        processing_task = asyncio.create_task(self._process_queue())

        try:
            while self._running:
                # Check for backpressure
                if self._message_queue.qsize() >= self.max_queue_size:
                    LOGGER.warning(
                        "backpressure triggered: pausing consumer",
                        source="kafka_consumer",
                        topic=self.topic,
                        queue_size=self._message_queue.qsize(),
                    )
                    await asyncio.sleep(1)
                    continue

                # Poll for messages
                try:
                    result = await asyncio.wait_for(
                        self._consumer.getone(),
                        timeout=1.0,
                    )
                    await self._message_queue.put(result)
                    KAFKA_MESSAGES_CONSUMED.labels(
                        topic=self.topic,
                        consumer_group=self.consumer_group,
                    ).inc()
                except asyncio.TimeoutError:
                    continue

        except asyncio.CancelledError:
            LOGGER.info(
                "consumer loop cancelled",
                source="kafka_consumer",
                topic=self.topic,
            )
        finally:
            processing_task.cancel()
            try:
                await processing_task
            except asyncio.CancelledError:
                pass

    async def _process_queue(self) -> None:
        """Process messages from the internal queue."""
        while self._running:
            try:
                record: ConsumerRecord = await asyncio.wait_for(
                    self._message_queue.get(),
                    timeout=1.0,
                )
                await self._process_with_retry(record)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _process_with_retry(self, record: ConsumerRecord) -> None:
        """Process a message with retry logic.

        Args:
            record: The Kafka ConsumerRecord to process.
        """
        started_at = perf_counter()
        message: dict[str, Any] = {
            "key": record.key,
            "value": record.value,
            "topic": record.topic,
            "partition": record.partition,
            "offset": record.offset,
            "timestamp": datetime.fromtimestamp(
                record.timestamp / 1000
            ).isoformat(),
        }

        for attempt in range(self.max_retries):
            try:
                await self.process_message(message)
                # Commit offset after successful processing
                await self._consumer.commit()
                duration = perf_counter() - started_at
                KAFKA_PROCESSING_DURATION.labels(topic=self.topic).observe(duration)
                LOGGER.info(
                    "message processed successfully",
                    source="kafka_consumer",
                    topic=self.topic,
                    partition=record.partition,
                    offset=record.offset,
                    attempt=attempt + 1,
                    duration_ms=int(duration * 1000),
                )
                return
            except Exception as e:
                LOGGER.warning(
                    "message processing failed, retrying",
                    source="kafka_consumer",
                    topic=self.topic,
                    partition=record.partition,
                    offset=record.offset,
                    attempt=attempt + 1,
                    error=str(e),
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff

        # All retries failed - send to DLQ
        await self._send_to_dlq(record, message)
        # Commit offset even for DLQ messages to avoid reprocessing
        await self._consumer.commit()

    async def _send_to_dlq(
        self,
        record: ConsumerRecord,
        message: dict[str, Any],
    ) -> None:
        """Send a failed message to the dead letter queue.

        Args:
            record: The original ConsumerRecord.
            message: The message content.
        """
        dlq_message = {
            "original_message": message,
            "original_topic": record.topic,
            "original_partition": record.partition,
            "original_offset": record.offset,
            "error_timestamp": datetime.now().isoformat(),
            "retry_count": self.max_retries,
        }

        try:
            producer = get_kafka_producer()
            await producer.send_message(
                topic=self._dlq_topic,
                key=record.key or str(record.offset),
                value=dlq_message,
                headers={"source": "kafka_consumer_dlq"},
            )
            LOGGER.error(
                "message sent to DLQ after max retries",
                source="kafka_consumer",
                topic=self.topic,
                dlq_topic=self._dlq_topic,
                partition=record.partition,
                offset=record.offset,
                retry_count=self.max_retries,
            )
        except Exception as e:
            LOGGER.exception(
                "failed to send message to DLQ",
                source="kafka_consumer",
                topic=self.topic,
                error=str(e),
            )

    @abstractmethod
    async def process_message(self, message: dict[str, Any]) -> None:
        """Process a single Kafka message.

        Subclasses must implement this method.

        Args:
            message: The deserialized message as a dictionary.

        Raises:
            Exception: If processing fails and should be retried/DLQed.
        """
        raise NotImplementedError("Subclasses must implement process_message()")

    async def pause(self) -> None:
        """Pause the consumer (backpressure handling)."""
        if self._consumer is not None:
            partitions = self._consumer.assignment()
            for partition in partitions:
                self._consumer.pause(partition)
            LOGGER.info(
                "consumer paused",
                source="kafka_consumer",
                topic=self.topic,
            )

    async def resume(self) -> None:
        """Resume the consumer after pausing."""
        if self._consumer is not None:
            partitions = self._consumer.assignment()
            for partition in partitions:
                self._consumer.resume(partition)
            LOGGER.info(
                "consumer resumed",
                source="kafka_consumer",
                topic=self.topic,
            )

"""Twitter data collector for UEIP using Twitter API v2.

This module provides real-time tweet collection for Jakarta using:
- Twitter API v2 filtered streaming for live tweets
- Recent search for historical backfill
- Automatic language detection and keyword matching
- Kafka publishing and database persistence
"""

from __future__ import annotations

import asyncio
import hashlib
import signal
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from time import perf_counter
from typing import Any

import tweepy
from langdetect import detect, LangDetectException
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tweepy.errors import TooManyRequests, TweepyException

from src.database.connection import get_database_manager
from src.database.models import RawTweet
from src.ingestion.kafka_producer import get_kafka_producer
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Jakarta bounding box: -6.9, 106.5, -5.9, 107.2
JAKARTA_GEO_BOUNDS = {
    "west": 106.5,
    "south": -6.9,
    "east": 107.2,
    "north": -5.9,
}


class TwitterStreamRule:
    """Builder for Twitter API v2 filtered stream rules.

    Constructs filter rules combining keywords, language filters,
    and retweet exclusion for optimal Jakarta-focused tweet collection.
    """

    @staticmethod
    def build_rules(
        keywords: list[str],
        languages: list[str] | None = None,
    ) -> list[tweepy.StreamRule]:
        """Build stream rules from keywords and languages.

        Args:
            keywords: List of keywords to match.
            languages: List of language codes (default: ["id", "en"]).

        Returns:
            List of tweepy StreamRule objects.
        """
        if languages is None:
            languages = ["id", "en"]

        rules = []

        # Combine keywords with OR operator
        keyword_query = " OR ".join([f'"{kw}"' for kw in keywords])
        keyword_rule = f"({keyword_query}) -is:retweet"

        # Add language filters
        lang_filter = " OR ".join([f"lang:{lang}" for lang in languages])
        full_query = f"({keyword_rule}) ({lang_filter})"

        rules.append(tweepy.StreamRule(full_query))

        LOGGER.info(
            "built stream rules",
            source="twitter_collector",
            query_length=len(full_query),
            keyword_count=len(keywords),
        )

        return rules


class TwitterCollector:
    """Twitter API v2 collector for Jakarta social media data.

    This collector provides:
    - Real-time filtered streaming for live tweets
    - Historical backfill using recent search
    - Automatic language detection
    - Keyword matching against configured terms
    - Kafka publishing and database persistence
    - Graceful shutdown handling
    - Rate limit compliance with exponential backoff
    """

    def __init__(self) -> None:
        """Initialize the Twitter collector with API client and dependencies."""
        self.settings = get_settings()
        self.config = load_config()
        self.twitter_config = self.config["data_sources"]["twitter"]

        # Initialize Tweepy AsyncStreamingClient
        self.client = tweepy.AsyncStreamingClient(
            bearer_token=self.settings.twitter_bearer_token,
            wait_on_rate_limit=True,
        )

        # Initialize Kafka producer
        self.kafka_producer = get_kafka_producer()

        # Initialize database manager
        self.db_manager = get_database_manager()

        # Keywords for matching
        self.keywords = self.twitter_config["keywords"]
        self.languages = self.twitter_config["languages"]

        # Stream state
        self._running = False
        self._shutdown_event = asyncio.Event()

        LOGGER.info(
            "twitter collector initialized",
            source="twitter_collector",
            keywords=self.keywords,
            languages=self.languages,
        )

    async def start_stream(self) -> None:
        """Start the filtered stream with configured rules.

        Sets up stream rules for Jakarta-focused tweet collection and
        begins async streaming.
        """
        # Clear existing rules
        existing_rules = await self.client.get_rules()
        if existing_rules.data:
            rule_ids = [rule.id for rule in existing_rules.data]
            await self.client.delete_rules(rule_ids)
            LOGGER.info(
                "cleared existing stream rules",
                source="twitter_collector",
                count=len(rule_ids),
            )

        # Add new rules
        rules = TwitterStreamRule.build_rules(self.keywords, self.languages)
        await self.client.add_rules(rules)

        LOGGER.info(
            "added stream rules",
            source="twitter_collector",
            rule_count=len(rules),
        )

        # Start streaming with custom handler
        self._running = True
        self.client.on_tweet = self._on_tweet_handler
        self.client.on_error = self._on_error_handler

        # Run stream in background
        asyncio.create_task(self._run_stream())

        LOGGER.info(
            "twitter stream started",
            source="twitter_collector",
            status="streaming",
        )

    async def _run_stream(self) -> None:
        """Run the streaming connection."""
        try:
            await self.client.filter(
                expansions=["author_id", "geo.place_id"],
                tweet_fields=[
                    "created_at",
                    "public_metrics",
                    "geo",
                    "entities",
                    "lang",
                ],
                user_fields=["location"],
                place_fields=["geo"],
            )
        except Exception as e:
            LOGGER.exception(
                "stream error occurred",
                source="twitter_collector",
                error=str(e),
            )
            if self._running:
                # Retry after delay
                await asyncio.sleep(10)
                asyncio.create_task(self._run_stream())

    async def _on_tweet_handler(self, tweet: tweepy.Tweet) -> None:
        """Handle incoming tweet from stream.

        Args:
            tweet: The Tweepy Tweet object.
        """
        await self.on_tweet(tweet)

    async def _on_error_handler(self, status_code: int) -> None:
        """Handle stream errors.

        Args:
            status_code: The HTTP status code.
        """
        LOGGER.error(
            "stream error",
            source="twitter_collector",
            status_code=status_code,
        )
        if status_code == 429:
            # Rate limit - wait and retry
            await asyncio.sleep(60)

    async def on_tweet(self, tweet: tweepy.Tweet) -> None:
        """Process a single incoming tweet.

        Extracts all fields, detects language, matches keywords,
        publishes to Kafka, and saves to database.

        Args:
            tweet: The Tweepy Tweet object.
        """
        started_at = perf_counter()

        try:
            # Extract fields
            tweet_id = str(tweet.id)
            text = tweet.text
            author_id = str(tweet.author_id) if tweet.author_id else None
            created_at = tweet.created_at

            # Extract metrics
            public_metrics = tweet.public_metrics or {}
            retweet_count = public_metrics.get("retweet_count", 0)
            like_count = public_metrics.get("like_count", 0)
            reply_count = public_metrics.get("reply_count", 0)

            # Extract geo coordinates
            lat, lon = None, None
            if tweet.geo and tweet.geo.get("coordinates"):
                coords = tweet.geo["coordinates"]
                lon, lat = coords.get("longitude"), coords.get("latitude")

            # Detect language
            language = tweet.lang
            if not language and text:
                try:
                    language = detect(text)
                except LangDetectException:
                    language = None

            # Match keywords
            text_lower = text.lower() if text else ""
            keywords_matched = [
                kw for kw in self.keywords if kw.lower() in text_lower
            ]

            # Prepare raw JSON
            raw_json = {
                "id": tweet_id,
                "text": text,
                "author_id": author_id,
                "created_at": created_at.isoformat() if created_at else None,
                "public_metrics": public_metrics,
                "geo": tweet.geo,
                "entities": tweet.entities,
                "lang": language,
            }

            # Prepare database record
            collected_at = datetime.now(timezone.utc)

            # Send to Kafka
            kafka_message = {
                "tweet_id": tweet_id,
                "text": text,
                "author_id": author_id,
                "created_at": created_at.isoformat() if created_at else None,
                "language": language,
                "retweet_count": retweet_count,
                "like_count": like_count,
                "reply_count": reply_count,
                "collected_at": collected_at.isoformat(),
                "keywords_matched": keywords_matched,
                "lat": float(lat) if lat else None,
                "lon": float(lon) if lon else None,
            }

            await self.kafka_producer.send_message(
                topic=self.settings.kafka_topic_tweets,
                key=tweet_id,
                value=kafka_message,
            )

            # Save to database
            async with self.db_manager.get_db_session() as session:
                db_record = RawTweet(
                    tweet_id=tweet_id,
                    text=text,
                    author_id=author_id,
                    author_location=None,  # Would need user lookup
                    lat=Decimal(str(lat)) if lat else None,
                    lon=Decimal(str(lon)) if lon else None,
                    language=language,
                    retweet_count=retweet_count,
                    like_count=like_count,
                    reply_count=reply_count,
                    collected_at=collected_at,
                    created_at=created_at or collected_at,
                    keywords_matched=keywords_matched,
                    raw_json=raw_json,
                )
                session.add(db_record)

            duration = perf_counter() - started_at
            LOGGER.info(
                "tweet processed",
                source="twitter_collector",
                tweet_id=tweet_id,
                keywords_matched=keywords_matched,
                language=language,
                duration_ms=int(duration * 1000),
            )

        except Exception as e:
            LOGGER.exception(
                "failed to process tweet",
                source="twitter_collector",
                tweet_id=str(tweet.id) if tweet else None,
                error=str(e),
            )

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type(TooManyRequests),
        reraise=True,
    )
    async def collect_historical(self, hours_back: int = 7) -> int:
        """Collect historical tweets using recent search.

        Args:
            hours_back: Number of hours to look back (max 168 / 7 days).

        Returns:
            Number of tweets collected.
        """
        started_at = perf_counter()
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(hours=hours_back)

        # Build query
        keyword_query = " OR ".join([f'"{kw}"' for kw in self.keywords])
        query = f"({keyword_query}) -is:retweet place_country:ID"

        client = tweepy.Client(
            bearer_token=self.settings.twitter_bearer_token,
            wait_on_rate_limit=True,
        )

        collected_count = 0
        next_token = None

        try:
            while True:
                response = client.search_recent_tweets(
                    query=query,
                    start_time=start_time,
                    end_time=end_time,
                    max_results=100,
                    tweet_fields=[
                        "created_at",
                        "public_metrics",
                        "geo",
                        "entities",
                        "lang",
                    ],
                    user_fields=["location"],
                    expansions=["author_id", "geo.place_id"],
                    next_token=next_token,
                )

                if not response.data:
                    break

                for tweet in response.data:
                    # Convert to tweepy.Tweet format
                    tweet_obj = tweepy.Tweet(tweet)
                    await self.on_tweet(tweet_obj)
                    collected_count += 1

                # Check for pagination
                next_token = response.meta.get("next_token") if response.meta else None
                if not next_token:
                    break

                # Rate limit handling
                await asyncio.sleep(1)

        except TooManyRequests:
            LOGGER.warning(
                "rate limit hit, will retry",
                source="twitter_collector",
            )
            raise
        except TweepyException as e:
            LOGGER.exception(
                "twitter API error during historical collection",
                source="twitter_collector",
                error=str(e),
            )
            raise

        duration = perf_counter() - started_at
        LOGGER.info(
            "historical collection completed",
            source="twitter_collector",
            collected_count=collected_count,
            hours_back=hours_back,
            duration_ms=int(duration * 1000),
        )

        return collected_count

    async def graceful_shutdown(self) -> None:
        """Perform graceful shutdown of the collector."""
        LOGGER.info(
            "initiating graceful shutdown",
            source="twitter_collector",
        )
        self._running = False
        self._shutdown_event.set()

        # Close stream
        await self.client.session.close()

        # Close producer
        await self.kafka_producer.close()

        LOGGER.info(
            "graceful shutdown completed",
            source="twitter_collector",
            status="closed",
        )

    def setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        loop = asyncio.get_event_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(
                sig,
                lambda: asyncio.create_task(self.graceful_shutdown()),
            )

    async def run(self) -> None:
        """Main entry point to start the collector."""
        self.setup_signal_handlers()
        await self.kafka_producer.start()
        await self.start_stream()

        # Wait for shutdown
        await self._shutdown_event.wait()


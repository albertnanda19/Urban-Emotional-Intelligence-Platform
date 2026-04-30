"""News data collector for UEIP using NewsAPI and RSS feeds.

This module provides news article collection:
- NewsAPI for Jakarta-related articles
- RSS feeds from major Indonesian news sources
- Rule-based categorization
- TF-IDF keyword extraction
- Deduplication by URL MD5
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import Any

import feedparser
import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.database.connection import get_database_manager
from src.database.models import NewsArticle
from src.ingestion.kafka_producer import get_kafka_producer
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Indonesian news RSS feeds
RSS_FEEDS = {
    "kompas": "https://www.kompas.com/rss/read/regional/jabodetabek",
    "detik": "https://rss.detik.com/indeks/jabodetabek",
    "tribun": "https://www.tribunnews.com/rss/metropolitan",
    "tempo": "https://www.tempo.co/rss/metro",
    "cnn": "https://www.cnnindonesia.com/rss/metro.xml",
}

# Category keywords for rule-based classification
CATEGORY_KEYWORDS = {
    "transportation": ["macet", "lalu lintas", "krl", "transjakarta", "commuter", "bus", "jalan", "tol"],
    "weather": ["cuaca", "hujan", "banjir", "panas", "kekeringan", "angin", "badai"],
    "economy": ["ekonomi", "bisnis", "inflasi", "harga", "rupiah", "saham", "investasi"],
    "politics": ["politik", "pemilu", "pemerintah", "dpr", "presiden", "gubernur"],
    "crime": ["kejahatan", "polisi", "korupsi", "pencurian", "pembunuhan", "narkoba", "kriminal"],
    "social": ["sosial", "masyarakat", "warga", "demo", "protes", "kerusuhan"],
    "health": ["kesehatan", "covid", "vaksin", "rumah sakit", "dokter", "penyakit"],
}


class NewsCollector:
    """News data collector using NewsAPI and RSS feeds.

    This collector provides:
    - NewsAPI integration for Jakarta-related articles
    - RSS feed parsing from major Indonesian news sources
    - Rule-based article categorization
    - TF-IDF keyword extraction
    - Deduplication by URL MD5
    - 30-minute NewsAPI / 15-minute RSS collection intervals
    """

    def __init__(self) -> None:
        """Initialize the news collector with API client and dependencies."""
        self.settings = get_settings()
        self.config = load_config()

        # Initialize HTTP client
        self.client = httpx.AsyncClient(
            base_url="https://newsapi.org/v2",
            timeout=30.0,
        )

        # Initialize Kafka producer
        self.kafka_producer = get_kafka_producer()

        # Initialize database manager
        self.db_manager = get_database_manager()

        # Scheduler for periodic collection
        self.scheduler = AsyncIOScheduler()

        # Track last collection time for NewsAPI
        self._last_newsapi_collection: datetime | None = None

        LOGGER.info(
            "news collector initialized",
            source="news_collector",
            rss_feeds=list(RSS_FEEDS.keys()),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_from_newsapi(self) -> list[NewsArticle]:
        """Collect news articles from NewsAPI.

        Returns:
            List of NewsArticle objects.
        """
        started_at = perf_counter()
        articles: list[NewsArticle] = []

        # Calculate lookback window
        if self._last_newsapi_collection:
            from_date = self._last_newsapi_collection.isoformat()
        else:
            from_date = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()

        page = 1
        max_pages = 5  # Limit to prevent excessive API calls

        try:
            while page <= max_pages:
                response = await self.client.get(
                    "/everything",
                    params={
                        "q": "jakarta OR dki OR jabodetabek",
                        "language": "id,en",
                        "sortBy": "publishedAt",
                        "from": from_date,
                        "page": page,
                        "pageSize": 100,
                        "apiKey": self.settings.newsapi_key,
                    },
                )
                response.raise_for_status()
                data = response.json()

                results = data.get("articles", [])
                if not results:
                    break

                for article_data in results:
                    article = self._parse_newsapi_article(article_data)
                    if article:
                        articles.append(article)

                # Check for more pages
                total_results = data.get("totalResults", 0)
                if len(articles) >= total_results or len(results) < 100:
                    break

                page += 1
                await asyncio.sleep(0.5)  # Rate limiting

            # Deduplicate and store
            articles = await self._deduplicate_and_store(articles)

            self._last_newsapi_collection = datetime.now(timezone.utc)

            duration = perf_counter() - started_at
            LOGGER.info(
                "newsapi collection completed",
                source="news_collector",
                article_count=len(articles),
                duration_ms=int(duration * 1000),
            )

            return articles

        except Exception as e:
            LOGGER.exception(
                "newsapi collection failed",
                source="news_collector",
                error=str(e),
            )
            raise

    def _parse_newsapi_article(self, data: dict[str, Any]) -> NewsArticle | None:
        """Parse a NewsAPI article into a NewsArticle.

        Args:
            data: Article data from NewsAPI.

        Returns:
            NewsArticle object or None if invalid.
        """
        try:
            url = data.get("url", "")
            if not url:
                return None

            article_id = hashlib.md5(url.encode()).hexdigest()
            title = data.get("title", "")
            content = data.get("content", "") or data.get("description", "")

            # Parse published date
            published_at_str = data.get("publishedAt", "")
            try:
                published_at = datetime.fromisoformat(
                    published_at_str.replace("Z", "+00:00")
                )
            except (ValueError, AttributeError):
                published_at = datetime.now(timezone.utc)

            # Categorize and extract keywords
            category = self._categorize_article(title, content)
            keywords = self._extract_keywords(f"{title} {content}")

            return NewsArticle(
                article_id=article_id,
                title=title,
                description=data.get("description", ""),
                content=content,
                url=url,
                source_name=data.get("source", {}).get("name", ""),
                source_domain=self._extract_domain(url),
                author=data.get("author"),
                published_at=published_at,
                collected_at=datetime.now(timezone.utc),
                category=category,
                keywords=keywords,
                raw_json=data,
            )

        except Exception as e:
            LOGGER.warning(
                "failed to parse newsapi article",
                source="news_collector",
                error=str(e),
            )
            return None

    async def collect_from_rss(self) -> list[NewsArticle]:
        """Collect news articles from RSS feeds.

        Returns:
            List of NewsArticle objects.
        """
        started_at = perf_counter()
        articles: list[NewsArticle] = []

        for source_name, feed_url in RSS_FEEDS.items():
            try:
                feed_articles = await self._parse_rss_feed(source_name, feed_url)
                articles.extend(feed_articles)
            except Exception as e:
                LOGGER.warning(
                    "rss feed parsing failed",
                    source="news_collector",
                    feed=source_name,
                    error=str(e),
                )

        # Deduplicate and store
        articles = await self._deduplicate_and_store(articles)

        duration = perf_counter() - started_at
        LOGGER.info(
            "rss collection completed",
            source="news_collector",
            article_count=len(articles),
            duration_ms=int(duration * 1000),
        )

        return articles

    async def _parse_rss_feed(
        self,
        source_name: str,
        feed_url: str,
    ) -> list[NewsArticle]:
        """Parse a single RSS feed.

        Args:
            source_name: Name of the news source.
            feed_url: URL of the RSS feed.

        Returns:
            List of NewsArticle objects from this feed.
        """
        articles: list[NewsArticle] = []

        # Use asyncio to run feedparser in a thread
        loop = asyncio.get_event_loop()
        feed = await loop.run_in_executor(None, feedparser.parse, feed_url)

        for entry in feed.get("entries", []):
            try:
                article = self._parse_rss_entry(source_name, entry)
                if article:
                    articles.append(article)
            except Exception as e:
                LOGGER.warning(
                    "failed to parse rss entry",
                    source="news_collector",
                    feed=source_name,
                    error=str(e),
                )

        return articles

    def _parse_rss_entry(
        self,
        source_name: str,
        entry: dict[str, Any],
    ) -> NewsArticle | None:
        """Parse a single RSS entry into a NewsArticle.

        Args:
            source_name: Name of the news source.
            entry: RSS entry data.

        Returns:
            NewsArticle object or None if invalid.
        """
        try:
            url = entry.get("link", "")
            if not url:
                return None

            article_id = hashlib.md5(url.encode()).hexdigest()
            title = entry.get("title", "")

            # Parse published date
            published_at = datetime.now(timezone.utc)
            if "published_parsed" in entry:
                published_at = datetime(*entry["published_parsed"][:6], tzinfo=timezone.utc)
            elif "updated_parsed" in entry:
                published_at = datetime(*entry["updated_parsed"][:6], tzinfo=timezone.utc)

            # Get content/summary
            content = entry.get("summary", "")
            if not content and "content" in entry:
                content = entry["content"][0].get("value", "")

            # Categorize and extract keywords
            category = self._categorize_article(title, content)
            keywords = self._extract_keywords(f"{title} {content}")

            return NewsArticle(
                article_id=article_id,
                title=title,
                description=entry.get("summary", "")[:500],
                content=content[:2000],
                url=url,
                source_name=source_name,
                source_domain=self._extract_domain(url),
                author=entry.get("author"),
                published_at=published_at,
                collected_at=datetime.now(timezone.utc),
                category=category,
                keywords=keywords,
                raw_json=dict(entry),
            )

        except Exception as e:
            LOGGER.warning(
                "failed to parse rss entry",
                source="news_collector",
                error=str(e),
            )
            return None

    def _categorize_article(self, title: str, content: str) -> str:
        """Categorize article using rule-based keyword matching.

        Args:
            title: Article title.
            content: Article content.

        Returns:
            Category string.
        """
        text = f"{title} {content}".lower()

        scores = {}
        for category, keywords in CATEGORY_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw.lower() in text)
            if score > 0:
                scores[category] = score

        if scores:
            return max(scores, key=scores.get)

        return "general"

    def _extract_keywords(self, text: str, top_n: int = 10) -> list[str]:
        """Extract keywords using TF-IDF-like scoring.

        Args:
            text: Article text.
            top_n: Number of top keywords to return.

        Returns:
            List of keywords.
        """
        # Simple keyword extraction based on frequency
        # In production, use proper TF-IDF with a reference corpus

        # Clean and tokenize
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        words = text.split()

        # Remove common stop words (Indonesian + English)
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "dan", "yang", "di", "ke", "dari", "untuk", "dengan", "pada",
            "ini", "itu", "jakarta", "indonesia", "dalam", "sebagai",
            "akan", "oleh", "atau", "karena", "tapi", "saat", "kembali",
            "ada", "tidak", "bisa", "telah", "sudah", "lagi", "saja",
            "nya", "juga", "satu", "dua", "tiga", "saya", "kamu", "dia",
            "ia", "mereka", "kita", "kami", "anda", "bagi", "tentang",
            "seperti", "lebih", "masih", "sudah", "belum", "banyak",
        }

        # Count word frequencies
        word_counts = Counter(w for w in words if len(w) > 3 and w not in stop_words)

        # Return top keywords
        return [word for word, _ in word_counts.most_common(top_n)]

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL.

        Args:
            url: Full URL.

        Returns:
            Domain string.
        """
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc.replace("www.", "")
        except Exception:
            return ""

    async def _deduplicate_and_store(
        self,
        articles: list[NewsArticle],
    ) -> list[NewsArticle]:
        """Deduplicate articles and store new ones.

        Args:
            articles: List of articles to process.

        Returns:
            List of unique new articles.
        """
        unique_articles: list[NewsArticle] = []

        async with self.db_manager.get_db_session() as session:
            for article in articles:
                # Check for duplicate
                from sqlalchemy import select
                from sqlalchemy.dialects.postgresql import UUID

                stmt = select(NewsArticle).where(
                    NewsArticle.article_id == article.article_id
                )
                result = await session.execute(stmt)
                existing = result.scalar_one_or_none()

                if existing:
                    continue

                unique_articles.append(article)
                session.add(article)

                # Send to Kafka
                try:
                    await self.kafka_producer.send_message(
                        topic=self.settings.kafka_topic_news,
                        key=article.article_id,
                        value={
                            "article_id": article.article_id,
                            "title": article.title,
                            "url": article.url,
                            "source_name": article.source_name,
                            "published_at": article.published_at.isoformat(),
                            "category": article.category,
                            "keywords": article.keywords,
                        },
                    )
                except Exception as e:
                    LOGGER.warning(
                        "failed to send article to kafka",
                        source="news_collector",
                        article_id=article.article_id,
                        error=str(e),
                    )

        LOGGER.info(
            "deduplication complete",
            source="news_collector",
            total=len(articles),
            unique=len(unique_articles),
        )

        return unique_articles

    async def start_scheduler(self) -> None:
        """Start the APScheduler for periodic collection."""
        # Collect from NewsAPI every 30 minutes
        self.scheduler.add_job(
            self.collect_from_newsapi,
            "interval",
            minutes=30,
            id="newsapi_collection",
            replace_existing=True,
        )

        # Collect from RSS every 15 minutes
        self.scheduler.add_job(
            self.collect_from_rss,
            "interval",
            minutes=15,
            id="rss_collection",
            replace_existing=True,
        )

        self.scheduler.start()
        LOGGER.info(
            "news collector scheduler started",
            source="news_collector",
        )

    async def stop(self) -> None:
        """Stop the collector and close resources."""
        self.scheduler.shutdown()
        await self.client.aclose()
        await self.kafka_producer.close()
        LOGGER.info(
            "news collector stopped",
            source="news_collector",
            status="closed",
        )

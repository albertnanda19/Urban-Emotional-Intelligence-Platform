"""Database connection and ORM models for UEIP."""

from src.database.connection import DatabaseManager, get_database_manager
from src.database.models import (
    Base,
    CityEvent,
    MoodPrediction,
    MoodScore,
    NewsArticle,
    PipelineRun,
    RawTweet,
    SentimentResult,
    TopicAssignment,
    TrafficReading,
    WeatherReading,
)

__all__ = [
    "Base",
    "CityEvent",
    "DatabaseManager",
    "MoodPrediction",
    "MoodScore",
    "NewsArticle",
    "PipelineRun",
    "RawTweet",
    "SentimentResult",
    "TopicAssignment",
    "TrafficReading",
    "WeatherReading",
    "get_database_manager",
]

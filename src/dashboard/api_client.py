"""API client for UEIP dashboard.

This module provides async HTTP client for communicating with the UEIP API.
"""

from __future__ import annotations

from typing import Any

import httpx

from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)


class UEIPApiClient:
    """Async API client for UEIP dashboard.

    This client handles all HTTP communication with the FastAPI backend.
    """

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        """Initialize the API client.

        Args:
            base_url: Base URL for the API.
        """
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )
        LOGGER.info("API client initialized", base_url=base_url)

    async def get_current_mood(self) -> dict[str, Any]:
        """Get current city mood.

        Returns:
            Current mood data dictionary.

        Raises:
            httpx.HTTPError: On API error.
        """
        response = await self.client.get("/mood/current")
        response.raise_for_status()
        return response.json()

    async def get_mood_history(
        self,
        hours: int = 24,
        granularity: str = "hourly",
    ) -> dict[str, Any]:
        """Get mood history.

        Args:
            hours: Hours of history to retrieve.
            granularity: "hourly" or "daily".

        Returns:
            Mood history data dictionary.
        """
        response = await self.client.get(
            "/mood/history",
            params={"hours": hours, "granularity": granularity},
        )
        response.raise_for_status()
        return response.json()

    async def get_mood_timeline(self) -> list[dict[str, Any]]:
        """Get simplified mood timeline.

        Returns:
            List of mood data points.
        """
        response = await self.client.get("/mood/timeline")
        response.raise_for_status()
        return response.json()

    async def get_spatial_mood(self) -> dict[str, Any]:
        """Get spatial mood/congestion data.

        Returns:
            Spatial mood data dictionary.
        """
        response = await self.client.get("/mood/spatial")
        response.raise_for_status()
        return response.json()

    async def get_active_topics(self) -> list[dict[str, Any]]:
        """Get active discussion topics.

        Returns:
            List of topic dictionaries.
        """
        response = await self.client.get("/mood/topics")
        response.raise_for_status()
        return response.json()

    async def get_prediction(self, horizon_hours: int = 72) -> dict[str, Any]:
        """Get mood predictions.

        Args:
            horizon_hours: Prediction horizon (1-72).

        Returns:
            Prediction data dictionary.
        """
        # First try to get latest cached prediction
        response = await self.client.get("/prediction/latest")

        if response.status_code == 404:
            # No cached prediction, generate new one
            response = await self.client.post(
                "/prediction/generate",
                json={"horizon_hours": horizon_hours, "include_confidence": True},
            )

        response.raise_for_status()
        return response.json()

    async def get_prediction_accuracy(self) -> dict[str, Any]:
        """Get prediction accuracy metrics.

        Returns:
            Accuracy metrics dictionary.
        """
        response = await self.client.get("/prediction/accuracy")
        response.raise_for_status()
        return response.json()

    async def get_model_performance(self) -> dict[str, Any]:
        """Get model performance metrics.

        Returns:
            Performance metrics dictionary.
        """
        # Get health status which includes service info
        response = await self.client.get("/health")
        response.raise_for_status()
        health_data = response.json()

        # Get prediction accuracy
        try:
            accuracy_data = await self.get_prediction_accuracy()
        except httpx.HTTPError:
            accuracy_data = {}

        return {
            "health": health_data,
            "accuracy": accuracy_data,
        }

    async def is_api_healthy(self) -> bool:
        """Check if API is healthy.

        Returns:
            True if API status is "healthy".
        """
        try:
            response = await self.client.get("/health")
            if response.status_code == 200:
                data = response.json()
                return data.get("status") == "healthy"
            return False
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()


# Singleton instance
_api_client: UEIPApiClient | None = None


async def get_api_client() -> UEIPApiClient:
    """Get or create API client singleton.

    Returns:
        UEIPApiClient instance.
    """
    global _api_client
    if _api_client is None:
        _api_client = UEIPApiClient()
    return _api_client

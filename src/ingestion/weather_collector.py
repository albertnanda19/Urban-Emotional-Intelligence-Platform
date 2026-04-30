"""Weather data collector for UEIP using OpenWeatherMap API.

This module provides weather and air quality data collection:
- Current weather conditions for Jakarta
- Air Quality Index (AQI) from separate endpoint
- UV index data
- 5-day/3-hour forecast
- Circuit breaker pattern for resilience
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from time import perf_counter
from typing import Any

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.database.connection import get_database_manager
from src.database.models import WeatherReading
from src.ingestion.kafka_producer import get_kafka_producer
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Jakarta coordinates
JAKARTA_LAT = -6.2088
JAKARTA_LON = 106.8456


@dataclass
class WeatherReadingData:
    """Weather reading dataclass matching database model.

    Attributes:
        recorded_at: Timestamp when the reading was recorded.
        temp_celsius: Temperature in Celsius.
        feels_like_celsius: "Feels like" temperature.
        humidity_pct: Humidity percentage.
        wind_speed_ms: Wind speed in meters per second.
        wind_direction_deg: Wind direction in degrees.
        pressure_hpa: Atmospheric pressure in hPa.
        visibility_m: Visibility in meters.
        aqi: Air Quality Index (0-500).
        aqi_category: AQI category string.
        uv_index: UV index value.
        condition_code: Weather condition code.
        condition_description: Condition description.
        precipitation_mm: Precipitation in mm.
        raw_json: Raw API response data.
    """

    recorded_at: datetime
    temp_celsius: Decimal | None = None
    feels_like_celsius: Decimal | None = None
    humidity_pct: Decimal | None = None
    wind_speed_ms: Decimal | None = None
    wind_direction_deg: int | None = None
    pressure_hpa: Decimal | None = None
    visibility_m: int | None = None
    aqi: int | None = None
    aqi_category: str | None = None
    uv_index: Decimal | None = None
    condition_code: int | None = None
    condition_description: str | None = None
    precipitation_mm: Decimal = field(default_factory=lambda: Decimal("0"))
    raw_json: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "recorded_at": self.recorded_at.isoformat(),
            "temp_celsius": float(self.temp_celsius) if self.temp_celsius else None,
            "feels_like_celsius": float(self.feels_like_celsius) if self.feels_like_celsius else None,
            "humidity_pct": float(self.humidity_pct) if self.humidity_pct else None,
            "wind_speed_ms": float(self.wind_speed_ms) if self.wind_speed_ms else None,
            "wind_direction_deg": self.wind_direction_deg,
            "pressure_hpa": float(self.pressure_hpa) if self.pressure_hpa else None,
            "visibility_m": self.visibility_m,
            "aqi": self.aqi,
            "aqi_category": self.aqi_category,
            "uv_index": float(self.uv_index) if self.uv_index else None,
            "condition_code": self.condition_code,
            "condition_description": self.condition_description,
            "precipitation_mm": float(self.precipitation_mm),
            "raw_json": self.raw_json,
        }


class WeatherCollector:
    """OpenWeatherMap API collector for Jakarta weather data.

    This collector provides:
    - Current weather conditions (30-minute intervals)
    - Air Quality Index data
    - UV index readings
    - 5-day/3-hour forecasts (3-hour intervals)
    - Circuit breaker pattern after 5 consecutive failures
    - Database persistence and Kafka publishing
    """

    def __init__(self) -> None:
        """Initialize the weather collector with API client and dependencies."""
        self.settings = get_settings()
        self.config = load_config()

        # Initialize HTTP client with timeout
        self.client = httpx.AsyncClient(
            base_url="https://api.openweathermap.org/data/2.5",
            timeout=30.0,
        )

        # Initialize Kafka producer
        self.kafka_producer = get_kafka_producer()

        # Initialize database manager
        self.db_manager = get_database_manager()

        # Circuit breaker state
        self._consecutive_failures = 0
        self._circuit_open = False
        self._circuit_open_until: datetime | None = None
        self._circuit_break_duration_minutes = 10

        # Scheduler for periodic collection
        self.scheduler = AsyncIOScheduler()

        LOGGER.info(
            "weather collector initialized",
            source="weather_collector",
            city="Jakarta",
            lat=JAKARTA_LAT,
            lon=JAKARTA_LON,
        )

    @staticmethod
    def _aqi_to_category(aqi: int) -> str:
        """Map AQI index to category string.

        Args:
            aqi: Air Quality Index value (0-500).

        Returns:
            Category string: Good, Moderate, Unhealthy_Sensitive,
            Unhealthy, Very_Unhealthy, or Hazardous.
        """
        if aqi <= 50:
            return "Good"
        if aqi <= 100:
            return "Moderate"
        if aqi <= 150:
            return "Unhealthy_Sensitive"
        if aqi <= 200:
            return "Unhealthy"
        if aqi <= 300:
            return "Very_Unhealthy"
        return "Hazardous"

    def _check_circuit_breaker(self) -> bool:
        """Check if circuit breaker allows API calls.

        Returns:
            True if circuit is closed (allowed), False if open (blocked).
        """
        if not self._circuit_open:
            return True

        if self._circuit_open_until and datetime.now(timezone.utc) >= self._circuit_open_until:
            self._circuit_open = False
            self._consecutive_failures = 0
            LOGGER.info(
                "circuit breaker closed, resuming API calls",
                source="weather_collector",
            )
            return True

        return False

    def _trip_circuit_breaker(self) -> None:
        """Trip the circuit breaker after too many failures."""
        self._circuit_open = True
        self._circuit_open_until = datetime.now(timezone.utc) + timedelta(
            minutes=self._circuit_break_duration_minutes
        )
        LOGGER.error(
            "circuit breaker opened",
            source="weather_collector",
            failures=self._consecutive_failures,
            open_until=self._circuit_open_until.isoformat(),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_current(self) -> WeatherReadingData | None:
        """Collect current weather, AQI, and UV data for Jakarta.

        Returns:
            WeatherReadingData object or None if collection failed.
        """
        if not self._check_circuit_breaker():
            LOGGER.warning(
                "circuit breaker open, skipping API call",
                source="weather_collector",
            )
            return None

        started_at = perf_counter()
        recorded_at = datetime.now(timezone.utc)

        try:
            # Fetch current weather
            weather_response = await self.client.get(
                "/weather",
                params={
                    "lat": JAKARTA_LAT,
                    "lon": JAKARTA_LON,
                    "appid": self.settings.openweathermap_api_key,
                    "units": "metric",
                },
            )
            weather_response.raise_for_status()
            weather_data = weather_response.json()

            # Fetch AQI data
            aqi_response = await self.client.get(
                "/air_pollution",
                params={
                    "lat": JAKARTA_LAT,
                    "lon": JAKARTA_LON,
                    "appid": self.settings.openweathermap_api_key,
                },
            )
            aqi_response.raise_for_status()
            aqi_data = aqi_response.json()

            # Fetch UV index
            uv_response = await self.client.get(
                "/uvi",
                params={
                    "lat": JAKARTA_LAT,
                    "lon": JAKARTA_LON,
                    "appid": self.settings.openweathermap_api_key,
                },
            )
            uv_data = uv_response.json() if uv_response.status_code == 200 else {}

            # Parse responses into unified reading
            reading = self._parse_responses(
                recorded_at=recorded_at,
                weather_data=weather_data,
                aqi_data=aqi_data,
                uv_data=uv_data,
            )

            # Store in database
            await self._save_to_database(reading)

            # Send to Kafka
            await self.kafka_producer.send_message(
                topic=self.settings.kafka_topic_weather,
                key=recorded_at.isoformat(),
                value=reading.to_dict(),
            )

            # Reset failure counter on success
            self._consecutive_failures = 0

            duration = perf_counter() - started_at
            LOGGER.info(
                "current weather collected",
                source="weather_collector",
                temp_celsius=float(reading.temp_celsius) if reading.temp_celsius else None,
                aqi=reading.aqi,
                duration_ms=int(duration * 1000),
            )

            return reading

        except httpx.HTTPStatusError as e:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                self._trip_circuit_breaker()
            LOGGER.exception(
                "weather API error",
                source="weather_collector",
                status_code=e.response.status_code,
                error=str(e),
            )
            raise
        except Exception as e:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                self._trip_circuit_breaker()
            LOGGER.exception(
                "weather collection failed",
                source="weather_collector",
                error=str(e),
            )
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_forecast(self) -> list[WeatherReadingData]:
        """Collect 5-day/3-hour weather forecast for Jakarta.

        Returns:
            List of WeatherReadingData objects for each forecast interval.
        """
        if not self._check_circuit_breaker():
            return []

        started_at = perf_counter()
        readings: list[WeatherReadingData] = []

        try:
            response = await self.client.get(
                "/forecast",
                params={
                    "lat": JAKARTA_LAT,
                    "lon": JAKARTA_LON,
                    "appid": self.settings.openweathermap_api_key,
                    "units": "metric",
                },
            )
            response.raise_for_status()
            data = response.json()

            for forecast in data.get("list", []):
                recorded_at = datetime.fromtimestamp(
                    forecast.get("dt", 0), tz=timezone.utc
                )

                weather = forecast.get("weather", [{}])[0]
                main = forecast.get("main", {})
                wind = forecast.get("wind", {})
                rain = forecast.get("rain", {})
                clouds = forecast.get("clouds", {})

                reading = WeatherReadingData(
                    recorded_at=recorded_at,
                    temp_celsius=Decimal(str(main.get("temp"))) if main.get("temp") else None,
                    feels_like_celsius=Decimal(str(main.get("feels_like"))) if main.get("feels_like") else None,
                    humidity_pct=Decimal(str(main.get("humidity"))) if main.get("humidity") else None,
                    wind_speed_ms=Decimal(str(wind.get("speed"))) if wind.get("speed") else None,
                    wind_direction_deg=wind.get("deg"),
                    pressure_hpa=Decimal(str(main.get("pressure"))) if main.get("pressure") else None,
                    visibility_m=forecast.get("visibility"),
                    aqi=None,  # Forecast doesn't include AQI
                    aqi_category=None,
                    uv_index=None,  # Forecast doesn't include UV
                    condition_code=weather.get("id"),
                    condition_description=weather.get("description"),
                    precipitation_mm=Decimal(str(rain.get("3h", 0))),
                    raw_json=forecast,
                )

                readings.append(reading)

            # Store in database
            for reading in readings:
                await self._save_to_database(reading)

            duration = perf_counter() - started_at
            LOGGER.info(
                "forecast collected",
                source="weather_collector",
                forecast_count=len(readings),
                duration_ms=int(duration * 1000),
            )

            return readings

        except Exception as e:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                self._trip_circuit_breaker()
            LOGGER.exception(
                "forecast collection failed",
                source="weather_collector",
                error=str(e),
            )
            raise

    def _parse_responses(
        self,
        recorded_at: datetime,
        weather_data: dict[str, Any],
        aqi_data: dict[str, Any],
        uv_data: dict[str, Any],
    ) -> WeatherReadingData:
        """Parse OWM API responses into unified WeatherReadingData.

        Args:
            recorded_at: Timestamp for the reading.
            weather_data: Response from /weather endpoint.
            aqi_data: Response from /air_pollution endpoint.
            uv_data: Response from /uvi endpoint.

        Returns:
            Parsed WeatherReadingData object.
        """
        # Parse weather data
        main = weather_data.get("main", {})
        wind = weather_data.get("wind", {})
        weather = weather_data.get("weather", [{}])[0]
        rain = weather_data.get("rain", {})

        # Parse AQI data
        aqi_list = aqi_data.get("list", [{}])
        aqi = aqi_list[0].get("main", {}).get("aqi", 0) if aqi_list else 0

        # Parse UV data
        uv_value = uv_data.get("value")

        # Build raw_json
        raw_json = {
            "weather": weather_data,
            "air_quality": aqi_data,
            "uv": uv_data,
        }

        return WeatherReadingData(
            recorded_at=recorded_at,
            temp_celsius=Decimal(str(main.get("temp"))) if main.get("temp") else None,
            feels_like_celsius=Decimal(str(main.get("feels_like"))) if main.get("feels_like") else None,
            humidity_pct=Decimal(str(main.get("humidity"))) if main.get("humidity") else None,
            wind_speed_ms=Decimal(str(wind.get("speed"))) if wind.get("speed") else None,
            wind_direction_deg=wind.get("deg"),
            pressure_hpa=Decimal(str(main.get("pressure"))) if main.get("pressure") else None,
            visibility_m=weather_data.get("visibility"),
            aqi=aqi * 50 if aqi else None,  # Convert 1-5 scale to 0-500 scale
            aqi_category=self._aqi_to_category(aqi * 50 if aqi else 0),
            uv_index=Decimal(str(uv_value)) if uv_value is not None else None,
            condition_code=weather.get("id"),
            condition_description=weather.get("description"),
            precipitation_mm=Decimal(str(rain.get("1h", 0))),
            raw_json=raw_json,
        )

    async def _save_to_database(self, reading: WeatherReadingData) -> None:
        """Save a weather reading to the database.

        Args:
            reading: The WeatherReadingData to save.
        """
        try:
            async with self.db_manager.get_db_session() as session:
                db_record = WeatherReading(
                    recorded_at=reading.recorded_at,
                    temp_celsius=reading.temp_celsius,
                    feels_like_celsius=reading.feels_like_celsius,
                    humidity_pct=reading.humidity_pct,
                    wind_speed_ms=reading.wind_speed_ms,
                    wind_direction_deg=reading.wind_direction_deg,
                    pressure_hpa=reading.pressure_hpa,
                    visibility_m=reading.visibility_m,
                    aqi=reading.aqi,
                    aqi_category=reading.aqi_category,
                    uv_index=reading.uv_index,
                    condition_code=reading.condition_code,
                    condition_description=reading.condition_description,
                    precipitation_mm=reading.precipitation_mm,
                    raw_json=reading.raw_json,
                )
                session.add(db_record)
        except Exception as e:
            LOGGER.exception(
                "failed to save weather reading to database",
                source="weather_collector",
                error=str(e),
            )
            raise

    async def start_scheduler(self) -> None:
        """Start the APScheduler for periodic collection."""
        # Collect current weather every 30 minutes
        self.scheduler.add_job(
            self.collect_current,
            "interval",
            minutes=30,
            id="weather_current",
            replace_existing=True,
        )

        # Collect forecast every 3 hours
        self.scheduler.add_job(
            self.collect_forecast,
            "interval",
            hours=3,
            id="weather_forecast",
            replace_existing=True,
        )

        self.scheduler.start()
        LOGGER.info(
            "weather collector scheduler started",
            source="weather_collector",
        )

    async def stop(self) -> None:
        """Stop the collector and close resources."""
        self.scheduler.shutdown()
        await self.client.aclose()
        await self.kafka_producer.close()
        LOGGER.info(
            "weather collector stopped",
            source="weather_collector",
            status="closed",
        )

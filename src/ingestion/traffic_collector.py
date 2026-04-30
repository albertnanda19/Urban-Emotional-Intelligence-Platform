"""Traffic data collector for UEIP using TomTom Traffic API.

This module provides traffic congestion data collection for Jakarta:
- TomTom Flow Segment Data for traffic flow
- TomTom Incidents API for traffic incidents
- Concurrent collection across 44 Jakarta kecamatan (districts)
- Congestion index calculation and jam factor
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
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
from src.database.models import TrafficReading
from src.ingestion.kafka_producer import get_kafka_producer
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Jakarta districts (kecamatan) with their centroids
JAKARTA_DISTRICTS: list[dict[str, Any]] = [
    # Jakarta Pusat
    {"id": "menteng", "name": "Menteng", "lat": -6.1934, "lon": 106.8320},
    {"id": "gambir", "name": "Gambir", "lat": -6.1748, "lon": 106.8266},
    {"id": "sawah_besar", "name": "Sawah Besar", "lat": -6.1542, "lon": 106.8344},
    {"id": "kemayoran", "name": "Kemayoran", "lat": -6.1611, "lon": 106.8523},
    {"id": "senen", "name": "Senen", "lat": -6.1830, "lon": 106.8503},
    {"id": "cempaka_putih", "name": "Cempaka Putih", "lat": -6.1756, "lon": 106.8708},
    {"id": "johar_baru", "name": "Johar Baru", "lat": -6.1770, "lon": 106.8578},
    {"id": "tanah_abang", "name": "Tanah Abang", "lat": -6.1867, "lon": 106.7997},
    # Jakarta Utara
    {"id": "penjaringan", "name": "Penjaringan", "lat": -6.1219, "lon": 106.8034},
    {"id": "pademangan", "name": "Pademangan", "lat": -6.1375, "lon": 106.8263},
    {"id": "tanjung_priok", "name": "Tanjung Priok", "lat": -6.1235, "lon": 106.8770},
    {"id": "koja", "name": "Koja", "lat": -6.1150, "lon": 106.8960},
    {"id": "kelapa_gading", "name": "Kelapa Gading", "lat": -6.1627, "lon": 106.9045},
    {"id": "cilincing", "name": "Cilincing", "lat": -6.0946, "lon": 106.9365},
    # Jakarta Barat
    {"id": "grogol_petamburan", "name": "Grogol Petamburan", "lat": -6.1623, "lon": 106.7838},
    {"id": "tambora", "name": "Tambora", "lat": -6.1442, "lon": 106.8054},
    {"id": "taman_sari", "name": "Taman Sari", "lat": -6.1480, "lon": 106.8212},
    {"id": "kembangan", "name": "Kembangan", "lat": -6.1846, "lon": 106.7437},
    {"id": "kebon_jeruk", "name": "Kebon Jeruk", "lat": -6.1963, "lon": 106.7735},
    {"id": "kalideres", "name": "Kalideres", "lat": -6.1344, "lon": 106.7066},
    {"id": "cengkareng", "name": "Cengkareng", "lat": -6.1379, "lon": 106.7336},
    {"id": "palmerah", "name": "Palmerah", "lat": -6.1863, "lon": 106.7964},
    # Jakarta Selatan
    {"id": "tebet", "name": "Tebet", "lat": -6.2250, "lon": 106.8523},
    {"id": "setiabudi", "name": "Setiabudi", "lat": -6.2080, "lon": 106.8285},
    {"id": "mampang_prapatan", "name": "Mampang Prapatan", "lat": -6.2422, "lon": 106.8166},
    {"id": "pasar_minggu", "name": "Pasar Minggu", "lat": -6.2839, "lon": 106.8309},
    {"id": "kebayoran_lama", "name": "Kebayoran Lama", "lat": -6.2390, "lon": 106.7806},
    {"id": "kebayoran_baru", "name": "Kebayoran Baru", "lat": -6.2615, "lon": 106.7972},
    {"id": "pesanggrahan", "name": "Pesanggrahan", "lat": -6.2674, "lon": 106.7570},
    {"id": "cilandak", "name": "Cilandak", "lat": -6.2876, "lon": 106.7916},
    {"id": "jagakarsa", "name": "Jagakarsa", "lat": -6.3261, "lon": 106.8230},
    # Jakarta Timur
    {"id": "matraman", "name": "Matraman", "lat": -6.2023, "lon": 106.8550},
    {"id": "jatinegara", "name": "Jatinegara", "lat": -6.2155, "lon": 106.8664},
    {"id": "kramat_jati", "name": "Kramat Jati", "lat": -6.2697, "lon": 106.8655},
    {"id": "pasar_rebo", "name": "Pasar Rebo", "lat": -6.3244, "lon": 106.8543},
    {"id": "cipayung", "name": "Cipayung", "lat": -6.3388, "lon": 106.8818},
    {"id": "ciracas", "name": "Ciracas", "lat": -6.3268, "lon": 106.8752},
    {"id": "duren_sawit", "name": "Duren Sawit", "lat": -6.2274, "lon": 106.9027},
    {"id": "makassar", "name": "Makassar", "lat": -6.2145, "lon": 106.9005},
    {"id": "pulogadung", "name": "Pulogadung", "lat": -6.1892, "lon": 106.9098},
    {"id": "cakung", "name": "Cakung", "lat": -6.1764, "lon": 106.9451},
]

# Jakarta bounding box for incidents API
JAKARTA_BBOX = "-6.9,106.5,-5.9,107.2"


class TrafficCollector:
    """TomTom Traffic API collector for Jakarta traffic data.

    This collector provides:
    - Traffic flow data for 44 Jakarta districts (kecamatan)
    - Congestion index calculation (0.0 = free flow, 1.0 = standstill)
    - Jam factor calculation (0-10 scale)
    - Incident count per district
    - Concurrent collection with semaphore (max 10)
    - 15-minute collection interval
    """

    def __init__(self, max_concurrent: int = 10) -> None:
        """Initialize the traffic collector.

        Args:
            max_concurrent: Maximum concurrent API requests.
        """
        self.settings = get_settings()
        self.config = load_config()

        # Initialize HTTP client
        self.client = httpx.AsyncClient(
            base_url="https://api.tomtom.com",
            timeout=30.0,
        )

        # Initialize Kafka producer
        self.kafka_producer = get_kafka_producer()

        # Initialize database manager
        self.db_manager = get_database_manager()

        # Semaphore for limiting concurrent requests
        self._semaphore = asyncio.Semaphore(max_concurrent)

        # Scheduler for periodic collection
        self.scheduler = AsyncIOScheduler()

        # Incident tracking
        self._incidents_by_district: dict[str, int] = {}

        LOGGER.info(
            "traffic collector initialized",
            source="traffic_collector",
            district_count=len(JAKARTA_DISTRICTS),
            max_concurrent=max_concurrent,
        )

    def _calculate_congestion_index(
        self,
        current_speed: float,
        free_flow_speed: float,
    ) -> Decimal:
        """Calculate congestion index from speed data.

        Args:
            current_speed: Current observed speed (km/h).
            free_flow_speed: Free flow speed reference (km/h).

        Returns:
            Congestion index between 0.0 (free flow) and 1.0 (standstill).
        """
        if free_flow_speed <= 0:
            return Decimal("0")

        ratio = current_speed / free_flow_speed
        # Invert: lower speed = higher congestion
        congestion = 1.0 - ratio
        # Clamp to [0, 1]
        congestion = max(0.0, min(1.0, congestion))

        return Decimal(str(congestion)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    def _calculate_jam_factor(self, congestion_index: Decimal) -> Decimal:
        """Calculate TomTom-style jam factor from congestion index.

        Args:
            congestion_index: Congestion index (0.0 to 1.0).

        Returns:
            Jam factor (0.0 to 10.0 scale).
        """
        jam_factor = congestion_index * Decimal("10")
        return jam_factor.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_traffic_flow(
        self,
        district: dict[str, Any],
    ) -> TrafficReading | None:
        """Collect traffic flow data for a single district.

        Args:
            district: District dictionary with id, name, lat, lon.

        Returns:
            TrafficReading object or None if collection failed.
        """
        async with self._semaphore:
            try:
                # Call TomTom Flow Segment Data API
                response = await self.client.get(
                    "/traffic/services/4/flowSegmentData/relative0/10/json",
                    params={
                        "key": self.settings.tomtom_api_key,
                        "point": f"{district['lat']},{district['lon']}",
                    },
                )
                response.raise_for_status()
                data = response.json()

                flow = data.get("flowSegmentData", {})

                current_speed = flow.get("currentSpeed", 0)
                free_flow_speed = flow.get("freeFlowSpeed", 0)

                # Calculate derived metrics
                congestion_index = self._calculate_congestion_index(
                    current_speed, free_flow_speed
                )
                jam_factor = self._calculate_jam_factor(congestion_index)

                recorded_at = datetime.now(timezone.utc)

                # Get incident count for this district
                incident_count = self._incidents_by_district.get(district["id"], 0)

                reading = TrafficReading(
                    recorded_at=recorded_at,
                    district_id=district["id"],
                    district_name=district["name"],
                    congestion_index=congestion_index,
                    avg_speed_kmh=Decimal(str(current_speed)) if current_speed else None,
                    free_flow_speed_kmh=Decimal(str(free_flow_speed)) if free_flow_speed else None,
                    jam_factor=jam_factor,
                    incident_count=incident_count,
                    lat=Decimal(str(district["lat"])),
                    lon=Decimal(str(district["lon"])),
                    raw_json=data,
                )

                return reading

            except httpx.HTTPStatusError as e:
                LOGGER.warning(
                    "traffic API error for district",
                    source="traffic_collector",
                    district_id=district["id"],
                    status_code=e.response.status_code,
                    error=str(e),
                )
                raise
            except Exception as e:
                LOGGER.exception(
                    "failed to collect traffic flow",
                    source="traffic_collector",
                    district_id=district["id"],
                    error=str(e),
                )
                return None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_incidents(self) -> None:
        """Collect traffic incidents for Jakarta bounding box.

        Counts incidents per district and stores in _incidents_by_district.
        """
        try:
            response = await self.client.get(
                "/traffic/services/5/incidentDetails",
                params={
                    "key": self.settings.tomtom_api_key,
                    "bbox": JAKARTA_BBOX,
                    "language": "en",
                },
            )
            response.raise_for_status()
            data = response.json()

            incidents = data.get("tm", {}).get("poi", [])

            # Reset incident counts
            self._incidents_by_district = {d["id"]: 0 for d in JAKARTA_DISTRICTS}

            # Count incidents per district (approximate by lat/lon)
            for incident in incidents:
                coords = incident.get("p", {})
                lat = coords.get("y")
                lon = coords.get("x")

                if lat is None or lon is None:
                    continue

                # Find nearest district
                nearest_district = self._find_nearest_district(lat, lon)
                if nearest_district:
                    self._incidents_by_district[nearest_district["id"]] += 1

            LOGGER.info(
                "incidents collected",
                source="traffic_collector",
                total_incidents=len(incidents),
            )

        except Exception as e:
            LOGGER.exception(
                "failed to collect incidents",
                source="traffic_collector",
                error=str(e),
            )
            raise

    def _find_nearest_district(
        self,
        lat: float,
        lon: float,
        max_distance_km: float = 5.0,
    ) -> dict[str, Any] | None:
        """Find the nearest district to given coordinates.

        Args:
            lat: Latitude.
            lon: Longitude.
            max_distance_km: Maximum distance in kilometers.

        Returns:
            Nearest district dict or None if too far.
        """
        import math

        def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
            """Calculate distance between two points in km using Haversine formula."""
            R = 6371  # Earth radius in km

            lat1_rad = math.radians(lat1)
            lat2_rad = math.radians(lat2)
            delta_lat = math.radians(lat2 - lat1)
            delta_lon = math.radians(lon2 - lon1)

            a = (
                math.sin(delta_lat / 2) ** 2
                + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
            )
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

            return R * c

        nearest = None
        min_distance = float("inf")

        for district in JAKARTA_DISTRICTS:
            distance = haversine_distance(
                lat, lon, district["lat"], district["lon"]
            )
            if distance < min_distance and distance <= max_distance_km:
                min_distance = distance
                nearest = district

        return nearest

    async def collect_all_districts(self) -> list[TrafficReading]:
        """Collect traffic data for all districts concurrently.

        Returns:
            List of TrafficReading objects.
        """
        started_at = perf_counter()

        # First, collect incidents
        try:
            await self.collect_incidents()
        except Exception:
            # Continue even if incidents fail
            pass

        # Collect flow data for all districts concurrently
        tasks = [
            self.collect_traffic_flow(district)
            for district in JAKARTA_DISTRICTS
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        readings: list[TrafficReading] = []
        for result in results:
            if isinstance(result, TrafficReading):
                readings.append(result)
            elif isinstance(result, Exception):
                LOGGER.warning(
                    "district collection failed",
                    source="traffic_collector",
                    error=str(result),
                )

        # Store in database and send to Kafka
        for reading in readings:
            try:
                async with self.db_manager.get_db_session() as session:
                    session.add(reading)

                await self.kafka_producer.send_message(
                    topic=self.settings.kafka_topic_traffic,
                    key=reading.district_id,
                    value={
                        "recorded_at": reading.recorded_at.isoformat(),
                        "district_id": reading.district_id,
                        "district_name": reading.district_name,
                        "congestion_index": float(reading.congestion_index) if reading.congestion_index else None,
                        "avg_speed_kmh": float(reading.avg_speed_kmh) if reading.avg_speed_kmh else None,
                        "jam_factor": float(reading.jam_factor) if reading.jam_factor else None,
                        "incident_count": reading.incident_count,
                        "lat": float(reading.lat) if reading.lat else None,
                        "lon": float(reading.lon) if reading.lon else None,
                    },
                )
            except Exception as e:
                LOGGER.exception(
                    "failed to store traffic reading",
                    source="traffic_collector",
                    district_id=reading.district_id,
                    error=str(e),
                )

        duration = perf_counter() - started_at
        LOGGER.info(
            "all districts collected",
            source="traffic_collector",
            district_count=len(readings),
            duration_ms=int(duration * 1000),
        )

        return readings

    async def start_scheduler(self) -> None:
        """Start the APScheduler for periodic collection."""
        self.scheduler.add_job(
            self.collect_all_districts,
            "interval",
            minutes=15,
            id="traffic_collection",
            replace_existing=True,
        )

        self.scheduler.start()
        LOGGER.info(
            "traffic collector scheduler started",
            source="traffic_collector",
            interval_minutes=15,
        )

    async def stop(self) -> None:
        """Stop the collector and close resources."""
        self.scheduler.shutdown()
        await self.client.aclose()
        await self.kafka_producer.close()
        LOGGER.info(
            "traffic collector stopped",
            source="traffic_collector",
            status="closed",
        )

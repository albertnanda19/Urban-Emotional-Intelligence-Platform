"""Events data collector for UEIP.

This module provides city events data collection:
- Indonesian public holidays via holidays library
- Transit disruption detection (Twitter monitoring stub)
- Eventbrite event collection for Jakarta
- Rule-based severity classification
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import date, datetime, timedelta, timezone
from time import perf_counter
from typing import Any

import httpx
import holidays
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.database.connection import get_database_manager
from src.database.models import CityEvent
from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Indonesia country code for holidays library
ID_HOLIDAYS = holidays.Indonesia()


class EventsCollector:
    """City events collector for Jakarta.

    This collector provides:
    - Indonesian public holidays (loaded on startup)
    - Transit disruption detection (via Twitter - stub)
    - Eventbrite event collection for large events
    - Rule-based severity classification
    - Daily update at 00:01 WIB
    """

    def __init__(self) -> None:
        """Initialize the events collector with dependencies."""
        self.settings = get_settings()
        self.config = load_config()

        # Initialize HTTP client
        self.client = httpx.AsyncClient(
            timeout=30.0,
        )

        # Initialize database manager
        self.db_manager = get_database_manager()

        # Scheduler for daily collection
        self.scheduler = AsyncIOScheduler()

        LOGGER.info(
            "events collector initialized",
            source="events_collector",
        )

    def _classify_event_severity(
        self,
        event: dict[str, Any],
    ) -> str:
        """Classify event severity using rule-based system.

        Args:
            event: Event data dictionary.

        Returns:
            Severity string: low, medium, high, or critical.
        """
        event_type = event.get("event_type", "")
        attendance = event.get("expected_attendance", 0)

        # Public holidays are high severity due to behavioral changes
        if event_type == "public_holiday":
            return "high"

        # Large events > 10k attendees
        if attendance and attendance > 10000:
            return "high"

        # Medium-sized events
        if attendance and attendance > 1000:
            return "medium"

        # Transit disruptions are medium severity
        if event_type == "transit_disruption":
            return "medium"

        # Weather alerts are high/critical based on type
        if event_type == "weather_alert":
            return "high"

        # Default for small events
        return "low"

    async def collect_public_holidays(self, year: int | None = None) -> list[CityEvent]:
        """Collect Indonesian public holidays for a year.

        Args:
            year: Year to collect holidays for (default: current year).

        Returns:
            List of CityEvent objects for public holidays.
        """
        if year is None:
            year = datetime.now(timezone.utc).year

        events: list[CityEvent] = []

        id_holidays = holidays.Indonesia(years=year)

        for date_obj, name in id_holidays.items():
            # Create event_id from date and name hash
            event_id = hashlib.md5(
                f"holiday_{date_obj}_{name}".encode()
            ).hexdigest()

            # Jakarta is UTC+7
            start_time = datetime.combine(
                date_obj, datetime.min.time()
            ).replace(tzinfo=timezone(timedelta(hours=7)))
            end_time = start_time + timedelta(days=1)

            event = CityEvent(
                event_id=event_id,
                title=name,
                description=f"Indonesian public holiday: {name}",
                event_type="public_holiday",
                severity="high",
                start_time=start_time,
                end_time=end_time,
                location_name="Indonesia (National Holiday)",
                lat=None,
                lon=None,
                expected_attendance=None,
                source="holidays_lib",
            )
            events.append(event)

        LOGGER.info(
            "public holidays collected",
            source="events_collector",
            year=year,
            count=len(events),
        )

        return events

    async def collect_transit_disruptions(self) -> list[CityEvent]:
        """Collect transit disruptions from KRL and Transjakarta.

        Note: This is a stub implementation. In production, this would
        monitor official Twitter accounts for disruption announcements.

        Returns:
            List of CityEvent objects for transit disruptions.
        """
        # Stub: In production, this would:
        # 1. Check @KRLCommuterline for KRL disruptions
        # 2. Check @PT_Transjakarta for Transjakarta disruptions
        # 3. Parse disruption announcements using NLP
        # 4. Create CityEvent records

        LOGGER.info(
            "transit disruption collection (stub)",
            source="events_collector",
            note="Would monitor @KRLCommuterline and @PT_Transjakarta",
        )

        return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.NetworkError)),
        reraise=True,
    )
    async def collect_eventbrite_events(self) -> list[CityEvent]:
        """Collect events from Eventbrite for Jakarta.

        Filters for events with expected attendance > 500.

        Returns:
            List of CityEvent objects from Eventbrite.
        """
        started_at = perf_counter()
        events: list[CityEvent] = []

        if not self.settings.eventbrite_api_token:
            LOGGER.warning(
                "Eventbrite token not configured",
                source="events_collector",
            )
            return events

        try:
            # Calculate date range (next 7 days)
            start_date = datetime.now(timezone.utc)
            end_date = start_date + timedelta(days=7)

            response = await self.client.get(
                "https://www.eventbriteapi.com/v3/events/search/",
                headers={
                    "Authorization": f"Bearer {self.settings.eventbrite_api_token}",
                },
                params={
                    "q": "Jakarta",
                    "location.latitude": "-6.2088",
                    "location.longitude": "106.8456",
                    "location.within": "50km",
                    "start_date.range_start": start_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "start_date.range_end": end_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "sort_by": "date",
                },
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()

            for event_data in data.get("events", []):
                try:
                    event = self._parse_eventbrite_event(event_data)
                    if event:
                        events.append(event)
                except Exception as e:
                    LOGGER.warning(
                        "failed to parse eventbrite event",
                        source="events_collector",
                        error=str(e),
                    )

            duration = perf_counter() - started_at
            LOGGER.info(
                "eventbrite collection completed",
                source="events_collector",
                count=len(events),
                duration_ms=int(duration * 1000),
            )

            return events

        except Exception as e:
            LOGGER.exception(
                "eventbrite collection failed",
                source="events_collector",
                error=str(e),
            )
            raise

    def _parse_eventbrite_event(self, data: dict[str, Any]) -> CityEvent | None:
        """Parse an Eventbrite event into a CityEvent.

        Args:
            data: Event data from Eventbrite API.

        Returns:
            CityEvent object or None if invalid.
        """
        try:
            event_id = f"eventbrite_{data.get('id', '')}"
            name = data.get("name", {}).get("text", "")
            description = data.get("description", {}).get("text", "")[:500]

            # Parse venue information
            venue = data.get("venue", {})
            address = venue.get("address", {})
            lat = address.get("latitude")
            lon = address.get("longitude")

            # Parse start time
            start_str = data.get("start", {}).get("utc", "")
            try:
                start_time = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                start_time = datetime.now(timezone.utc)

            # Parse end time
            end_str = data.get("end", {}).get("utc", "")
            try:
                end_time = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                end_time = start_time + timedelta(hours=3)

            # Estimate attendance (capacity or ticket availability)
            capacity = data.get("capacity", 0)
            expected_attendance = int(capacity) if capacity else None

            # Filter for larger events only
            if expected_attendance and expected_attendance < 500:
                return None

            # Determine event type
            category = data.get("category", {}).get("name", "").lower()
            subcategory = data.get("subcategory", {}).get("name", "").lower()

            event_type = "other"
            if "music" in category or "concert" in name.lower():
                event_type = "concert"
            elif "sport" in category or "sports" in name.lower():
                event_type = "sports"
            elif "religion" in category or "religious" in subcategory:
                event_type = "religious"

            # Build event dict for severity classification
            event_dict = {
                "event_type": event_type,
                "expected_attendance": expected_attendance,
            }
            severity = self._classify_event_severity(event_dict)

            return CityEvent(
                event_id=event_id,
                title=name,
                description=description,
                event_type=event_type,
                severity=severity,
                start_time=start_time,
                end_time=end_time,
                location_name=address.get("localized_address_display", "Jakarta"),
                lat=lat,
                lon=lon,
                expected_attendance=expected_attendance,
                source="eventbrite",
            )

        except Exception as e:
            LOGGER.warning(
                "failed to parse eventbrite event",
                source="events_collector",
                error=str(e),
            )
            return None

    async def _upsert_events(self, events: list[CityEvent]) -> list[CityEvent]:
        """Upsert events to database.

        Updates existing events or inserts new ones.

        Args:
            events: List of CityEvent objects to upsert.

        Returns:
            List of upserted events.
        """
        upserted: list[CityEvent] = []

        async with self.db_manager.get_db_session() as session:
            from sqlalchemy import select

            for event in events:
                # Check if event exists
                stmt = select(CityEvent).where(
                    CityEvent.event_id == event.event_id
                )
                result = await session.execute(stmt)
                existing = result.scalar_one_or_none()

                if existing:
                    # Update existing event
                    existing.title = event.title
                    existing.description = event.description
                    existing.event_type = event.event_type
                    existing.severity = event.severity
                    existing.start_time = event.start_time
                    existing.end_time = event.end_time
                    existing.location_name = event.location_name
                    existing.lat = event.lat
                    existing.lon = event.lon
                    existing.expected_attendance = event.expected_attendance
                else:
                    # Insert new event
                    session.add(event)

                upserted.append(event)

        LOGGER.info(
            "events upserted",
            source="events_collector",
            count=len(upserted),
        )

        return upserted

    async def update_events(self) -> list[CityEvent]:
        """Run all event collectors and upsert to database.

        This is the main entry point for daily event collection.

        Returns:
            List of all collected and upserted events.
        """
        started_at = perf_counter()
        all_events: list[CityEvent] = []

        # Collect public holidays (once per year)
        year = datetime.now(timezone.utc).year
        holidays = await self.collect_public_holidays(year)
        all_events.extend(holidays)

        # Collect transit disruptions
        disruptions = await self.collect_transit_disruptions()
        all_events.extend(disruptions)

        # Collect Eventbrite events
        try:
            eventbrite = await self.collect_eventbrite_events()
            all_events.extend(eventbrite)
        except Exception as e:
            LOGGER.warning(
                "eventbrite collection failed, continuing",
                source="events_collector",
                error=str(e),
            )

        # Upsert all events
        upserted = await self._upsert_events(all_events)

        duration = perf_counter() - started_at
        LOGGER.info(
            "event update completed",
            source="events_collector",
            total_events=len(upserted),
            duration_ms=int(duration * 1000),
        )

        return upserted

    async def start_scheduler(self) -> None:
        """Start the APScheduler for daily collection.

        Runs at 00:01 WIB (UTC+7) every day.
        """
        # Schedule at 00:01 WIB (17:01 UTC)
        self.scheduler.add_job(
            self.update_events,
            trigger=CronTrigger(hour=17, minute=1),  # 00:01 WIB
            id="daily_event_collection",
            replace_existing=True,
        )

        self.scheduler.start()
        LOGGER.info(
            "events collector scheduler started",
            source="events_collector",
            schedule="00:01 WIB daily",
        )

        # Run initial collection
        await self.update_events()

    async def stop(self) -> None:
        """Stop the collector and close resources."""
        self.scheduler.shutdown()
        await self.client.aclose()
        LOGGER.info(
            "events collector stopped",
            source="events_collector",
            status="closed",
        )

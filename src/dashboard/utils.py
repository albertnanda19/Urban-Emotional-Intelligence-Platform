"""Utility functions for UEIP dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

# WIB is UTC+7
WIB_OFFSET = timedelta(hours=7)

# Day names in Indonesian
DAY_NAMES = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

# Month names in Indonesian
MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}


def format_wib(dt: datetime | str | None) -> str:
    """Convert UTC datetime to WIB formatted string.

    Args:
        dt: Datetime object or ISO string (assumed UTC).

    Returns:
        Formatted string: "Senin, 15 Jan 2024 · 14:30 WIB"
    """
    if dt is None:
        return "Unknown"

    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))

    # Convert to WIB
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    wib_time = dt + WIB_OFFSET

    day_name = DAY_NAMES.get(wib_time.weekday(), "Unknown")
    month_name = MONTH_NAMES.get(wib_time.month, "Unknown")

    return f"{day_name}, {wib_time.day} {month_name} {wib_time.year} · {wib_time.strftime('%H:%M')} WIB"


def score_to_stress_level(score: float) -> str:
    """Map mood score to Indonesian stress level label.

    Args:
        score: Mood score 0-100.

    Returns:
        Indonesian stress level label.
    """
    if score < 35:
        return "Kritis"
    elif score < 45:
        return "Stres Tinggi"
    elif score < 50:
        return "Waspada"
    elif score < 55:
        return "Normal"
    elif score < 65:
        return "Baik"
    else:
        return "Sangat Baik"


def score_to_color(score: float) -> str:
    """Get hex color for mood score.

    Args:
        score: Mood score 0-100.

    Returns:
        Hex color string.
    """
    if score < 35:
        return "#E24B4A"
    elif score < 45:
        return "#EF9F27"
    elif score < 55:
        return "#F0C040"
    elif score < 65:
        return "#97C459"
    else:
        return "#1D9E75"


def compute_delta(current: float, previous: float) -> tuple[float, str]:
    """Compute score delta with Indonesian label.

    Args:
        current: Current score.
        previous: Previous score.

    Returns:
        Tuple of (delta value, label).
    """
    delta = current - previous

    if delta > 1:
        return delta, "↑ Membaik"
    elif delta < -1:
        return delta, "↓ Memburuk"
    else:
        return delta, "→ Stabil"


def truncate_text(text: str, max_len: int = 100) -> str:
    """Truncate text with ellipsis.

    Args:
        text: Text to truncate.
        max_len: Maximum length.

    Returns:
        Truncated text.
    """
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


def indonesian_number_format(n: int | float) -> str:
    """Format large numbers in Indonesian style.

    Args:
        n: Number to format.

    Returns:
        Formatted string: 1500 → "1,5 rb", 1500000 → "1,5 jt"
    """
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.1f} M".replace(".", ",")
    elif n >= 1_000_000:
        return f"{n/1_000_000:.1f} jt".replace(".", ",")
    elif n >= 1_000:
        return f"{n/1_000:.1f} rb".replace(".", ",")
    else:
        return str(int(n))


def format_minutes_ago(minutes: int) -> str:
    """Format minutes ago in Indonesian.

    Args:
        minutes: Minutes ago.

    Returns:
        Formatted string.
    """
    if minutes < 1:
        return "Baru saja"
    elif minutes < 60:
        return f"{minutes} menit lalu"
    elif minutes < 120:
        return "1 jam lalu"
    else:
        hours = minutes // 60
        return f"{hours} jam lalu"

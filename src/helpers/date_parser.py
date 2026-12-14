"""Date parsing and normalization helpers."""

from datetime import date, datetime
from typing import Optional

DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d %B %Y",
    "%d %b %Y",
)


def parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse a date string in common healthcare/insurance formats into a date object."""
    if not date_str:
        return None
    cleaned = " ".join(date_str.strip().split())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def normalize_date_iso(date_str: Optional[str]) -> Optional[str]:
    """Normalize a recognized date string to ISO-8601 (YYYY-MM-DD)."""
    parsed = parse_date(date_str)
    return parsed.isoformat() if parsed else None

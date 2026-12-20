"""Local Gregorian calendar and year arithmetic helpers."""

import re
from datetime import date

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def parse_date(date_text: str) -> date:
    """Parse common English/Gregorian date formats (ISO, Month DD YYYY, DD Month YYYY)."""
    cleaned = date_text.strip().replace(",", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", cleaned)
    if iso:
        year, month, day = map(int, iso.groups())
        return date(year, month, day)
    month_first = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})\s+(\d{4})", cleaned)
    if month_first:
        month_name, day_s, year_s = month_first.groups()
        month = MONTHS.get(month_name.lower())
        if month is None:
            raise ValueError(f"Unknown month name: {month_name!r}")
        return date(int(year_s), month, int(day_s))
    day_first = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})", cleaned)
    if day_first:
        day_s, month_name, year_s = day_first.groups()
        month = MONTHS.get(month_name.lower())
        if month is None:
            raise ValueError(f"Unknown month name: {month_name!r}")
        return date(int(year_s), month, int(day_s))
    raise ValueError(f"Unrecognized date format: {date_text!r}")


def day_of_week(date_text: str) -> str:
    """Return the English weekday name (e.g. 'Wednesday') for a Gregorian calendar date."""
    return parse_date(date_text).strftime("%A")


def year_offset(year: int, offset: int = 1) -> int:
    """Return the year `offset` years after (or before, if offset is negative) the given year."""
    return int(year) + int(offset)

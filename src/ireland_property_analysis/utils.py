import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil import parser as date_parser

from ireland_property_analysis.exceptions import PropertyRawDataValidationError


def find_project_root() -> Path:
    """Find and return the project root directory."""
    start_dirs = (Path(__file__).resolve().parent, Path.cwd().resolve())
    for start_dir in start_dirs:
        for directory in (start_dir, *start_dir.parents):
            if (directory / "pyproject.toml").is_file():
                return directory

    searched_from = ", ".join(str(path) for path in start_dirs)
    raise FileNotFoundError(f"Could not find project root from {searched_from}")


def detect_file_encoding(path: str | Path) -> str:
    """Detect the encoding of a file."""
    from charset_normalizer import from_path

    match = from_path(path).best()
    return match.encoding if match else "utf-8"


def parse_currency(price_str: str | None) -> Decimal:
    """Parse a currency string into a Decimal amount."""
    if price_str is None:
        return Decimal(0)
    # Remove any characters that are not digits or decimal points
    cleaned_price = re.sub(r"[^0-9.]", "", price_str)
    return Decimal(cleaned_price)


def adjust_price_for_vat(price: Decimal, vat_exclusive: bool) -> Decimal:
    """Add VAT to an exclusive price; leave an inclusive price unchanged."""
    if vat_exclusive:
        return price * Decimal("1.135")  # Apply VAT (assuming 13.5% VAT rate)
    return price


def parse_yes_no(value: object, *, default: bool) -> bool:
    """Parse a case-insensitive boolean value, using ``default`` when missing."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool | np.bool_):
        return bool(value)
    normalized = str(value).strip().casefold()
    if normalized in {"yes", "true", "1", "1.0"}:
        return True
    if normalized in {"no", "false", "0", "0.0"}:
        return False
    raise ValueError(f"Unrecognised boolean value: {value!r}")


def parse_optional_yes_no(value: object) -> bool | None:
    """Return ``None`` for missing or unrecognised boolean values."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return parse_yes_no(value, default=False)
    except ValueError:
        return None


def parse_area_sqm(raw_area: str) -> Decimal:
    """Read the first area value from a size description."""
    if not raw_area:
        raise PropertyRawDataValidationError("area specification must not be None or empty")

    # Use regex to find the first occurrence of a number (integer or decimal)
    match = re.search(r"[0-9]+\.?[0-9]*", raw_area)
    if match:
        return Decimal(match.group())
    raise PropertyRawDataValidationError("Invalid area specification")


def derive_price_per_sq_m(price: str | Decimal, size_description: str) -> Decimal:
    """Divide a listing price by the area in its size description.

    ``price`` must already be VAT-inclusive; call :func:`adjust_price_for_vat`
    first when it is not. Keeping VAT out of here means a caller can never apply
    it twice.
    """
    gross_price = price if isinstance(price, Decimal) else parse_currency(str(price))
    return gross_price / parse_area_sqm(size_description)


def parse_sale_date(value: object) -> pd.Timestamp:
    """Parse a sale date, accepting ISO first and ``dd/mm/yyyy`` second."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("missing date")
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        raise ValueError("missing date")
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        return pd.Timestamp(value)
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", stripped):
            return pd.Timestamp(stripped)
        return pd.Timestamp(date_parser.parse(stripped, dayfirst=True).date())
    raise ValueError("invalid date")

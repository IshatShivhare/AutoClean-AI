"""Number and text formatting shared by the report templates and charts."""

from __future__ import annotations

import math


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def fmt_int(value) -> str:
    return f"{int(value):,}" if _finite(value) else "—"


def fmt_num(value, digits: int = 3) -> str:
    """Compact, readable number: 1,284 · 12.9K · 4.2M · 0.0123."""
    if not _finite(value):
        return "—"
    number = float(value)
    magnitude = abs(number)
    if magnitude >= 1e9:
        return f"{number / 1e9:.{digits - 1}g}B"
    if magnitude >= 1e6:
        return f"{number / 1e6:.{digits - 1}g}M"
    if magnitude >= 1e4:
        return f"{number / 1e3:.{digits}g}K"
    if number.is_integer():
        return f"{int(number):,}"
    if magnitude >= 100:
        return f"{number:,.1f}"
    return f"{number:.{digits}g}"


def fmt_metric(value, digits: int = 3) -> str:
    """Model scores with a fixed number of decimals so columns line up."""
    return f"{float(value):.{digits}f}" if _finite(value) else "—"


def fmt_pct(value, digits: int = 0) -> str:
    """0.123 -> '12%'; tiny non-zero shares show as '<1%'."""
    if not _finite(value):
        return "—"
    share = float(value)
    if 0 < share < 0.01 and digits == 0:
        return "<1%"
    return f"{share * 100:.{digits}f}%"


def fmt_bytes(value) -> str:
    if not _finite(value):
        return "—"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def truncate(text: str, limit: int = 24) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"

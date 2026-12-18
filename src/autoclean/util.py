"""Small helpers shared across modules."""

from __future__ import annotations

_UNITS = ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))


def compact_number(number: float, *, threshold: float = 1e4) -> str:
    """Readable short form: 12900 -> '12.9K', 999999 -> '1M', 1284 -> '1,284', 0.0123 -> '0.0123'."""
    number = float(number)
    magnitude = abs(number)
    if magnitude >= threshold:
        for index, (size, suffix) in enumerate(_UNITS):
            if magnitude < size:
                continue
            value = round(number / size, 1)
            if abs(value) >= 1000 and index > 0:  # 999,999 rounds to 1000K: use the next unit
                size, suffix = _UNITS[index - 1]
                value = round(number / size, 1)
            return f"{value:.1f}".rstrip("0").rstrip(".") + suffix
    if number.is_integer():
        return f"{int(number):,}"
    if magnitude >= 100:
        return f"{number:,.1f}"
    return f"{number:.3g}"

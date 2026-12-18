"""Cleaning operations.

Every operation takes a DataFrame and returns a new DataFrame; the input is
never modified. Missing values stay missing unless the operation is meant to
fill or drop them.

This module only imports ``re``, ``numpy`` and ``pandas`` so that it can be
copied verbatim into exported cleaning scripts.
"""

import re

import numpy as np
import pandas as pd

DEFAULT_PLACEHOLDERS = (
    "",
    "-",
    "--",
    "?",
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "nil",
    "missing",
    "unknown",
    "undefined",
    "#n/a",
)

_TRUE_WORDS = {"true", "t", "yes", "y", "1", "on"}
_FALSE_WORDS = {"false", "f", "no", "n", "0", "off"}
_NUMBER_DECORATION = re.compile(r"[\s%'$€£¥₹₩₽¢]")
_CURRENCY_CODE = re.compile(r"^[A-Z]{3}(?=[\d.,+\-])|(?<=[\d.,])[A-Z]{3}$")
_PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_COMMA_DECIMAL = re.compile(r"^[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+),(\d+)$")
_DOT_DECIMAL = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.(\d+)$")


# ----------------------------------------------------------------- helpers


def is_missing(value):
    """True for None, NaN, NaT and pd.NA (containers are never missing)."""
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def is_text(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def normalize_label(value):
    """Lower-case and drop everything but letters and digits: 'U.S.A.' -> 'usa'."""
    return re.sub(r"[\W_]+", "", str(value).casefold())


def _bare_number_text(value):
    text = str(value).strip()
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1]
    return _CURRENCY_CODE.sub("", _NUMBER_DECORATION.sub("", text)), negative


def parse_number(value, decimal="."):
    """Parse '$1,250.50', '(30)', '45%', 'USD 7', ' 7 ' into floats.

    ``decimal`` is the decimal mark: with "," the value '1.234,50' reads as
    1234.5. Only currency symbols/codes, thousands separators, percent signs and
    spaces are removed; anything else (for example 'City12' or '12kg') becomes NaN.
    """
    if is_missing(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text, negative = _bare_number_text(value)
    # Drop thousands separators, then make the decimal mark a point.
    text = text.replace(".", "").replace(",", ".") if decimal == "," else text.replace(",", "")
    if not _PLAIN_NUMBER.match(text):
        return np.nan
    number = float(text)
    return -abs(number) if negative else number


def detect_decimal(values):
    """Return the decimal mark used by text numbers: '.', ',' or None if both appear.

    Only unambiguous values count: '3,50' or '1.234,5' mean a decimal comma,
    '2.5' or '1,234.5' mean a decimal point. '1,234' could be either and is ignored.
    """
    comma = point = 0
    for value in values:
        if not isinstance(value, str):
            continue
        text, _ = _bare_number_text(value)
        match = _COMMA_DECIMAL.match(text)
        if match and (len(match.group(1)) != 3 or "." in text):
            comma += 1
            continue
        match = _DOT_DECIMAL.match(text)
        if match and (len(match.group(1)) != 3 or "," in text):
            point += 1
    if comma and point:
        return None
    return "," if comma else "."


def numbers_from_text(series):
    """Parse a text column into floats, detecting whether it uses decimal commas."""
    sample = series.dropna().drop_duplicates().head(5000).tolist()
    decimal = detect_decimal(sample) or "."
    return series.map(lambda v: parse_number(v, decimal))


def _require_number(series, operation):
    if not is_number(series):
        raise TypeError(
            f"'{operation}' needs a numeric column, but '{series.name}' holds "
            f"{series.dtype} values. Convert it to numbers first."
        )


def _float_if_needed(series, *values):
    """Integer columns cannot hold fractional fill values or bounds; use floats then."""
    if pd.api.types.is_integer_dtype(series) and any(
        not float(v).is_integer() for v in values if v is not None and not is_missing(v)
    ):
        return series.astype("float64")
    return series


def _with_column(df, column, values):
    out = df.copy()
    out[column] = values
    return out


def _map_text(series, func):
    return series.map(lambda v: func(v) if isinstance(v, str) else v)


# -------------------------------------------------------- dataset structure


def drop_duplicates(df, column=None):
    """Remove rows that are exact copies of an earlier row."""
    return df.drop_duplicates()


def drop_column(df, column):
    """Remove the column entirely."""
    return df.drop(columns=[column])


# -------------------------------------------------------------------- text


def replace_placeholders(df, column, tokens=None):
    """Turn placeholder text such as 'N/A', '-', '?' or 'unknown' into real missing values."""
    series = df[column]
    if not is_text(series):
        return df
    wanted = {
        str(t).strip().casefold() for t in (DEFAULT_PLACEHOLDERS if tokens is None else tokens)
    }
    keys = series.map(lambda v: None if is_missing(v) else str(v).strip().casefold())
    return _with_column(df, column, series.where(~keys.isin(wanted)))


def strip_whitespace(df, column):
    """Trim leading/trailing spaces and collapse repeated inner spaces."""
    series = df[column]
    if not is_text(series):
        return df
    return _with_column(df, column, _map_text(series, lambda v: re.sub(r"\s+", " ", v).strip()))


def change_case(df, column, case="lower"):
    """Change text to lower, upper, title or sentence case."""
    funcs = {"lower": str.lower, "upper": str.upper, "title": str.title, "sentence": str.capitalize}
    if case not in funcs:
        raise ValueError(f"Unknown case '{case}'. Use one of: {', '.join(funcs)}")
    series = df[column]
    if not is_text(series):
        return df
    return _with_column(df, column, _map_text(series, funcs[case]))


def map_values(df, column, mapping, match="normalized"):
    """Replace values using a mapping of {from: to}.

    With match='normalized', keys match regardless of case, spaces and
    punctuation, so 'USA' also matches 'u.s.a.' and ' Usa '.
    """
    if isinstance(mapping, dict):
        pairs = list(mapping.items())
    else:
        pairs = [(item["from"], item["to"]) for item in mapping]
    exact = {str(source): target for source, target in pairs}
    normalized = {}
    if match == "normalized":
        for source, target in pairs:
            key = normalize_label(source)
            if key:
                normalized.setdefault(key, target)
    elif match != "exact":
        raise ValueError("match must be 'normalized' or 'exact'")

    def convert(value):
        if is_missing(value):
            return value
        text = str(value)
        if text in exact:
            return exact[text]
        if normalized:
            return normalized.get(normalize_label(text), value)
        return value

    return _with_column(df, column, df[column].map(convert))


# ------------------------------------------------------------------- types


def to_numeric(df, column, decimal="."):
    """Convert text such as '$1,200.50' to numbers; unparseable values become missing."""
    series = df[column]
    if is_number(series):
        return df
    numbers = series.map(lambda v: parse_number(v, decimal))
    return _with_column(df, column, pd.to_numeric(numbers, errors="coerce"))


def to_integer(df, column, decimal="."):
    """Convert to whole numbers (rounded), keeping missing values as missing."""
    series = df[column]
    numbers = series if is_number(series) else series.map(lambda v: parse_number(v, decimal))
    numbers = pd.to_numeric(numbers, errors="coerce").astype("float64")
    return _with_column(df, column, numbers.round().astype("Int64"))


def to_datetime(df, column, unit=None, dayfirst=False):
    """Parse dates in mixed formats, or epoch numbers when unit is 's' or 'ms'."""
    series = df[column]
    if unit in ("s", "ms"):
        numbers = pd.to_numeric(series.map(parse_number), errors="coerce")
        return _with_column(df, column, pd.to_datetime(numbers, unit=unit, errors="coerce"))
    if unit is not None:
        raise ValueError("unit must be 's', 'ms' or empty")
    if pd.api.types.is_datetime64_any_dtype(series):
        return df
    text = series.map(lambda v: v if is_missing(v) else str(v).strip())
    try:
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=dayfirst)
    except (ValueError, TypeError):
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
    return _with_column(df, column, parsed)


def to_boolean(df, column):
    """Map yes/no, true/false, 1/0 style values to True/False."""

    def convert(value):
        if is_missing(value):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return bool(value) if value in (0, 1) else pd.NA
        word = str(value).strip().casefold()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
        return pd.NA

    return _with_column(df, column, df[column].map(convert).astype("boolean"))


# ---------------------------------------------------------- missing values


def fill_mean(df, column):
    """Fill missing values with the column average."""
    series = df[column]
    _require_number(series, "fill_mean")
    value = series.mean()
    if is_missing(value):
        return df
    return _with_column(df, column, _float_if_needed(series, value).fillna(value))


def fill_median(df, column):
    """Fill missing values with the column median (robust to outliers)."""
    series = df[column]
    _require_number(series, "fill_median")
    value = series.median()
    if is_missing(value):
        return df
    return _with_column(df, column, _float_if_needed(series, value).fillna(value))


def fill_mode(df, column):
    """Fill missing values with the most frequent value."""
    series = df[column]
    modes = series.mode(dropna=True)
    if modes.empty:
        return df
    value = modes.iloc[0]
    return _with_column(df, column, _float_if_needed(series, value).fillna(value))


def fill_constant(df, column, value):
    """Fill missing values with a fixed value (converted to the column's type)."""
    series = df[column]
    if is_number(series):
        number = parse_number(value)
        if is_missing(number):
            raise ValueError(f"'{value}' is not a number, but '{column}' is numeric.")
        series = _float_if_needed(series, number)
        value = int(number) if pd.api.types.is_integer_dtype(series) else number
    elif pd.api.types.is_datetime64_any_dtype(series):
        value = pd.to_datetime(value)
    elif pd.api.types.is_bool_dtype(series):
        word = str(value).strip().casefold()
        if word not in _TRUE_WORDS and word not in _FALSE_WORDS:
            raise ValueError(
                f"'{column}' holds true/false values; fill with true or false, not '{value}'."
            )
        value = word in _TRUE_WORDS
    else:
        value = str(value)
    return _with_column(df, column, series.fillna(value))


def fill_forward(df, column):
    """Fill each missing value with the previous value in the column."""
    return _with_column(df, column, df[column].ffill())


def fill_backward(df, column):
    """Fill each missing value with the next value in the column."""
    return _with_column(df, column, df[column].bfill())


def drop_missing_rows(df, column):
    """Remove rows where this column is missing."""
    return df[df[column].notna()]


# ---------------------------------------------------------------- outliers


def _iqr_bounds(series, factor):
    values = series.dropna().astype("float64")
    if values.empty:
        return None, None
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = q3 - q1
    return q1 - factor * spread, q3 + factor * spread


def cap_outliers_iqr(df, column, factor=1.5):
    """Clip values outside [Q1 - factor*IQR, Q3 + factor*IQR] to those limits."""
    series = df[column]
    _require_number(series, "cap_outliers_iqr")
    low, high = _iqr_bounds(series, factor)
    if low is None:
        return df
    series = _float_if_needed(series, low, high)
    return _with_column(df, column, series.clip(lower=low, upper=high))


def remove_outliers_iqr(df, column, factor=1.5):
    """Remove rows whose value is outside [Q1 - factor*IQR, Q3 + factor*IQR]."""
    series = df[column]
    _require_number(series, "remove_outliers_iqr")
    low, high = _iqr_bounds(series, factor)
    if low is None:
        return df
    keep = series.isna() | series.between(low, high)
    return df[keep.astype(bool)]


def remove_outliers_zscore(df, column, threshold=3.0):
    """Remove rows more than `threshold` standard deviations from the mean."""
    series = df[column]
    _require_number(series, "remove_outliers_zscore")
    values = series.astype("float64")
    std = values.std()
    if is_missing(std) or std == 0:
        return df
    z = (values - values.mean()).abs() / std
    keep = values.isna() | (z <= threshold)
    return df[keep.astype(bool)]

"""Reading and writing tabular data.

All formats end up as a pandas DataFrame. Between pipeline steps data is stored
as Parquet so that column types (numbers, dates, booleans) survive.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DELIMITED = frozenset({"csv", "tsv", "txt"})
EXCEL = frozenset({"xlsx", "xls"})
JSON_LINES = frozenset({"jsonl", "ndjson"})
SEMI_STRUCTURED = frozenset({"json", "xml"})
SUPPORTED_EXTENSIONS = DELIMITED | EXCEL | JSON_LINES | SEMI_STRUCTURED | {"parquet"}

_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
_DELIMITERS = (",", ";", "\t", "|")


class UnsupportedFormatError(ValueError):
    """The file extension is not one AutoClean can read."""


class DataLoadError(ValueError):
    """The file could not be parsed into a table."""


def extension_of(name: str | Path) -> str:
    return Path(name).suffix.lower().lstrip(".")


def detect_format(path: str | Path) -> str:
    """Return one of: delimited, excel, jsonl, json, xml, parquet."""
    ext = extension_of(path)
    if ext in DELIMITED:
        return "delimited"
    if ext in EXCEL:
        return "excel"
    if ext in JSON_LINES:
        return "jsonl"
    if ext in SEMI_STRUCTURED:
        return ext
    if ext == "parquet":
        return "parquet"
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise UnsupportedFormatError(f"Unsupported file type '.{ext}'. Supported: {supported}")


def is_semi_structured(path: str | Path) -> bool:
    return detect_format(path) in SEMI_STRUCTURED


def sniff_delimiter(text: str) -> str:
    """Pick the delimiter that appears most often in the header line (quotes ignored)."""
    header = next((line for line in text.splitlines() if line.strip()), "")
    counts = dict.fromkeys(_DELIMITERS, 0)
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        elif not in_quotes and char in counts:
            counts[char] += 1
    best = max(_DELIMITERS, key=lambda d: counts[d])
    return best if counts[best] > 0 else ","


def _read_delimited(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    if not raw.strip():
        raise DataLoadError("The file is empty.")
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            text_head = raw[:65536].decode(
                encoding, errors="strict" if len(raw) <= 65536 else "ignore"
            )
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        sep = "\t" if extension_of(path) == "tsv" else sniff_delimiter(text_head)
        try:
            return pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataLoadError(f"Could not parse the file as a table: {exc}") from exc
    raise DataLoadError(f"Could not decode the file text: {last_error}")


def _read_json_lines(path: Path) -> pd.DataFrame:
    from autoclean.semistructured import records_to_frame

    records = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataLoadError(f"Line {number} is not valid JSON: {exc.msg}") from exc
    if not records:
        raise DataLoadError("The file contains no records.")
    return records_to_frame(records)


def read_table(path: str | Path, record_path: str | None = None) -> pd.DataFrame:
    """Load ``path`` into a DataFrame.

    JSON and XML need a ``record_path`` (see :mod:`autoclean.semistructured`).
    """
    path = Path(path)
    fmt = detect_format(path)
    try:
        if fmt == "delimited":
            df = _read_delimited(path)
        elif fmt == "excel":
            df = pd.read_excel(path, sheet_name=0)
        elif fmt == "jsonl":
            df = _read_json_lines(path)
        elif fmt == "parquet":
            df = pd.read_parquet(path)
        else:
            from autoclean.semistructured import flatten

            if record_path is None:
                raise DataLoadError(f"{fmt.upper()} files need a record path to flatten.")
            df = flatten(path, record_path)
    except (DataLoadError, UnsupportedFormatError):
        raise
    except ValueError as exc:
        raise DataLoadError(str(exc)) from exc
    return tidy_columns(df)


def tidy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names non-empty, unique strings (needed for Parquet and the UI)."""
    names: list[str] = []
    seen: dict[str, int] = {}
    for position, column in enumerate(df.columns):
        name = str(column).strip() or f"column_{position + 1}"
        if name.startswith("Unnamed: ") and df[column].isna().all():
            name = f"column_{position + 1}"
        base = name
        while name in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        seen.setdefault(name, 0)
        names.append(name)
    if names != list(df.columns):
        df = df.copy()
        df.columns = names
    return df


def _arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Turn object columns that mix types (e.g. numbers and text) into text."""
    import pyarrow as pa

    fixed = None
    for column in df.columns:
        series = df[column]
        if series.dtype != object:
            continue
        try:
            pa.array(series, from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
            if fixed is None:
                fixed = df.copy()
            fixed[column] = series.map(lambda v: v if _is_missing(v) else str(v)).astype(object)
    return df if fixed is None else fixed


def _is_missing(value: object) -> bool:
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def save_frame(df: pd.DataFrame, path: str | Path) -> None:
    """Store a DataFrame as Parquet, keeping column types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _arrow_safe(tidy_columns(df)).to_parquet(path, index=False)


def load_frame(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)

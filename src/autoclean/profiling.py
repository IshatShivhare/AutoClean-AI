"""Exploratory profile of a table: column kinds, missing values, distributions and issues.

The profile drives the EDA report, the rule-based cleaning suggestions and the
(optional) AI prompts. Heavy statistics are computed on a sample for big tables.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter, defaultdict
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from autoclean.cleaning.ops import (
    DEFAULT_PLACEHOLDERS,
    detect_decimal,
    is_missing,
    is_number,
    is_text,
    normalize_label,
    parse_number,
)
from autoclean.util import compact_number

ColumnKindName = Literal[
    "numeric", "categorical", "text", "datetime", "boolean", "identifier", "empty", "constant"
]
Inferred = Literal["numeric", "datetime", "epoch_s", "epoch_ms", "boolean"]

MAX_PROFILE_ROWS = 200_000
_INFER_SAMPLE = 2_000
_TRUE = {"true", "t", "yes", "y", "on"}
_FALSE = {"false", "f", "no", "n", "off"}
_PLACEHOLDERS = {p for p in DEFAULT_PLACEHOLDERS if p}
_ID_SUFFIX = re.compile(r"(?:^|[_\-\s.])(?:id|uuid|guid|key)$", re.IGNORECASE)
_ID_CAMEL = re.compile(r"(?<=[a-z])(?:ID|Id|UUID|GUID|Key)$")
_TIME_NAME = re.compile(r"time|date|timestamp|epoch|(?:^|_)at$|_ts$", re.IGNORECASE)
_DATE_HINT = re.compile(
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE,
)


class Histogram(BaseModel):
    labels: list[str]
    counts: list[int]


class TopValue(BaseModel):
    value: str
    count: int


class NumericSummary(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q1: float | None = None
    q3: float | None = None
    skew: float | None = None
    zeros: int = 0
    negatives: int = 0
    outliers: int = 0
    integers_only: bool = False
    histogram: Histogram | None = None


class DatetimeSummary(BaseModel):
    min: str | None = None
    max: str | None = None
    histogram: Histogram | None = None


class VariantGroup(BaseModel):
    canonical: str
    variants: list[str]
    rows: int


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: ColumnKindName
    count: int
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float
    numeric: NumericSummary | None = None
    datetime: DatetimeSummary | None = None
    top_values: list[TopValue] = Field(default_factory=list)
    avg_length: float | None = None
    inferred: Inferred | None = None
    inferred_ratio: float | None = None
    unparseable_examples: list[str] = Field(default_factory=list)
    unparseable: int = 0
    decimal: Literal[".", ","] = "."
    mixed_decimals: bool = False
    dayfirst: bool = False
    placeholder_count: int = 0
    placeholder_values: list[str] = Field(default_factory=list)
    whitespace_issues: int = 0
    variant_groups: list[VariantGroup] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_numeric_like(self) -> bool:
        return self.kind == "numeric" or self.inferred == "numeric"


class Correlations(BaseModel):
    columns: list[str]
    matrix: list[list[float | None]]


class DatasetProfile(BaseModel):
    rows: int
    columns: int
    memory_bytes: int
    duplicate_rows: int
    missing_cells: int
    missing_pct: float
    kinds: dict[str, int]
    column_profiles: list[ColumnProfile]
    correlations: Correlations | None = None
    sampled_rows: int | None = None
    warnings: list[str] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.column_profiles if c.name == name), None)


# ----------------------------------------------------------------- helpers


def _f(value) -> float | None:
    if value is None or is_missing(value):
        return None
    number = float(value)
    return None if not np.isfinite(number) else round(number, 6)


def looks_like_identifier(name: str) -> bool:
    return bool(
        _ID_SUFFIX.search(name) or _ID_CAMEL.search(name) or name.lower() in {"id", "index"}
    )


def _numeric_histogram(values: pd.Series) -> Histogram | None:
    finite = values[np.isfinite(values)]
    if finite.empty:
        return None
    unique = finite.nunique()
    bins = int(min(20, max(1, unique)))
    counts, edges = np.histogram(finite, bins=bins)
    labels = [
        f"{compact_number(edges[i])}–{compact_number(edges[i + 1])}" for i in range(len(counts))
    ]
    return Histogram(labels=labels, counts=[int(c) for c in counts])


def _numeric_summary(values: pd.Series) -> NumericSummary:
    values = pd.to_numeric(values, errors="coerce").astype("float64").dropna()
    if values.empty:
        return NumericSummary()
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = q3 - q1
    outliers = 0
    if spread > 0:
        outliers = int(((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skew = values.skew() if len(values) > 2 else None
    return NumericSummary(
        min=_f(values.min()),
        max=_f(values.max()),
        mean=_f(values.mean()),
        median=_f(values.median()),
        std=_f(values.std()) if len(values) > 1 else None,
        q1=_f(q1),
        q3=_f(q3),
        skew=_f(skew),
        zeros=int((values == 0).sum()),
        negatives=int((values < 0).sum()),
        outliers=outliers,
        integers_only=bool((values.round() == values).all()),
        histogram=_numeric_histogram(values),
    )


def _datetime_summary(values: pd.Series) -> DatetimeSummary:
    values = values.dropna()
    if values.empty:
        return DatetimeSummary()
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert(None)
    seconds = (values - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    span_days = (values.max() - values.min()).days
    fmt = "%Y" if span_days > 3 * 365 else "%Y-%m" if span_days > 90 else "%Y-%m-%d"
    bins = int(min(20, max(1, seconds.nunique())))
    counts, edges = np.histogram(seconds.astype("float64"), bins=bins)
    labels = [pd.to_datetime(edge, unit="s").strftime(fmt) for edge in edges[:-1]]
    return DatetimeSummary(
        min=values.min().isoformat(),
        max=values.max().isoformat(),
        histogram=Histogram(labels=labels, counts=[int(c) for c in counts]),
    )


def _variant_groups(values: pd.Series) -> list[VariantGroup]:
    counts = values.map(lambda v: re.sub(r"\s+", " ", str(v)).strip()).value_counts()
    if len(counts) > 1_000:
        return []
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for value, count in counts.items():
        key = normalize_label(value)
        if key:
            groups[key].append((str(value), int(count)))
    result = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (-m[1], m[0].islower(), m[0]))
        result.append(
            VariantGroup(
                canonical=members[0][0],
                variants=[m[0] for m in members],
                rows=sum(m[1] for m in members),
            )
        )
    return sorted(result, key=lambda g: -g.rows)


def _infer_text(values: pd.Series, cp: ColumnProfile) -> None:
    """Detect numbers, dates or booleans stored as text."""
    texts = values.map(lambda v: str(v).strip())
    texts = texts[~texts.str.casefold().isin(_PLACEHOLDERS)]
    if texts.empty:
        return
    sample = texts.drop_duplicates()
    if len(sample) > _INFER_SAMPLE:
        sample = sample.sample(_INFER_SAMPLE, random_state=0)

    words = set(sample.str.casefold())
    if words <= (_TRUE | _FALSE | {"1", "0"}) and words & _TRUE and words & _FALSE:
        cp.inferred, cp.inferred_ratio = "boolean", 1.0
        return

    has_digit = sample.str.contains(r"\d", regex=True)
    decimal = detect_decimal(sample.tolist())
    if decimal is None:
        # Both '3,5' and '3.5' appear: converting either way would corrupt some values.
        cp.mixed_decimals = True
        return
    parsed = sample.map(lambda v: parse_number(v, decimal))
    numeric_ok = parsed.notna() & has_digit
    leading_zero_codes = (sample.str.match(r"^0\d") & ~sample.str.contains(r"[.,]")).mean() > 0.5
    ratio = float(numeric_ok.mean())
    if ratio >= 0.9 and not leading_zero_codes:
        cp.inferred, cp.inferred_ratio = "numeric", round(ratio, 3)
        cp.decimal = decimal
        cp.unparseable_examples = sample[~numeric_ok].head(3).tolist()
        all_ok = texts.map(lambda v: parse_number(v, decimal)).notna() & texts.str.contains(
            r"\d", regex=True
        )
        cp.unparseable = int((~all_ok).sum())
        return

    dateish = sample[sample.str.contains(_DATE_HINT)]
    if len(dateish) >= 0.8 * len(sample):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(sample, errors="coerce", format="mixed")
        ratio = float(dates.notna().mean())
        if ratio >= 0.8:
            cp.inferred, cp.inferred_ratio = "datetime", round(ratio, 3)
            cp.unparseable_examples = sample[dates.isna()].head(3).tolist()
            cp.unparseable = int(texts.isin(set(sample[dates.isna()])).sum())
            first = sample.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
            cp.dayfirst = bool((pd.to_numeric(first[0], errors="coerce") > 12).any())


def _infer_epoch(name: str, values: pd.Series, cp: ColumnProfile) -> None:
    if not _TIME_NAME.search(name) or values.empty:
        return
    numbers = values.astype("float64")
    if not (numbers.round() == numbers).all():
        return
    low, high = numbers.min(), numbers.max()
    if low >= 1e9 and high <= 4.2e9:
        cp.inferred, cp.inferred_ratio = "epoch_s", 1.0
    elif low >= 1e12 and high <= 4.2e12:
        cp.inferred, cp.inferred_ratio = "epoch_ms", 1.0


def _kind(name: str, series: pd.Series, non_missing: pd.Series, cp: ColumnProfile) -> str:
    if cp.count == 0:
        return "empty"
    if cp.unique == 1:
        return "constant"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    mostly_unique = cp.unique >= 0.95 * cp.count
    id_named = looks_like_identifier(name) and cp.unique >= 0.9 * cp.count
    if is_number(series):
        integral = bool((non_missing.round() == non_missing).all())
        return "identifier" if id_named and integral else "numeric"
    if id_named and cp.count >= 10:
        return "identifier"
    if cp.avg_length and (cp.avg_length > 40 or (cp.unique_pct > 0.5 and cp.avg_length > 25)):
        return "text"
    if mostly_unique and cp.count >= 50 and (cp.avg_length or 0) > 3:
        return "identifier" if looks_like_identifier(name) else "text"
    return "categorical"


def _warnings(cp: ColumnProfile) -> list[str]:
    out = []
    if cp.kind == "empty":
        return ["Column is empty"]
    if cp.kind == "constant":
        out.append("Same value in every row")
    if cp.inferred == "numeric":
        out.append("Numbers stored as text" + (" (decimal commas)" if cp.decimal == "," else ""))
    elif cp.inferred == "datetime":
        out.append("Dates stored as text")
    elif cp.inferred in ("epoch_s", "epoch_ms"):
        out.append("Looks like Unix timestamps")
    elif cp.inferred == "boolean":
        out.append("Yes/no values stored as text")
    if cp.mixed_decimals:
        out.append("Mixed decimal marks (both 3,5 and 3.5 style)")
    if cp.placeholder_count:
        out.append(f"{cp.placeholder_count} placeholder value(s)")
    if cp.whitespace_issues:
        out.append(f"{cp.whitespace_issues} value(s) with extra spaces")
    if cp.variant_groups:
        out.append(f"{len(cp.variant_groups)} label(s) spelled several ways")
    if cp.numeric and cp.numeric.outliers and cp.kind != "identifier" and cp.unique > 10:
        out.append(f"{cp.numeric.outliers} outlier(s)")
    if cp.numeric and cp.numeric.skew is not None and abs(cp.numeric.skew) > 2:
        out.append("Highly skewed")
    return out


# ------------------------------------------------------------------ profile


def profile_column(name: str, series: pd.Series, total_rows: int) -> ColumnProfile:
    non_missing = series.dropna()
    count = len(non_missing)
    try:
        unique = int(non_missing.nunique())
    except TypeError:
        unique = int(non_missing.map(str).nunique())
    cp = ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        kind="categorical",
        count=count,
        missing=int(total_rows - count) if total_rows else 0,
        missing_pct=round((total_rows - count) / total_rows, 4) if total_rows else 0.0,
        unique=unique,
        unique_pct=round(unique / count, 4) if count else 0.0,
    )
    text_column = is_text(series)
    if text_column and count:
        strings = non_missing.map(str)
        cp.avg_length = round(float(strings.str.len().mean()), 2)
        stripped = strings.str.strip().str.casefold()
        placeholder_mask = stripped.isin(_PLACEHOLDERS)
        cp.placeholder_count = int(placeholder_mask.sum())
        cp.placeholder_values = sorted(set(strings[placeholder_mask].str.strip()))[:10]
        cp.whitespace_issues = int(
            (strings != strings.map(lambda v: re.sub(r"\s+", " ", v).strip())).sum()
        )

    cp.kind = _kind(name, series, non_missing, cp)

    if cp.kind in ("empty",):
        cp.warnings = _warnings(cp)
        return cp
    if is_number(series):
        cp.numeric = _numeric_summary(non_missing)
        _infer_epoch(name, non_missing, cp)
    elif pd.api.types.is_datetime64_any_dtype(series):
        cp.datetime = _datetime_summary(non_missing)
    elif text_column and cp.kind not in ("identifier", "constant"):
        _infer_text(non_missing, cp)
        if cp.inferred == "numeric":
            cp.numeric = _numeric_summary(non_missing.map(lambda v: parse_number(v, cp.decimal)))
        elif cp.inferred == "datetime":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(
                    non_missing.map(lambda v: str(v).strip()),
                    errors="coerce",
                    format="mixed",
                    dayfirst=cp.dayfirst,
                )
            if parsed.notna().any():
                cp.datetime = _datetime_summary(parsed)
        elif cp.inferred is None and cp.kind in ("categorical", "text"):
            cp.variant_groups = _variant_groups(non_missing)

    if cp.kind in ("categorical", "boolean", "constant") or (
        cp.kind in ("text", "identifier") and count
    ):
        top = non_missing.map(str).value_counts().head(10)
        cp.top_values = [TopValue(value=str(k), count=int(v)) for k, v in top.items()]
    elif cp.kind == "numeric" and cp.unique <= 20:
        top = non_missing.value_counts().head(10)
        cp.top_values = [TopValue(value=f"{k:g}", count=int(v)) for k, v in top.items()]
    cp.warnings = _warnings(cp)
    return cp


def _correlations(df: pd.DataFrame, columns: list[ColumnProfile]) -> Correlations | None:
    names = [c.name for c in columns if c.kind == "numeric"][:30]
    if len(names) < 2:
        return None
    matrix = df[names].apply(pd.to_numeric, errors="coerce").astype("float64").corr()
    return Correlations(
        columns=names,
        matrix=[[_f(matrix.at[a, b]) for b in names] for a in names],
    )


def _scale_to_full_table(columns: list[ColumnProfile], missing: pd.Series, rows: int) -> None:
    """Use exact missing counts from the full table and scale sample-based counts to match,
    so every share (missing, placeholders, outliers) is relative to the same row count."""
    for cp in columns:
        sample_count = cp.count
        cp.missing = int(missing[cp.name])
        cp.missing_pct = round(cp.missing / rows, 4) if rows else 0.0
        cp.count = rows - cp.missing
        scale = cp.count / sample_count if sample_count else 0.0
        cp.placeholder_count = round(cp.placeholder_count * scale)
        cp.unparseable = round(cp.unparseable * scale)
        cp.whitespace_issues = round(cp.whitespace_issues * scale)
        if cp.numeric:
            cp.numeric.outliers = round(cp.numeric.outliers * scale)
        for top in cp.top_values:
            top.count = round(top.count * scale)
        for group in cp.variant_groups:
            group.rows = round(group.rows * scale)
        cp.warnings = _warnings(cp)


def profile_frame(df: pd.DataFrame, *, max_rows: int = MAX_PROFILE_ROWS) -> DatasetProfile:
    """Profile ``df``. Tables larger than ``max_rows`` are sampled for statistics."""
    rows = len(df)
    sample = df.sample(max_rows, random_state=0) if rows > max_rows else df
    try:
        duplicates = int(df.duplicated().sum())
    except TypeError:
        duplicates = int(df.astype(str).duplicated().sum())
    columns = [profile_column(str(name), sample[name], len(sample)) for name in df.columns]
    if sample is not df:
        _scale_to_full_table(columns, df.isna().sum(), rows)
    missing_cells = int(df.isna().sum().sum())
    total_cells = rows * df.shape[1]
    profile = DatasetProfile(
        rows=rows,
        columns=df.shape[1],
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        duplicate_rows=duplicates,
        missing_cells=missing_cells,
        missing_pct=round(missing_cells / total_cells, 4) if total_cells else 0.0,
        kinds=dict(Counter(c.kind for c in columns)),
        column_profiles=columns,
        correlations=_correlations(sample, columns),
        sampled_rows=len(sample) if sample is not df else None,
    )
    if duplicates:
        profile.warnings.append(f"{duplicates:,} duplicate row(s)")
    sparse = [c.name for c in columns if c.missing_pct > 0.5]
    if sparse:
        profile.warnings.append(f"{len(sparse)} column(s) more than half empty")
    typed = [c.name for c in columns if c.inferred in ("numeric", "datetime")]
    if typed:
        profile.warnings.append(f"{len(typed)} column(s) stored with the wrong type")
    return profile

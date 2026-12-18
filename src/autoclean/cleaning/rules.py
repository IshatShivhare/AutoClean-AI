"""Deterministic cleaning suggestions derived from a profile (no AI needed)."""

from __future__ import annotations

from typing import Any

from autoclean.cleaning.models import Suggestion
from autoclean.cleaning.operations import CATEGORY_ORDER
from autoclean.profiling import ColumnProfile, DatasetProfile

_HIGH_MISSING = 0.6


def _examples(values: list[str], limit: int = 3) -> str:
    shown = ", ".join(f"'{v}'" for v in values[:limit])
    return shown + (", …" if len(values) > limit else "")


def _suggest(
    category: str,
    column: str | None,
    issue: str,
    operation: str,
    reasoning: str,
    *,
    alternatives: list[str] | None = None,
    params: dict[str, Any] | None = None,
    alt_params: dict[str, dict[str, Any]] | None = None,
    severity: str = "medium",
    affected: int | None = None,
) -> Suggestion:
    return Suggestion(
        id=f"{category}:{column or '*'}",
        column=column,
        category=category,
        issue=issue,
        operation=operation,
        alternatives=[a for a in (alternatives or []) if a != operation],
        params=params or {},
        alt_params=alt_params or {},
        reasoning=reasoning,
        severity=severity,
        affected=affected,
    )


def _expected_missing(cp: ColumnProfile) -> tuple[int, float, str]:
    """Missing values once placeholders and unreadable values are turned into missing."""
    count = cp.missing + cp.placeholder_count + cp.unparseable
    total = cp.count + cp.missing
    share = count / total if total else 0.0
    issue = f"{count:,} missing value(s) ({share:.0%})"
    if count > cp.missing:
        issue += ", counting placeholders and values that cannot be converted"
    return count, share, issue


def _numeric_missing(cp: ColumnProfile, count: int, share: float, issue: str) -> Suggestion:
    stats = cp.numeric
    skewed = bool(stats and stats.skew is not None and abs(stats.skew) > 1)
    has_outliers = bool(stats and stats.outliers)
    if skewed or has_outliers:
        operation = "fill_median"
        why = "The values are skewed or contain outliers, so the median is a more typical value than the mean."
    else:
        operation = "fill_mean"
        why = (
            "The values are roughly symmetric, so the mean is a fair stand-in for missing entries."
        )
    alternatives = [
        "fill_median",
        "fill_mean",
        "fill_constant",
        "drop_missing_rows",
        "fill_forward",
    ]
    return _suggest(
        "missing",
        cp.name,
        issue,
        operation,
        why,
        alternatives=alternatives,
        alt_params={"fill_constant": {"value": 0}},
        severity="high" if share > 0.2 else "medium",
        affected=count,
    )


def _missing(cp: ColumnProfile) -> Suggestion | None:
    count, share, issue = _expected_missing(cp)
    if not count or cp.kind in ("empty",):
        return None
    if share >= _HIGH_MISSING:
        return _suggest(
            "missing",
            cp.name,
            issue,
            "drop_column",
            f"{share:.0%} of the values are missing, so filling them would mostly invent data.",
            alternatives=["fill_mode", "fill_constant", "drop_missing_rows"],
            alt_params={"fill_constant": {"value": "Unknown"}},
            severity="high",
            affected=count,
        )
    if cp.kind == "identifier":
        return _suggest(
            "missing",
            cp.name,
            issue,
            "drop_missing_rows",
            "Rows without an identifier cannot be matched to anything else.",
            severity="medium",
            affected=count,
        )
    if cp.is_numeric_like:
        return _numeric_missing(cp, count, share, issue)
    if cp.kind == "datetime" or cp.inferred in ("datetime", "epoch_s", "epoch_ms"):
        few = share <= 0.05
        return _suggest(
            "missing",
            cp.name,
            issue,
            "drop_missing_rows" if few else "fill_forward",
            "Dates are hard to guess, so with only a few gaps it is safer to drop those rows."
            if few
            else "Too many rows would be lost by dropping them, so each gap takes the previous "
            "row's date. This works best when rows are in time order; check that first.",
            alternatives=["drop_missing_rows", "fill_forward", "fill_backward", "fill_mode"],
            affected=count,
        )
    if cp.kind == "boolean" or cp.inferred == "boolean":
        return _suggest(
            "missing",
            cp.name,
            issue,
            "fill_mode",
            "A yes/no column can only hold true or false, so gaps take the more common answer. "
            "Drop those rows instead if guessing would bias the result.",
            alternatives=["drop_missing_rows", "fill_constant"],
            alt_params={"fill_constant": {"value": "false"}},
            severity="high" if share > 0.2 else "medium",
            affected=count,
        )
    if share < 0.3:
        return _suggest(
            "missing",
            cp.name,
            issue,
            "fill_mode",
            "Few values are missing, so the most common value is a reasonable default.",
            alternatives=["fill_constant", "drop_missing_rows", "fill_forward"],
            alt_params={"fill_constant": {"value": "Unknown"}},
            affected=count,
        )
    return _suggest(
        "missing",
        cp.name,
        issue,
        "fill_constant",
        "Many values are missing, so marking them as 'Unknown' keeps that fact visible.",
        alternatives=["fill_mode", "drop_missing_rows", "drop_column"],
        params={"value": "Unknown"},
        severity="high",
        affected=count,
    )


def _types(cp: ColumnProfile) -> Suggestion | None:
    if cp.inferred == "numeric":
        bad = cp.unparseable_examples
        note = (
            f" {_examples(bad)} cannot be read as numbers and will become missing." if bad else ""
        )
        example = next(
            (t.value for t in cp.top_values if not t.value.replace(".", "").isdigit()), None
        )
        alternatives = ["to_integer"] if cp.numeric and cp.numeric.integers_only else []
        comma = cp.decimal == ","
        params = {"decimal": ","} if comma else {}
        return _suggest(
            "types",
            cp.name,
            ("Numbers stored as text with a decimal comma" if comma else "Numbers stored as text")
            + (f" (e.g. '{example}')" if example else ""),
            "to_numeric",
            "Text numbers cannot be summed, averaged or used by models. Currency symbols, "
            "thousands separators and spaces are removed."
            + (" Commas are read as the decimal mark, so '3,50' becomes 3.5." if comma else "")
            + note,
            alternatives=alternatives,
            params=params,
            alt_params={"to_integer": dict(params)} if alternatives else None,
            severity="high",
            affected=cp.count,
        )
    if cp.inferred == "datetime":
        bad = cp.unparseable_examples
        note = f" {_examples(bad)} cannot be read as dates and will become missing." if bad else ""
        return _suggest(
            "types",
            cp.name,
            "Dates stored as text, possibly in mixed formats",
            "to_datetime",
            "Real dates sort correctly and can be turned into features such as month or weekday."
            + (" Day-first dates (31/12/2023) were detected." if cp.dayfirst else "")
            + note,
            params={"dayfirst": cp.dayfirst},
            severity="high",
            affected=cp.count,
        )
    if cp.inferred in ("epoch_s", "epoch_ms"):
        unit = "s" if cp.inferred == "epoch_s" else "ms"
        return _suggest(
            "types",
            cp.name,
            "Unix timestamps stored as plain numbers",
            "to_datetime",
            "The name and value range suggest seconds since 1970; converting makes them readable dates.",
            params={"unit": unit},
            severity="low",
            affected=cp.count,
        )
    if cp.inferred == "boolean":
        return _suggest(
            "types",
            cp.name,
            "Yes/no values stored as text",
            "to_boolean",
            "True/false columns are smaller and unambiguous.",
            severity="low",
            affected=cp.count,
        )
    return None


def _labels(cp: ColumnProfile) -> Suggestion | None:
    if not cp.variant_groups:
        return None
    mapping = [
        {"from": variant, "to": group.canonical}
        for group in cp.variant_groups
        for variant in group.variants
        if variant != group.canonical
    ]
    if not mapping:
        return None
    first = cp.variant_groups[0]
    case_only = all(len({v.casefold() for v in g.variants}) == 1 for g in cp.variant_groups)
    return _suggest(
        "labels",
        cp.name,
        f"Same value written {len(first.variants)} ways ({_examples(first.variants)})"
        + (
            f" and {len(cp.variant_groups) - 1} more group(s)" if len(cp.variant_groups) > 1 else ""
        ),
        "map_values",
        "Variants that differ only in case, spacing or punctuation are merged into their most "
        "common spelling, so counts and groupings are correct.",
        alternatives=["change_case"] if case_only else [],
        params={"mapping": mapping, "match": "normalized"},
        alt_params={"change_case": {"case": "title"}},
        affected=sum(g.rows for g in cp.variant_groups),
    )


def _outliers(cp: ColumnProfile) -> Suggestion | None:
    stats = cp.numeric
    if not stats or not stats.outliers or cp.kind == "identifier":
        return None
    if cp.inferred not in (None, "numeric") or cp.unique <= 10:
        return None
    if stats.outliers > max(3, 0.1 * cp.count):  # heavy tail, not a few bad values
        return None
    return _suggest(
        "outliers",
        cp.name,
        f"{stats.outliers} value(s) far outside the typical range (median {stats.median:g}, max {stats.max:g})",
        "cap_outliers_iqr",
        "Capping keeps every row but limits extreme values to the edge of the normal range "
        "(1.5 × IQR). Check first: extreme values can be real.",
        alternatives=["remove_outliers_iqr", "remove_outliers_zscore"],
        params={"factor": 1.5},
        alt_params={
            "remove_outliers_iqr": {"factor": 1.5},
            "remove_outliers_zscore": {"threshold": 3.0},
        },
        severity="low",
        affected=stats.outliers,
    )


def detect_issues(profile: DatasetProfile) -> list[Suggestion]:
    """Return suggestions in the order they should run."""
    found: list[Suggestion] = []
    for cp in profile.column_profiles:
        if cp.kind == "empty":
            found.append(
                _suggest(
                    "structure",
                    cp.name,
                    "Column is completely empty",
                    "drop_column",
                    "An empty column carries no information.",
                    severity="high",
                )
            )
            continue
        if cp.placeholder_count:
            found.append(
                _suggest(
                    "placeholders",
                    cp.name,
                    f"{cp.placeholder_count} placeholder value(s) such as {_examples(cp.placeholder_values)}",
                    "replace_placeholders",
                    "Placeholders look like data but mean 'missing'; marking them as missing lets "
                    "the missing-value step handle them properly.",
                    params={"tokens": [v.casefold() for v in cp.placeholder_values]},
                    affected=cp.placeholder_count,
                )
            )
        if cp.whitespace_issues:
            found.append(
                _suggest(
                    "whitespace",
                    cp.name,
                    f"{cp.whitespace_issues} value(s) with leading, trailing or repeated spaces",
                    "strip_whitespace",
                    "Invisible spaces make equal values look different.",
                    severity="low",
                    affected=cp.whitespace_issues,
                )
            )
        for rule in (_types, _labels, _missing, _outliers):
            suggestion = rule(cp)
            if suggestion:
                found.append(suggestion)
    if profile.duplicate_rows:
        found.append(
            _suggest(
                "duplicates",
                None,
                f"{profile.duplicate_rows:,} duplicate row(s)",
                "drop_duplicates",
                "Exact duplicates over-count records and leak between train and test sets.",
                severity="high",
                affected=profile.duplicate_rows,
            )
        )
    found.sort(key=lambda s: CATEGORY_ORDER[s.category])
    return found

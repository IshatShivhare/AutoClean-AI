"""Ask Gemini to review and extend the rule-based cleaning suggestions.

The AI never acts on its own: its output is validated against the real columns,
values and operation registry, merged with the rules, and shown for review.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from autoclean.cleaning.models import Suggestion
from autoclean.cleaning.operations import CATEGORY_ORDER, OPERATION_NAMES, get_operation
from autoclean.cleaning.ops import normalize_label
from autoclean.llm.client import LLMClient, LLMError
from autoclean.profiling import ColumnProfile, DatasetProfile

logger = logging.getLogger(__name__)

OperationName = Literal[OPERATION_NAMES]  # type: ignore[valid-type]
CategoryName = Literal[tuple(CATEGORY_ORDER)]  # type: ignore[valid-type]

SYSTEM_PROMPT = """You are a careful data-quality engineer reviewing a dataset profile.
You receive column statistics and a list of suggestions produced by deterministic rules.
Your job:
1. Keep rule suggestions that are right. Only return a suggestion for a column and category
   when you want to change the operation or add something the rules missed.
2. Find labels that mean the same thing but are written differently (abbreviations, synonyms,
   spelling, e.g. 'US' and 'United States'), using only the sample values shown. Return them as
   map_values with a mapping whose sources are values that appear in the samples.
3. Never invent columns or values. Use column names exactly as given.
4. Prefer keeping rows: cap outliers rather than delete them unless they are clearly errors.
5. Write the issue and reasoning in plain language for a non-expert, one sentence each.
Return at most 25 suggestions."""


class AIMapping(BaseModel):
    source: str = Field(description="A value exactly as it appears in the column samples")
    target: str = Field(description="The standard spelling it should become")


class AISuggestion(BaseModel):
    column: str | None = Field(description="Column name, or null for whole-table actions")
    category: CategoryName
    issue: str
    operation: OperationName
    alternatives: list[OperationName] = Field(default_factory=list)
    reasoning: str
    mapping: list[AIMapping] | None = Field(default=None, description="Only for map_values")
    case: Literal["lower", "upper", "title", "sentence"] | None = None
    fill_value: str | None = Field(default=None, description="Only for fill_constant")
    threshold: float | None = Field(default=None, description="IQR factor or z-score threshold")


class AICleaningAdvice(BaseModel):
    summary: str = Field(description="One or two sentences on the overall data quality")
    suggestions: list[AISuggestion] = Field(default_factory=list)


@dataclass
class AdviceResult:
    suggestions: list[Suggestion]
    used_ai: bool
    discarded: int = 0
    summary: str | None = None
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------- prompt


def _column_context(cp: ColumnProfile, share_samples: bool, sample_values: int) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": cp.name,
        "kind": cp.kind,
        "dtype": cp.dtype,
        "missing": cp.missing,
        "missing_pct": cp.missing_pct,
        "unique": cp.unique,
        "warnings": cp.warnings,
    }
    if cp.inferred:
        info["looks_like"] = cp.inferred
    if cp.numeric:
        stats = cp.numeric.model_dump(exclude={"histogram"}, exclude_none=True)
        info["stats"] = {
            k: v
            for k, v in stats.items()
            if k in ("min", "max", "mean", "median", "skew", "outliers")
        }
    if share_samples and cp.kind in ("categorical", "boolean") and cp.top_values:
        info["sample_values"] = {t.value: t.count for t in cp.top_values[:sample_values]}
    return info


def build_cleaning_prompt(
    profile: DatasetProfile,
    rules: list[Suggestion],
    *,
    share_samples: bool,
    sample_values: int = 30,
    extra_values: dict[str, dict[str, int]] | None = None,
) -> str:
    columns = [_column_context(cp, share_samples, sample_values) for cp in profile.column_profiles]
    if share_samples and extra_values:
        for col in columns:
            if col["name"] in extra_values:
                col["sample_values"] = extra_values[col["name"]]
    context = {
        "rows": profile.rows,
        "duplicate_rows": profile.duplicate_rows,
        "columns": columns,
        "rule_suggestions": [
            {"column": s.column, "category": s.category, "operation": s.operation} for s in rules
        ],
        "sample_values_shared": share_samples,
        "operations": {
            name: get_operation(name).description
            for name in OPERATION_NAMES  # type: ignore[union-attr]
        },
    }
    note = (
        ""
        if share_samples
        else ("\nNo cell values were shared, so do not propose map_values mappings.")
    )
    return "Dataset profile:\n" + json.dumps(context, indent=1, default=str) + note


def _distinct_values(
    df: pd.DataFrame, profile: DatasetProfile, limit: int
) -> dict[str, dict[str, int]]:
    """Distinct values (with counts) of low-cardinality text columns, for label review."""
    out = {}
    for cp in profile.column_profiles:
        if cp.kind == "categorical" and cp.name in df.columns and 1 < cp.unique <= max(limit, 1):
            counts = df[cp.name].dropna().map(str).value_counts().head(limit)
            out[cp.name] = {str(k): int(v) for k, v in counts.items()}
    return out


# --------------------------------------------------------------- validation


def _effective_kinds(cp: ColumnProfile) -> set[str]:
    kinds = {
        "numeric": "numeric",
        "datetime": "datetime",
        "boolean": "boolean",
    }.get(cp.kind, "text")
    effective = {kinds}
    if cp.inferred == "numeric":
        effective.add("numeric")
    elif cp.inferred in ("datetime", "epoch_s", "epoch_ms"):
        effective.add("datetime")
    elif cp.inferred == "boolean":
        effective.add("boolean")
    return effective


def allowed_categories(operation: str) -> set[str]:
    """Categories a suggestion using ``operation`` may be filed under."""
    op = get_operation(operation)
    if op is None:
        return set()
    return {op.category, "missing"} if op.name == "drop_column" else {op.category}


def _resolve(mapping: dict[str, str]) -> dict[str, str]:
    """Follow chains like a->b, b->c so every source lands on its final target."""
    by_norm = {normalize_label(k): v for k, v in mapping.items()}
    resolved = {}
    for source, target in mapping.items():
        seen = {normalize_label(source)}
        for _ in range(5):
            key = normalize_label(target)
            if key in seen or key not in by_norm:
                break
            seen.add(key)
            target = by_norm[key]
        resolved[source] = target
    return {k: v for k, v in resolved.items() if k != v}


def _to_suggestion(
    item: AISuggestion,
    profile: DatasetProfile,
    df: pd.DataFrame,
    existing: Suggestion | None,
    share_samples: bool,
) -> Suggestion | None:
    op = get_operation(item.operation)
    if op is None or item.category not in allowed_categories(op.name):
        return None  # a mismatched category would replace an unrelated step and break the order
    if op.scope == "dataset":
        column = None
    else:
        cp = profile.column(item.column or "")
        if cp is None or cp.name not in df.columns:
            return None
        if not (op.applies_to & _effective_kinds(cp)):
            return None
        column = cp.name

    params: dict[str, Any] = {}
    if op.name == "map_values":
        if not share_samples or not item.mapping:
            return None
        present = {normalize_label(v) for v in df[column].dropna().map(str).unique()}
        pairs = {m.source: m.target for m in item.mapping if normalize_label(m.source) in present}
        if not pairs:
            return None
        if existing and existing.operation == "map_values":
            ai_targets = {normalize_label(k): v for k, v in pairs.items()}
            for pair in existing.params.get("mapping", []):
                canonical = pair["to"]
                pairs.setdefault(
                    pair["from"], ai_targets.get(normalize_label(canonical), canonical)
                )
        pairs = _resolve(pairs)
        if not pairs:
            return None
        params = {
            "mapping": [{"from": k, "to": v} for k, v in pairs.items()],
            "match": "normalized",
        }
    elif op.name == "change_case":
        params = {"case": item.case or "title"}
    elif op.name == "fill_constant":
        if item.fill_value is None or not item.fill_value.strip():
            return None
        params = {"value": item.fill_value}
    elif op.name in ("cap_outliers_iqr", "remove_outliers_iqr"):
        params = {"factor": item.threshold or 1.5}
    elif op.name == "remove_outliers_zscore":
        params = {"threshold": item.threshold or 3.0}
    elif (
        op.name in ("to_datetime", "replace_placeholders")
        and existing
        and existing.operation == op.name
    ):
        params = dict(existing.params)
    try:
        op.parse_params(params)
    except ValidationError:
        return None

    alternatives = [a for a in item.alternatives if a != op.name and get_operation(a)]
    if existing:
        alternatives += [
            a for a in [existing.operation, *existing.alternatives] if a not in alternatives
        ]
        alternatives = [a for a in alternatives if a != op.name]
    return Suggestion(
        id=existing.id if existing else f"{item.category}:{column or '*'}",
        column=column,
        category=item.category,
        issue=item.issue.strip()[:300] or (existing.issue if existing else op.label),
        operation=op.name,
        alternatives=alternatives,
        params=params,
        alt_params=existing.alt_params if existing else {},
        reasoning=item.reasoning.strip()[:600],
        source="ai",
        severity=existing.severity if existing else "medium",
        affected=existing.affected if existing else None,
    )


def merge_advice(
    rules: list[Suggestion],
    advice: AICleaningAdvice,
    profile: DatasetProfile,
    df: pd.DataFrame,
    *,
    share_samples: bool,
) -> tuple[list[Suggestion], int]:
    """Combine rule and AI suggestions. Returns (suggestions, number discarded)."""
    merged = {(s.column, s.category): s for s in rules}
    discarded = 0
    for item in advice.suggestions:
        op = get_operation(item.operation)
        column = item.column if op is not None and op.scope == "column" else None
        suggestion = _to_suggestion(
            item, profile, df, merged.get((column, item.category)), share_samples
        )
        if suggestion is None:
            discarded += 1
            continue
        merged[(suggestion.column, suggestion.category)] = suggestion
    position = {cp.name: i for i, cp in enumerate(profile.column_profiles)}
    ordered = sorted(
        merged.values(),
        key=lambda s: (CATEGORY_ORDER[s.category], position.get(s.column or "", -1)),
    )
    return ordered, discarded


def advise_cleaning(
    df: pd.DataFrame,
    profile: DatasetProfile,
    rules: list[Suggestion],
    llm: LLMClient | None,
    *,
    share_samples: bool,
    sample_values: int = 30,
) -> AdviceResult:
    """Rules plus (when available) Gemini's review. Never raises for AI problems."""
    if llm is None:
        return AdviceResult(suggestions=rules, used_ai=False)
    prompt = build_cleaning_prompt(
        profile,
        rules,
        share_samples=share_samples,
        sample_values=sample_values,
        extra_values=_distinct_values(df, profile, sample_values) if share_samples else None,
    )
    try:
        advice = llm.generate(prompt, AICleaningAdvice, system=SYSTEM_PROMPT)
    except LLMError as exc:
        return AdviceResult(
            suggestions=rules,
            used_ai=False,
            notes=[f"AI review unavailable: {exc} Showing rule-based suggestions only."],
        )
    merged, discarded = merge_advice(rules, advice, profile, df, share_samples=share_samples)
    notes = []
    if discarded:
        notes.append(
            f"{discarded} AI suggestion(s) were ignored because they referred to unknown columns "
            "or values, or had invalid settings."
        )
    logger.info("AI review: %d suggestions kept, %d discarded", len(merged), discarded)
    return AdviceResult(
        suggestions=merged,
        used_ai=True,
        discarded=discarded,
        summary=advice.summary.strip() or None,
        notes=notes,
    )

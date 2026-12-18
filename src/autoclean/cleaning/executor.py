"""Apply a cleaning plan step by step and record exactly what each step changed."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from pydantic import ValidationError

from autoclean.cleaning.models import (
    ChangeExample,
    CleaningPlan,
    CleaningResult,
    PlanStep,
    StepResult,
)
from autoclean.cleaning.operations import Operation, get_operation
from autoclean.cleaning.ops import is_missing

logger = logging.getLogger(__name__)

MAX_EXAMPLES = 5
_MAX_TEXT = 80


def _fmt(value: object, digits: int = 12) -> str | None:
    """Canonical text form used to compare values (and, rounded, to show them)."""
    if is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer() and abs(number) < 1e15:
            return str(int(number))
        return f"{number:.{digits}g}"
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat() if value == value.normalize() else value.isoformat(sep=" ")
    text = str(value)
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1] + "…"


def _show(value: object) -> str | None:
    return _fmt(value, digits=6)


def _same_number(before: str, after: str) -> bool:
    """'150.50' -> 150.5 is a reformat, not a change worth reporting."""
    try:
        return float(before) == float(after)
    except ValueError:
        return False


def _kind_name(dtype: str | None) -> str:
    """Plain-language name for a pandas dtype."""
    name = (dtype or "").lower()
    if name.startswith("datetime"):
        return "dates"
    if name in ("bool", "boolean"):
        return "true/false"
    if name.startswith(("int", "uint")):
        return "whole numbers"
    if name.startswith("float"):
        return "numbers"
    if name in ("object", "str", "string") or name.startswith("string"):
        return "text"
    return name or "unknown"


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _error_text(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        where = ".".join(str(p) for p in err.get("loc", ()))
        parts.append(f"{where}: {err.get('msg')}" if where else str(err.get("msg")))
    return "; ".join(parts)


def _diff(
    index: int, step: PlanStep, op: Operation, before: pd.DataFrame, after: pd.DataFrame
) -> StepResult:
    result = StepResult(
        index=index,
        operation=op.name,
        label=op.label,
        column=step.column,
        status="applied",
        message="",
        rows_before=len(before),
        rows_after=len(after),
    )
    removed_rows = before.index.difference(after.index)
    column = step.column

    if column and column in before.columns:
        result.dtype_before = str(before[column].dtype)
    if column and column in before.columns and column in after.columns:
        result.dtype_after = str(after[column].dtype)
        old = before.loc[after.index, column]
        new = after[column]
        converting = op.category == "types"
        for row, b_raw, a_raw in zip(after.index, old.tolist(), new.tolist(), strict=True):
            b, a = _fmt(b_raw), _fmt(a_raw)
            reformatted = converting and b is not None and a is not None and _same_number(b, a)
            if b == a or reformatted:
                continue
            if b is None:
                result.filled += 1
                kind = "filled"
            elif a is None:
                result.new_missing += 1
                kind = "missing"
            else:
                result.cells_changed += 1
                kind = "changed"
            if len(result.examples) < MAX_EXAMPLES:
                result.examples.append(
                    ChangeExample(
                        row=int(row) + 1, before=_show(b_raw), after=_show(a_raw), kind=kind
                    )
                )

    for row in removed_rows[: max(0, MAX_EXAMPLES - len(result.examples))]:
        value = _show(before.at[row, column]) if column and column in before.columns else None
        result.examples.append(ChangeExample(row=int(row) + 1, before=value, kind="removed"))

    result.message = _message(op, step, before, after, result)
    changed = result.cells_changed or result.filled or result.new_missing or len(removed_rows)
    changed = changed or result.dtype_before != result.dtype_after
    dropped = column and column in before.columns and column not in after.columns
    if not changed and not dropped:
        result.status = "unchanged"
    return result


def _message(
    op: Operation, step: PlanStep, before: pd.DataFrame, after: pd.DataFrame, r: StepResult
) -> str:
    target = f" in '{step.column}'" if step.column else ""
    removed = len(before) - len(after)
    if op.name == "drop_column":
        return f"Dropped column '{step.column}'."
    if op.name == "drop_duplicates":
        return (
            f"Removed {_plural(removed, 'duplicate row')}."
            if removed
            else "No duplicate rows found."
        )
    parts: list[str] = []
    converted = op.category == "types" and r.dtype_before != r.dtype_after
    if converted:
        parts.append(f"converted from {_kind_name(r.dtype_before)} to {_kind_name(r.dtype_after)}")
    if r.cells_changed and not converted:
        parts.append(f"changed {_plural(r.cells_changed, 'value')}")
    if r.filled:
        parts.append(f"filled {_plural(r.filled, 'missing value')}")
    if r.new_missing:
        verb = "could not be converted and" if op.category == "types" else ""
        parts.append(f"{_plural(r.new_missing, 'value')} {verb} became missing".replace("  ", " "))
    if removed:
        parts.append(f"removed {_plural(removed, 'row')}")
    if not parts:
        return f"{op.label}{target}: nothing needed changing."
    text = ", ".join(parts)
    return f"{op.label}{target}: {text[0].upper()}{text[1:]}."


def apply_plan(
    df: pd.DataFrame, plan: CleaningPlan | Iterable[PlanStep]
) -> tuple[pd.DataFrame, CleaningResult]:
    """Run the steps in order. The input frame is never modified.

    A step that refers to a missing column is skipped; a step whose parameters
    are invalid or whose operation fails is reported as an error. Neither stops
    the remaining steps.
    """
    steps = list(plan.steps if isinstance(plan, CleaningPlan) else plan)
    current = df.copy()
    current.index = pd.RangeIndex(len(current))
    results: list[StepResult] = []

    for index, step in enumerate(steps):
        op = get_operation(step.operation)
        base = {
            "index": index,
            "operation": step.operation,
            "column": step.column,
            "rows_before": len(current),
            "rows_after": len(current),
        }
        if op is None:
            results.append(
                StepResult(
                    **base,
                    label=step.operation,
                    status="error",
                    message=f"Unknown operation '{step.operation}'.",
                )
            )
            continue
        base["label"] = op.label
        if op.scope == "column" and (not step.column or step.column not in current.columns):
            results.append(
                StepResult(
                    **base,
                    status="skipped",
                    message=f"Skipped: column '{step.column}' does not exist at this point.",
                )
            )
            continue
        try:
            params = op.parse_params(step.params)
        except ValidationError as exc:
            results.append(
                StepResult(**base, status="error", message=f"Invalid settings: {_error_text(exc)}")
            )
            continue
        try:
            after = op.apply(current, step.column, params)
        except Exception as exc:  # report, keep going with the next step
            logger.info("Step %d (%s) failed: %s", index, op.name, exc)
            results.append(StepResult(**base, status="error", message=f"Failed: {exc}"))
            continue
        results.append(_diff(index, step, op, current, after))
        current = after

    cleaned = current.reset_index(drop=True)
    summary = CleaningResult(
        steps=results,
        rows_before=len(df),
        rows_after=len(cleaned),
        columns_before=df.shape[1],
        columns_after=cleaned.shape[1],
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(cleaned.isna().sum().sum()),
    )
    return cleaned, summary

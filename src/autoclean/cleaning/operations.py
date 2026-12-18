"""Registry of cleaning operations: names, labels, parameters and where they apply."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from autoclean.cleaning import ops

Category = Literal[
    "structure",
    "placeholders",
    "whitespace",
    "types",
    "labels",
    "duplicates",
    "missing",
    "outliers",
]
CATEGORY_ORDER: dict[str, int] = {
    "structure": 10,
    "placeholders": 20,
    "whitespace": 30,
    "types": 40,
    "labels": 50,
    "duplicates": 60,
    "missing": 70,
    "outliers": 80,
}
CATEGORY_LABELS: dict[str, str] = {
    "structure": "Structure",
    "placeholders": "Placeholder values",
    "whitespace": "Whitespace",
    "types": "Data types",
    "labels": "Inconsistent labels",
    "duplicates": "Duplicates",
    "missing": "Missing values",
    "outliers": "Outliers",
}
ColumnKind = Literal["numeric", "text", "datetime", "boolean"]


class _Params(BaseModel):
    model_config = ConfigDict(extra="ignore")


class NoParams(_Params):
    pass


class PlaceholderParams(_Params):
    tokens: list[str] | None = None


class CaseParams(_Params):
    case: Literal["lower", "upper", "title", "sentence"] = "lower"


class MappingPair(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    source: str = Field(alias="from")
    target: str = Field(alias="to")


class MapParams(_Params):
    mapping: list[MappingPair] = Field(min_length=1)
    match: Literal["normalized", "exact"] = "normalized"

    @field_validator("mapping", mode="before")
    @classmethod
    def _accept_dict(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return [{"from": str(k), "to": str(v)} for k, v in value.items()]
        return value

    @model_validator(mode="after")
    def _drop_identity(self) -> MapParams:
        self.mapping = [p for p in self.mapping if p.source != p.target]
        if not self.mapping:
            raise ValueError("mapping only contains values that map to themselves")
        return self


class NumberParams(_Params):
    decimal: Literal[".", ","] = "."


class DatetimeParams(_Params):
    unit: Literal["s", "ms"] | None = None
    dayfirst: bool = False


class ConstantParams(_Params):
    value: str | float | int | bool

    @field_validator("value")
    @classmethod
    def _not_blank(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            raise ValueError("value must not be empty")
        return value


class IQRParams(_Params):
    factor: float = Field(1.5, gt=0, le=10)


class ZScoreParams(_Params):
    threshold: float = Field(3.0, gt=0, le=10)


@dataclass(frozen=True)
class Operation:
    name: str
    label: str
    category: Category
    scope: Literal["dataset", "column"]
    applies_to: frozenset[str]
    params_model: type[_Params]
    func: Callable[..., pd.DataFrame]

    @property
    def description(self) -> str:
        return (self.func.__doc__ or "").strip().splitlines()[0]

    def parse_params(self, params: dict[str, Any] | None) -> _Params:
        return self.params_model.model_validate(params or {})

    def kwargs(self, params: _Params) -> dict[str, Any]:
        return params.model_dump(by_alias=True)

    def apply(self, df: pd.DataFrame, column: str | None, params: _Params) -> pd.DataFrame:
        kwargs = self.kwargs(params)
        if self.scope == "dataset":
            return self.func(df, **kwargs)
        return self.func(df, column, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "category": self.category,
            "scope": self.scope,
            "applies_to": sorted(self.applies_to),
            "description": self.description,
            "params": self.params_model.model_json_schema().get("properties", {}),
        }


ANY = frozenset({"numeric", "text", "datetime", "boolean"})
NUM = frozenset({"numeric"})
TEXT = frozenset({"text"})


def _op(name, label, category, scope, applies_to, params_model, func) -> Operation:
    return Operation(name, label, category, scope, applies_to, params_model, func)


OPERATIONS: dict[str, Operation] = {
    op.name: op
    for op in [
        _op("drop_duplicates", "Drop duplicate rows", "duplicates", "dataset", ANY, NoParams, ops.drop_duplicates),
        _op("drop_column", "Drop column", "structure", "column", ANY, NoParams, ops.drop_column),
        _op("replace_placeholders", "Treat placeholders as missing", "placeholders", "column", TEXT, PlaceholderParams, ops.replace_placeholders),
        _op("strip_whitespace", "Trim whitespace", "whitespace", "column", TEXT, NoParams, ops.strip_whitespace),
        _op("change_case", "Change text case", "labels", "column", TEXT, CaseParams, ops.change_case),
        _op("map_values", "Standardize labels", "labels", "column", TEXT, MapParams, ops.map_values),
        _op("to_numeric", "Convert to number", "types", "column", TEXT, NumberParams, ops.to_numeric),
        _op("to_integer", "Convert to whole number", "types", "column", frozenset({"text", "numeric"}), NumberParams, ops.to_integer),
        _op("to_datetime", "Convert to date/time", "types", "column", frozenset({"text", "numeric"}), DatetimeParams, ops.to_datetime),
        _op("to_boolean", "Convert to true/false", "types", "column", frozenset({"text", "numeric"}), NoParams, ops.to_boolean),
        _op("fill_mean", "Fill with mean", "missing", "column", NUM, NoParams, ops.fill_mean),
        _op("fill_median", "Fill with median", "missing", "column", NUM, NoParams, ops.fill_median),
        _op("fill_mode", "Fill with most frequent value", "missing", "column", ANY, NoParams, ops.fill_mode),
        _op("fill_constant", "Fill with a fixed value", "missing", "column", ANY, ConstantParams, ops.fill_constant),
        _op("fill_forward", "Fill from previous row", "missing", "column", ANY, NoParams, ops.fill_forward),
        _op("fill_backward", "Fill from next row", "missing", "column", ANY, NoParams, ops.fill_backward),
        _op("drop_missing_rows", "Drop rows where missing", "missing", "column", ANY, NoParams, ops.drop_missing_rows),
        _op("cap_outliers_iqr", "Cap outliers (IQR)", "outliers", "column", NUM, IQRParams, ops.cap_outliers_iqr),
        _op("remove_outliers_iqr", "Remove outlier rows (IQR)", "outliers", "column", NUM, IQRParams, ops.remove_outliers_iqr),
        _op("remove_outliers_zscore", "Remove outlier rows (z-score)", "outliers", "column", NUM, ZScoreParams, ops.remove_outliers_zscore),
    ]
}  # fmt: skip

OPERATION_NAMES: tuple[str, ...] = tuple(OPERATIONS)


def get_operation(name: str) -> Operation | None:
    return OPERATIONS.get(name)


def column_kind(series: pd.Series) -> ColumnKind:
    """Coarse type of a column, used to decide which operations make sense."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def operations_for(kind: str) -> list[str]:
    return [op.name for op in OPERATIONS.values() if op.scope == "column" and kind in op.applies_to]

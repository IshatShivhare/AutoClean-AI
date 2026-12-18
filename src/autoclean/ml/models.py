"""Data models for ML preparation and training."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TaskType = Literal["classification", "regression"]
FeatureKind = Literal[
    "numeric", "categorical", "datetime", "boolean", "text", "identifier", "constant", "empty"
]
Imputer = Literal["mean", "median", "most_frequent", "constant", "none"]
Encoder = Literal["onehot", "ordinal", "target", "none"]
Scaler = Literal["standard", "robust", "minmax", "none"]
DatePart = Literal["year", "month", "day", "dayofweek", "quarter", "is_weekend", "hour"]

USABLE_KINDS = ("numeric", "categorical", "datetime", "boolean")
DEFAULT_DATE_PARTS: list[DatePart] = ["year", "month", "day", "dayofweek"]


class MLDataError(ValueError):
    """The data cannot be used for the requested ML task."""


class TargetSuggestion(BaseModel):
    column: str
    task: TaskType
    classes: int | None = None
    missing_pct: float = 0.0
    score: float = 0.0
    reason: str = ""


class FeatureSpec(BaseModel):
    name: str
    kind: FeatureKind
    include: bool = True
    reason: str = ""
    imputer: Imputer = "none"
    encoder: Encoder = "none"
    scaler: Scaler = "none"
    date_parts: list[DatePart] = Field(default_factory=list)
    importance: float | None = None
    cardinality: int | None = None
    missing_pct: float = 0.0


class MLPlan(BaseModel):
    target: str
    task: TaskType
    features: list[FeatureSpec]
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    random_state: int = 42
    stratify: bool = True
    models: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    source: Literal["rules", "ai"] = "rules"
    summary: str | None = None
    minority_share: float | None = None

    def included(self) -> list[FeatureSpec]:
        return [f for f in self.features if f.include]

    def feature(self, name: str) -> FeatureSpec | None:
        return next((f for f in self.features if f.name == name), None)


class ModelScore(BaseModel):
    key: str
    name: str
    cv_mean: float | None = None
    cv_std: float | None = None
    test: dict[str, float] = Field(default_factory=dict)
    fit_seconds: float = 0.0
    error: str | None = None


class ImportanceItem(BaseModel):
    feature: str
    importance: float
    std: float = 0.0


class TrainingResult(BaseModel):
    task: TaskType
    target: str
    primary_metric: str
    metric_label: str
    rows_train: int
    rows_test: int
    dropped_target_rows: int = 0
    n_features_in: int
    n_features_out: int
    feature_names_out: list[str]
    cv_folds: int | None = None
    scores: list[ModelScore]
    best_model: str
    importance: list[ImportanceItem] = Field(default_factory=list)
    class_labels: list[str] | None = None
    confusion_matrix: list[list[int]] | None = None
    warnings: list[str] = Field(default_factory=list)

    def best(self) -> ModelScore:
        return next(s for s in self.scores if s.key == self.best_model)

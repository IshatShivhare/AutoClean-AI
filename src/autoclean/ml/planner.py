"""Rule-based ML preparation plan, plus validation of user-edited plans."""

from __future__ import annotations

import pandas as pd

from autoclean.ml.analysis import feature_importance, infer_task
from autoclean.ml.models import (
    DEFAULT_DATE_PARTS,
    USABLE_KINDS,
    FeatureSpec,
    MLDataError,
    MLPlan,
    TaskType,
)
from autoclean.profiling import ColumnProfile, DatasetProfile

ONEHOT_MAX = 15
MAX_MISSING = 0.6
DEFAULT_MODELS: dict[str, list[str]] = {
    "classification": ["dummy", "logistic", "random_forest", "hist_gb"],
    "regression": ["dummy", "ridge", "random_forest", "hist_gb"],
}


def _feature(cp: ColumnProfile, series: pd.Series) -> FeatureSpec:
    kind = cp.kind
    if cp.inferred == "numeric":
        kind = "numeric"
    elif cp.inferred in ("datetime", "epoch_s", "epoch_ms"):
        kind = "datetime"
    elif cp.inferred == "boolean":
        kind = "boolean"
    spec = FeatureSpec(
        name=cp.name,
        kind=kind
        if kind in (*USABLE_KINDS, "text", "identifier", "constant", "empty")
        else "categorical",
        cardinality=cp.unique,
        missing_pct=cp.missing_pct,
    )
    reasons = {
        "identifier": "Looks like an identifier (unique per row), so it cannot generalise.",
        "constant": "Same value in every row, so it carries no signal.",
        "empty": "Column is empty.",
        "text": "Free text needs NLP features, which are out of scope here.",
    }
    if spec.kind in reasons:
        spec.include, spec.reason = False, reasons[spec.kind]
        return spec
    if cp.missing_pct > MAX_MISSING:
        spec.include = False
        spec.reason = f"{cp.missing_pct:.0%} missing — too sparse to be reliable."
        return spec

    stats = cp.numeric
    has_missing = cp.missing > 0
    if spec.kind == "numeric":
        skewed = bool(
            stats and ((stats.skew is not None and abs(stats.skew) > 1) or stats.outliers)
        )
        spec.imputer = ("median" if skewed else "mean") if has_missing else "none"
        spec.scaler = "robust" if skewed else "standard"
        spec.reason = "Numeric; " + (
            "robust scaling because of skew/outliers." if skewed else "standardised."
        )
    elif spec.kind == "boolean":
        spec.imputer = "most_frequent" if has_missing else "none"
        spec.encoder = "ordinal"
        spec.reason = "Yes/no values encoded as 0/1."
    elif spec.kind == "datetime":
        parts = list(DEFAULT_DATE_PARTS)
        values = series.dropna()
        if pd.api.types.is_datetime64_any_dtype(values) and (values.dt.hour != 0).any():
            parts.append("hour")
        spec.date_parts = parts
        spec.imputer = "median"
        spec.reason = "Date split into " + ", ".join(parts) + "."
    else:
        spec.kind = "categorical"
        spec.imputer = "most_frequent" if has_missing else "none"
        if (cp.unique or 0) <= ONEHOT_MAX:
            spec.encoder = "onehot"
            spec.reason = f"{cp.unique} categories → one column per category."
        else:
            spec.encoder = "target"
            spec.reason = (
                f"{cp.unique} categories → target encoding (one-hot would add too many columns)."
            )
    return spec


def _notes(df: pd.DataFrame, target: str, task: TaskType) -> list[str]:
    notes = []
    missing = int(df[target].isna().sum())
    if missing:
        notes.append(f"{missing:,} row(s) have no '{target}' value and will be left out.")
    rows = len(df) - missing
    if rows < 200:
        notes.append(
            f"Only {rows:,} usable rows: scores will be noisy, treat them as a rough guide."
        )
    if task == "classification":
        shares = df[target].dropna().map(str).value_counts(normalize=True)
        if len(shares) > 1 and shares.iloc[-1] < 0.1:
            notes.append(
                f"Imbalanced classes: '{shares.index[-1]}' is only {shares.iloc[-1]:.0%} of rows; "
                "macro F1 is used so the minority class counts."
            )
    return notes


def build_ml_plan(
    df: pd.DataFrame, profile: DatasetProfile, target: str, *, task: TaskType | None = None
) -> MLPlan:
    if target not in df.columns:
        raise MLDataError(f"Column '{target}' does not exist.")
    task = task or infer_task(df[target])
    features = [
        _feature(cp, df[cp.name])
        for cp in profile.column_profiles
        if cp.name != target and cp.name in df.columns
    ]
    included = [f.name for f in features if f.include]
    importance = feature_importance(df, target, task, included)
    for spec in features:
        spec.importance = importance.get(spec.name)
    if not included:
        raise MLDataError("No usable feature columns were found for this target.")
    return MLPlan(
        target=target,
        task=task,
        features=features,
        stratify=task == "classification",
        models=list(DEFAULT_MODELS[task]),
        notes=_notes(df, target, task),
        minority_share=_minority_share(df[target]) if task == "classification" else None,
    )


def _minority_share(target: pd.Series) -> float | None:
    shares = target.dropna().map(str).value_counts(normalize=True)
    return round(float(shares.iloc[-1]), 4) if len(shares) > 1 else None


def validate_plan(plan: MLPlan, df: pd.DataFrame) -> tuple[MLPlan, list[str]]:
    """Fix inconsistent settings in a user-edited plan; return the plan and what changed."""
    from autoclean.ml.training import MODEL_REGISTRY

    if plan.target not in df.columns:
        raise MLDataError(f"Target column '{plan.target}' does not exist.")
    fixes: list[str] = []
    features = []
    for spec in plan.features:
        if spec.name == plan.target or spec.name not in df.columns:
            continue
        spec = spec.model_copy(deep=True)
        if spec.include and spec.kind not in USABLE_KINDS:
            spec.include = False
            fixes.append(f"'{spec.name}' cannot be used as a feature ({spec.kind}).")
        if spec.kind in ("numeric", "datetime") and spec.encoder != "none":
            spec.encoder = "none"
        if spec.kind in ("categorical", "boolean"):
            if spec.encoder == "none":
                spec.encoder = "onehot" if (spec.cardinality or 0) <= ONEHOT_MAX else "target"
                fixes.append(f"'{spec.name}' needs an encoder; using {spec.encoder}.")
            spec.scaler = "none"
        if spec.include and spec.imputer == "none" and df[spec.name].isna().any():
            spec.imputer = "median" if spec.kind == "numeric" else "most_frequent"
            fixes.append(f"'{spec.name}' has missing values; filling with {spec.imputer}.")
        if spec.kind in ("categorical", "boolean") and spec.imputer in ("mean", "median"):
            spec.imputer = "most_frequent"
        if spec.kind == "datetime":
            spec.imputer = "median"  # date parts are always filled with their median
            spec.date_parts = spec.date_parts or list(DEFAULT_DATE_PARTS)
        features.append(spec)
    if not any(f.include for f in features):
        raise MLDataError("Select at least one feature column.")
    models = [
        m for m in plan.models if m in MODEL_REGISTRY and plan.task in MODEL_REGISTRY[m].tasks
    ]
    if not models:
        models = list(DEFAULT_MODELS[plan.task])
        fixes.append("No valid models were selected; using the defaults.")
    return plan.model_copy(update={"features": features, "models": models}), fixes

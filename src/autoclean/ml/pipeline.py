"""Turn an ML plan into a scikit-learn preprocessing pipeline and a train/test split."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from autoclean.cleaning.ops import is_missing, numbers_from_text
from autoclean.ml.models import DEFAULT_DATE_PARTS, FeatureSpec, MLDataError, MLPlan
from autoclean.ml.transformers import DateTimeFeatures, NumberParser, TextValues

MIN_ROWS = 10
_SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def _imputer(strategy: str, numeric: bool) -> SimpleImputer | None:
    if strategy == "none":
        return None
    if strategy == "constant":
        return SimpleImputer(strategy="constant", fill_value=0 if numeric else "(missing)")
    return SimpleImputer(strategy=strategy)


def _feature_pipeline(spec: FeatureSpec, task: str) -> Pipeline:
    steps: list[tuple[str, object]] = []
    if spec.kind == "datetime":
        steps.append(("dates", DateTimeFeatures(tuple(spec.date_parts or DEFAULT_DATE_PARTS))))
        steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
    elif spec.kind == "numeric":
        steps.append(("parse", NumberParser()))
        imputer = _imputer(spec.imputer, numeric=True)
        if imputer is not None:
            steps.append(("impute", imputer))
    else:  # categorical / boolean
        steps.append(("text", TextValues()))
        steps.append(
            ("impute", _imputer(spec.imputer, numeric=False)
             or SimpleImputer(strategy="constant", fill_value="(missing)"))
        )  # fmt: skip
        if spec.encoder == "onehot":
            steps.append(
                (
                    "encode",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                )
            )
        elif spec.encoder == "target":
            target_type = "continuous" if task == "regression" else "auto"
            steps.append(("encode", TargetEncoder(target_type=target_type, random_state=0)))
        else:
            steps.append(
                ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
            )
    if spec.scaler in _SCALERS and spec.kind in ("numeric", "datetime"):
        steps.append(("scale", _SCALERS[spec.scaler]()))
    return Pipeline(steps)


def build_preprocessor(plan: MLPlan) -> ColumnTransformer:
    """One small pipeline per feature, so every step maps to a row of the plan."""
    transformers = [
        (spec.name, _feature_pipeline(spec, plan.task), [spec.name]) for spec in plan.included()
    ]
    if not transformers:
        raise MLDataError("The plan has no features to use.")
    return ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    ).set_output(transform="pandas")


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    dropped_target_rows: int = 0
    stratified: bool = False
    warnings: list[str] = field(default_factory=list)


def prepare_target(series: pd.Series, task: str) -> pd.Series:
    if task == "regression":
        return pd.to_numeric(numbers_from_text(series), errors="coerce").astype("float64")
    return series.map(lambda v: np.nan if is_missing(v) else str(v)).astype(object)


def split_data(df: pd.DataFrame, plan: MLPlan) -> PreparedData:
    """Drop rows without a target, then split before anything is fitted."""
    if plan.target not in df.columns:
        raise MLDataError(f"Target column '{plan.target}' does not exist.")
    columns = [f.name for f in plan.included()]
    missing_columns = [c for c in columns if c not in df.columns]
    if missing_columns:
        raise MLDataError(f"Columns not found: {', '.join(missing_columns)}")
    y = prepare_target(df[plan.target], plan.task)
    keep = y.notna()
    dropped = int((~keep).sum())
    X, y = df.loc[keep, columns], y[keep]
    if len(y) < MIN_ROWS:
        raise MLDataError(
            f"Need at least {MIN_ROWS} rows with a '{plan.target}' value to train; found {len(y)}."
        )
    warnings_: list[str] = []
    stratify = None
    if plan.task == "classification":
        counts = y.value_counts()
        if len(counts) < 2:
            raise MLDataError(f"'{plan.target}' has only one class; nothing to predict.")
        n_test = int(np.ceil(len(y) * plan.test_size))
        if plan.stratify and counts.min() >= 2 and n_test >= len(counts):
            stratify = y
        elif plan.stratify:
            warnings_.append(
                "Some classes are too rare for a stratified split; using a random split instead."
            )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=plan.test_size, random_state=plan.random_state, stratify=stratify
    )
    if dropped:
        warnings_.append(f"{dropped:,} row(s) without a target value were left out.")
    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        dropped_target_rows=dropped,
        stratified=stratify is not None,
        warnings=warnings_,
    )

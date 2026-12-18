"""Target suggestions, task detection and quick feature importance."""

from __future__ import annotations

import logging
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from autoclean.cleaning.ops import is_number, numbers_from_text
from autoclean.ml.models import TargetSuggestion, TaskType
from autoclean.profiling import DatasetProfile

logger = logging.getLogger(__name__)

_TARGET_NAMES = re.compile(
    r"target|label|class|outcome|result|churn|status|default|fraud|survived|"
    r"converted|price|sales|revenue|amount|score|rating|^y$",
    re.IGNORECASE,
)
_MAX_CLASSES = 50
_MI_ROWS = 5_000


def infer_task(series: pd.Series) -> TaskType:
    """Regression for continuous numbers, classification for everything else."""
    values = series.dropna()
    if is_number(values):
        integral = bool((values.round() == values).all())
        if values.nunique() > 20 or not integral:
            return "regression"
    return "classification"


def suggest_targets(
    df: pd.DataFrame, profile: DatasetProfile, limit: int = 8
) -> list[TargetSuggestion]:
    """Rank columns by how plausible they are as a prediction target."""
    out: list[TargetSuggestion] = []
    last = df.columns[-1] if len(df.columns) else None
    for cp in profile.column_profiles:
        if cp.kind in ("identifier", "empty", "constant", "text") or cp.missing_pct > 0.5:
            continue
        if cp.name not in df.columns:
            continue
        task = infer_task(df[cp.name])
        classes = cp.unique if task == "classification" else None
        if task == "classification" and not 2 <= cp.unique <= _MAX_CLASSES:
            continue
        if cp.kind == "datetime":
            continue
        score = 1.0 - cp.missing_pct
        reasons = []
        if _TARGET_NAMES.search(cp.name):
            score += 3
            reasons.append("its name suggests an outcome")
        if task == "classification":
            score += 1.0 if cp.unique == 2 else 0.5
            reasons.append(f"{cp.unique} classes → classification")
        else:
            reasons.append("continuous numbers → regression")
        if cp.name == last:
            score += 0.5
            reasons.append("last column")
        if cp.missing:
            reasons.append(f"{cp.missing_pct:.0%} missing (those rows are dropped)")
        out.append(
            TargetSuggestion(
                column=cp.name,
                task=task,
                classes=classes,
                missing_pct=cp.missing_pct,
                score=round(score, 3),
                reason="; ".join(reasons).capitalize(),
            )
        )
    out.sort(key=lambda t: -t.score)
    return out[:limit]


def _encode_for_mi(series: pd.Series) -> tuple[np.ndarray, bool]:
    """Numeric vector for mutual information, plus whether it is discrete."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("float64").fillna(-1).to_numpy(), True
    if pd.api.types.is_datetime64_any_dtype(series):
        seconds = (series - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        return seconds.fillna(seconds.median()).fillna(0).to_numpy(dtype="float64"), False
    if is_number(series):
        values = series.astype("float64")
        return values.fillna(values.median()).fillna(0).to_numpy(), False
    parsed = numbers_from_text(series)
    if parsed.notna().mean() > 0.9:
        return parsed.fillna(parsed.median()).fillna(0).to_numpy(dtype="float64"), False
    codes = series.map(lambda v: str(v)).astype("category").cat.codes
    return codes.to_numpy(dtype="float64"), True


def feature_importance(
    df: pd.DataFrame, target: str, task: TaskType, features: list[str]
) -> dict[str, float]:
    """Mutual information between each feature and the target, scaled to 0–1."""
    if not features:
        return {}
    data = df[[*features, target]].dropna(subset=[target])
    if len(data) > _MI_ROWS:
        data = data.sample(_MI_ROWS, random_state=0)
    if len(data) < 5:
        return {}
    try:
        encoded = [_encode_for_mi(data[f]) for f in features]
        X = np.column_stack([e[0] for e in encoded])
        discrete = [e[1] for e in encoded]
        y_raw = data[target]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task == "classification":
                y = y_raw.map(str).astype("category").cat.codes.to_numpy()
                scores = mutual_info_classif(X, y, discrete_features=discrete, random_state=0)
            else:
                y = pd.to_numeric(numbers_from_text(y_raw), errors="coerce").to_numpy(
                    dtype="float64"
                )
                mask = np.isfinite(y)
                scores = mutual_info_regression(
                    X[mask], y[mask], discrete_features=discrete, random_state=0
                )
    except (ValueError, TypeError) as exc:
        logger.info("Feature importance skipped: %s", exc)
        return {}
    top = float(np.max(scores)) if len(scores) else 0.0
    return {
        f: round(float(s) / top, 4) if top > 0 else 0.0
        for f, s in zip(features, scores, strict=True)
    }

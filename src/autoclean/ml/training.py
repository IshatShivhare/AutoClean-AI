"""Train and compare baseline models on a prepared split."""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from autoclean.ml.models import ImportanceItem, MLPlan, ModelScore, TrainingResult
from autoclean.ml.pipeline import PreparedData, build_preprocessor

logger = logging.getLogger(__name__)

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    tasks: tuple[str, ...]
    factory: Callable[[str, int], object]


def _dummy(task, seed):
    return DummyClassifier(strategy="prior") if task == "classification" else DummyRegressor()


def _forest(task, seed):
    cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
    return cls(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1)


def _hist_gb(task, seed):
    cls = (
        HistGradientBoostingClassifier
        if task == "classification"
        else HistGradientBoostingRegressor
    )
    return cls(random_state=seed)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec("dummy", "Baseline (no learning)", ("classification", "regression"), _dummy),
        ModelSpec("logistic", "Logistic regression", ("classification",),
                  lambda t, s: LogisticRegression(max_iter=2000)),
        ModelSpec("ridge", "Ridge regression", ("regression",), lambda t, s: Ridge()),
        ModelSpec("random_forest", "Random forest", ("classification", "regression"), _forest),
        ModelSpec("hist_gb", "Gradient boosting", ("classification", "regression"), _hist_gb),
    ]
}  # fmt: skip

PRIMARY = {"classification": ("f1_macro", "Macro F1"), "regression": ("r2", "R²")}
CV_MAX_ROWS = 50_000  # cross-validation runs on a sample above this; final fit uses every row


def _test_metrics(task: str, model: Pipeline, X, y) -> dict[str, float]:
    predicted = model.predict(X)
    if task == "regression":
        return {
            "r2": float(r2_score(y, predicted)) if len(y) > 1 else float("nan"),
            "mae": float(mean_absolute_error(y, predicted)),
            "rmse": float(root_mean_squared_error(y, predicted)),
        }
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1_macro": float(f1_score(y, predicted, average="macro", zero_division=0)),
    }
    if hasattr(model, "predict_proba") and y.nunique() > 1:
        try:
            proba = model.predict_proba(X)
            classes = list(model.classes_)
            if len(classes) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y, proba[:, 1], labels=classes))
            elif set(y.unique()) <= set(classes):
                metrics["roc_auc"] = float(
                    roc_auc_score(y, proba, multi_class="ovr", labels=classes)
                )
        except ValueError:
            pass
    return metrics


def _cv_folds(task: str, prepared: PreparedData) -> int | None:
    n = len(prepared.y_train)
    folds = min(5, n // 4)
    if task == "classification":
        folds = min(folds, int(prepared.y_train.value_counts().min()))
    return folds if folds >= 2 else None


def _clean(value: float) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), 6)


def train_models(
    prepared: PreparedData, plan: MLPlan, progress: Progress | None = None
) -> tuple[TrainingResult, Pipeline]:
    """Cross-validate each model on the training split, then score it on the test split."""
    progress = progress or (lambda _p, _m: None)
    task = plan.task
    metric, metric_label = PRIMARY[task]
    folds = _cv_folds(task, prepared)
    cv = None
    if folds:
        splitter = StratifiedKFold if task == "classification" else KFold
        cv = splitter(n_splits=folds, shuffle=True, random_state=plan.random_state)
    keys = [k for k in plan.models if k in MODEL_REGISTRY and task in MODEL_REGISTRY[k].tasks]
    preprocessor = build_preprocessor(plan)
    scores: list[ModelScore] = []
    fitted: dict[str, Pipeline] = {}
    warnings_list = list(prepared.warnings)
    if not folds:
        warnings_list.append(
            "Too few rows for cross-validation; models are compared on the test split only."
        )
    cv_X, cv_y = prepared.X_train, prepared.y_train
    if cv is not None and len(cv_y) > CV_MAX_ROWS:
        cv_X = cv_X.sample(CV_MAX_ROWS, random_state=plan.random_state)
        cv_y = cv_y.loc[cv_X.index]
        warnings_list.append(
            f"Cross-validation used a random sample of {CV_MAX_ROWS:,} training rows to keep "
            "training fast; final models are fitted on every training row."
        )

    for number, key in enumerate(keys):
        spec = MODEL_REGISTRY[key]
        progress(number / max(len(keys), 1) * 0.85, f"Training {spec.name}")
        model = Pipeline(
            [("prep", clone(preprocessor)), ("model", spec.factory(task, plan.random_state))]
        )
        score = ModelScore(key=key, name=spec.name)
        started = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if cv is not None:
                    cv_scores = cross_val_score(
                        model,
                        cv_X,
                        cv_y,
                        cv=cv,
                        scoring=metric,
                        error_score="raise",
                    )
                    score.cv_mean = _clean(float(np.mean(cv_scores)))
                    score.cv_std = _clean(float(np.std(cv_scores)))
                model.fit(prepared.X_train, prepared.y_train)
                score.test = {
                    k: v
                    for k, v in (
                        (k, _clean(v))
                        for k, v in _test_metrics(
                            task, model, prepared.X_test, prepared.y_test
                        ).items()
                    )
                    if v is not None
                }
            fitted[key] = model
        except Exception as exc:  # one failing model should not stop the others
            logger.info("Model %s failed: %s", key, exc)
            score.error = str(exc)[:300]
        score.fit_seconds = round(time.perf_counter() - started, 3)
        scores.append(score)

    candidates = [s for s in scores if s.error is None and s.key in fitted]
    if not candidates:
        raise RuntimeError(
            "Every model failed to train: " + "; ".join(s.error or "" for s in scores)
        )

    def rank(s: ModelScore) -> float:
        value = s.cv_mean if s.cv_mean is not None else s.test.get(metric)
        return -np.inf if value is None else value

    learned = [s for s in candidates if s.key != "dummy"] or candidates
    best = max(learned, key=rank)
    best_model = fitted[best.key]

    progress(0.9, "Measuring feature importance")
    importance = _importance(best_model, prepared, metric, plan.random_state)

    prep = best_model.named_steps["prep"]
    names = [str(n) for n in prep.get_feature_names_out()]
    labels = cm = None
    if task == "classification":
        labels = [str(c) for c in best_model.classes_]
        cm = confusion_matrix(prepared.y_test, best_model.predict(prepared.X_test), labels=labels)
        cm = [[int(v) for v in row] for row in cm]
    baseline = next((s for s in scores if s.key == "dummy"), None)
    if baseline and rank(best) <= rank(baseline):
        warnings_list.append(
            "No model beats the baseline; the features may not predict the target."
        )

    result = TrainingResult(
        task=task,
        target=plan.target,
        primary_metric=metric,
        metric_label=metric_label,
        rows_train=len(prepared.y_train),
        rows_test=len(prepared.y_test),
        dropped_target_rows=prepared.dropped_target_rows,
        n_features_in=prepared.X_train.shape[1],
        n_features_out=len(names),
        feature_names_out=names,
        cv_folds=folds,
        scores=scores,
        best_model=best.key,
        importance=importance,
        class_labels=labels,
        confusion_matrix=cm,
        warnings=warnings_list,
    )
    progress(1.0, "Done")
    return result, best_model


def _importance(
    model: Pipeline, prepared: PreparedData, metric: str, seed: int
) -> list[ImportanceItem]:
    X, y = prepared.X_test, prepared.y_test
    if len(y) < 10:
        X, y = prepared.X_train, prepared.y_train
    if len(y) > 2_000:
        X = X.sample(2_000, random_state=seed)
        y = y.loc[X.index]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = permutation_importance(
                model, X, y, scoring=metric, n_repeats=5, random_state=seed
            )
    except Exception as exc:
        logger.info("Permutation importance skipped: %s", exc)
        return []
    items = [
        ImportanceItem(feature=str(name), importance=round(float(m), 6), std=round(float(s), 6))
        for name, m, s in zip(
            X.columns, result.importances_mean, result.importances_std, strict=True
        )
    ]
    return sorted(items, key=lambda i: -i.importance)[:20]

"""Render EDA, cleaning and training results as HTML fragments and a standalone report."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import cache
from importlib import resources
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup

from autoclean import __version__
from autoclean.cleaning.models import CleaningResult
from autoclean.ml.models import MLPlan, TrainingResult
from autoclean.profiling import ColumnProfile, DatasetProfile
from autoclean.reporting import charts
from autoclean.reporting.format import fmt_bytes, fmt_int, fmt_metric, fmt_num, fmt_pct, truncate

INFERRED_LABELS = {
    "numeric": "numbers stored as text",
    "datetime": "dates stored as text",
    "epoch_s": "Unix timestamps",
    "epoch_ms": "Unix timestamps (ms)",
    "boolean": "yes/no values",
}
PLAN_LABELS = {
    "mean": "Mean",
    "median": "Median",
    "most_frequent": "Most common",
    "constant": "Fixed value",
    "onehot": "One column per category",
    "ordinal": "Number per category",
    "target": "Target encoding",
    "standard": "Standard",
    "robust": "Robust",
    "minmax": "0 to 1",
}
METRIC_LABELS = {
    "f1_macro": "Macro F1",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC AUC",
    "r2": "R²",
    "mae": "MAE",
    "rmse": "RMSE",
}


@cache
def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("autoclean.reporting", "templates"),
        autoescape=select_autoescape(["html", "j2"], default=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(
        charts=charts,
        fmt_int=fmt_int,
        fmt_num=fmt_num,
        fmt_pct=fmt_pct,
        fmt_metric=fmt_metric,
        fmt_bytes=fmt_bytes,
        truncate=truncate,
        metric_label=lambda key: METRIC_LABELS.get(key, key),
        plan_label=lambda key: PLAN_LABELS.get(key, "") if key and key != "none" else "—",
        inferred_label=lambda key: INFERRED_LABELS.get(key or "", key),
    )
    return env


def _static(name: str) -> str:
    return (
        resources.files("autoclean.reporting").joinpath("static", name).read_text(encoding="utf-8")
    )


def report_css() -> str:
    return _static("report.css")


def report_js() -> str:
    return _static("report.js")


# --------------------------------------------------------------------- EDA


def _column_view(cp: ColumnProfile) -> dict[str, Any]:
    view: dict[str, Any] = {"c": cp, "svg": None, "headers": [], "rows": []}
    if cp.numeric and cp.numeric.histogram and cp.kind != "identifier":
        hist = cp.numeric.histogram
        view["svg"] = charts.column_chart(
            hist.labels, hist.counts, label=f"Distribution of {cp.name}"
        )
        view["headers"] = ["Range", "Rows"]
        view["rows"] = [
            [label, fmt_int(n)] for label, n in zip(hist.labels, hist.counts, strict=True)
        ]
        stats = cp.numeric
        view["stats"] = [
            ("Min", fmt_num(stats.min)),
            ("Median", fmt_num(stats.median)),
            ("Max", fmt_num(stats.max)),
            ("Mean", fmt_num(stats.mean)),
            ("Std dev", fmt_num(stats.std)),
            ("Outliers", fmt_int(stats.outliers)),
        ]
    elif cp.datetime and cp.datetime.histogram:
        hist = cp.datetime.histogram
        view["svg"] = charts.column_chart(hist.labels, hist.counts, label=f"Dates in {cp.name}")
        view["headers"] = ["From", "Rows"]
        view["rows"] = [
            [label, fmt_int(n)] for label, n in zip(hist.labels, hist.counts, strict=True)
        ]
        view["stats"] = [
            ("Earliest", (cp.datetime.min or "")[:10]),
            ("Latest", (cp.datetime.max or "")[:10]),
        ]
    elif cp.top_values and cp.kind != "identifier":
        top = cp.top_values[:8]
        items = [(t.value, t.count, fmt_int(t.count)) for t in top]
        view["svg"] = charts.bar_list(items, label=f"Most common values in {cp.name}", width=340)
        view["headers"] = ["Value", "Rows"]
        view["rows"] = [[t.value, fmt_int(t.count)] for t in cp.top_values]
    return view


def eda_context(profile: DatasetProfile) -> dict[str, Any]:
    missing = sorted(
        (c for c in profile.column_profiles if c.missing), key=lambda c: -c.missing_pct
    )[:20]
    missing_items = [(c.name, c.missing_pct, fmt_pct(c.missing_pct)) for c in missing]
    corr = profile.correlations
    corr_svg = pairs = None
    if corr:
        corr_svg = charts.heatmap(
            corr.columns, corr.columns, corr.matrix, label="Correlation matrix", kind="diverging"
        )
        seen = []
        for i, a in enumerate(corr.columns):
            for j in range(i + 1, len(corr.columns)):
                value = corr.matrix[i][j]
                if value is not None:
                    seen.append((a, corr.columns[j], value))
        pairs = sorted(seen, key=lambda p: -abs(p[2]))[:10]
    return {
        "profile": profile,
        "missing_svg": charts.bar_list(missing_items, label="Missing values by column")
        if missing_items
        else None,
        "missing_rows": [[c.name, fmt_int(c.missing), fmt_pct(c.missing_pct, 1)] for c in missing],
        "corr_svg": corr_svg,
        "corr_pairs": pairs,
        "columns": [_column_view(c) for c in profile.column_profiles],
        "kinds": sorted(profile.kinds.items(), key=lambda kv: -kv[1]),
    }


def render_eda(profile: DatasetProfile) -> Markup:
    return Markup(_env().get_template("_eda.html.j2").render(**eda_context(profile)))


# ---------------------------------------------------------------- cleaning


def comparison_rows(before: DatasetProfile, after: DatasetProfile) -> list[tuple[str, str, str]]:
    def wrong_types(p: DatasetProfile) -> int:
        return sum(
            1
            for c in p.column_profiles
            if c.inferred in ("numeric", "datetime", "epoch_s", "epoch_ms", "boolean")
        )

    def variants(p: DatasetProfile) -> int:
        return sum(len(c.variant_groups) for c in p.column_profiles)

    def placeholders(p: DatasetProfile) -> int:
        return sum(c.placeholder_count for c in p.column_profiles)

    return [
        ("Rows", fmt_int(before.rows), fmt_int(after.rows)),
        ("Columns", fmt_int(before.columns), fmt_int(after.columns)),
        ("Missing cells", fmt_int(before.missing_cells), fmt_int(after.missing_cells)),
        ("Duplicate rows", fmt_int(before.duplicate_rows), fmt_int(after.duplicate_rows)),
        ("Columns with the wrong type", fmt_int(wrong_types(before)), fmt_int(wrong_types(after))),
        ("Labels spelled several ways", fmt_int(variants(before)), fmt_int(variants(after))),
        ("Placeholder values", fmt_int(placeholders(before)), fmt_int(placeholders(after))),
    ]


def render_cleaning(
    result: CleaningResult,
    before: DatasetProfile | None = None,
    after: DatasetProfile | None = None,
) -> Markup:
    template = _env().get_template("_cleaning.html.j2")
    comparison = comparison_rows(before, after) if before and after else None
    return Markup(template.render(result=result, comparison=comparison))


# ---------------------------------------------------------------- training


def training_context(result: TrainingResult, plan: MLPlan | None = None) -> dict[str, Any]:
    metric = result.primary_metric
    scores = sorted(
        result.scores,
        key=lambda s: -(s.cv_mean if s.cv_mean is not None else s.test.get(metric, float("-inf"))),
    )
    test_keys = [k for k in METRIC_LABELS if any(k in s.test for s in result.scores)]
    importance_items = [
        (i.feature, max(i.importance, 0.0), fmt_num(i.importance)) for i in result.importance[:12]
    ]
    cm_svg = None
    if result.confusion_matrix and result.class_labels:
        labels = [truncate(c, 14) for c in result.class_labels]
        cm_svg = charts.heatmap(
            labels, labels, result.confusion_matrix, label="Confusion matrix",
            kind="sequential", show_values=True,
            tip_format=lambda actual, predicted, n: f"Actual {actual}, predicted {predicted}: {int(n or 0):,}",
        )  # fmt: skip
    best = result.best()
    primary = best.cv_mean if best.cv_mean is not None else best.test.get(metric)
    return {
        "r": result,
        "plan": plan,
        "scores": scores,
        "test_keys": test_keys,
        "best": best,
        "primary": primary,
        "importance_svg": charts.bar_list(
            importance_items, label="Permutation importance", label_width=140
        )
        if importance_items
        else None,
        "importance_rows": [
            [i.feature, fmt_num(i.importance), fmt_num(i.std)] for i in result.importance
        ],
        "cm_svg": cm_svg,
        "meter": lambda value: (
            charts.meter(value if metric != "r2" else max(value or 0, 0), label=f"{fmt_num(value)}")
            if value is not None
            else ""
        ),
    }


def render_training(result: TrainingResult, plan: MLPlan | None = None) -> Markup:
    return Markup(_env().get_template("_training.html.j2").render(**training_context(result, plan)))


# ------------------------------------------------------------------ report


def render_report(
    *,
    name: str,
    raw_profile: DatasetProfile,
    cleaning: CleaningResult | None = None,
    clean_profile: DatasetProfile | None = None,
    plan: MLPlan | None = None,
    training: TrainingResult | None = None,
    notes: list[str] | None = None,
) -> str:
    """A single self-contained HTML file (inline CSS and JS, no external requests)."""
    template = _env().get_template("report.html.j2")
    return template.render(
        name=name,
        generated=datetime.now(UTC).strftime("%d %B %Y, %H:%M UTC"),
        version=__version__,
        css=Markup(report_css()),
        js=Markup(report_js()),
        raw_eda=render_eda(raw_profile),
        cleaning=render_cleaning(cleaning, raw_profile, clean_profile) if cleaning else None,
        clean_eda=render_eda(clean_profile) if clean_profile else None,
        training=render_training(training, plan) if training else None,
        notes=notes or [],
    )

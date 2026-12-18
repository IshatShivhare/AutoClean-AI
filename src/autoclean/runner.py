"""Headless end-to-end run: file in, bundle out (used by the CLI)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from autoclean.bundle import cleaning_files, model_files, write_zip
from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.rules import detect_issues
from autoclean.io import is_semi_structured, read_table
from autoclean.llm.cleaning_advisor import advise_cleaning
from autoclean.llm.client import LLMClient
from autoclean.llm.ml_advisor import advise_ml_plan
from autoclean.ml.analysis import suggest_targets
from autoclean.ml.pipeline import split_data
from autoclean.ml.planner import build_ml_plan, validate_plan
from autoclean.ml.training import train_models
from autoclean.profiling import profile_frame
from autoclean.reporting import render_report
from autoclean.semistructured import find_record_paths

logger = logging.getLogger(__name__)
Echo = Callable[[str], None]


@dataclass
class RunSummary:
    bundle: Path
    rows_before: int
    rows_after: int
    steps_applied: int
    used_ai: bool
    target: str | None = None
    best_model: str | None = None
    score: float | None = None
    metric: str | None = None
    notes: list[str] = field(default_factory=list)


def run_pipeline(
    source: str | Path,
    output: str | Path,
    *,
    target: str | None = None,
    llm: LLMClient | None = None,
    share_samples: bool = False,
    record_path: str | None = None,
    echo: Echo = print,
) -> RunSummary:
    source = Path(source)
    notes: list[str] = []
    if is_semi_structured(source) and record_path is None:
        candidates = find_record_paths(source)
        if not candidates:
            raise ValueError("No repeating records were found in the file.")
        record_path = candidates[0].path
        echo(f"Using records at {candidates[0].label} ({candidates[0].records:,} records)")
    raw = read_table(source, record_path=record_path)
    echo(f"Loaded {len(raw):,} rows x {raw.shape[1]} columns")

    raw_profile = profile_frame(raw)
    rules = detect_issues(raw_profile)
    advice = advise_cleaning(raw, raw_profile, rules, llm, share_samples=share_samples)
    notes += advice.notes
    plan = CleaningPlan(steps=[s.to_step() for s in advice.suggestions])
    echo(
        f"{len(plan.steps)} cleaning step(s) suggested{' with AI review' if advice.used_ai else ''}"
    )
    cleaned, result = apply_plan(raw, plan)
    for step in result.steps:
        echo(f"  [{step.status:>9}] {step.message}")
    clean_profile = profile_frame(cleaned)
    files = cleaning_files(plan, result, raw, cleaned)

    summary = RunSummary(
        bundle=Path(output),
        rows_before=len(raw),
        rows_after=len(cleaned),
        steps_applied=result.applied,
        used_ai=advice.used_ai,
        target=target,
        notes=notes,
    )
    ml_plan = training = None
    if target:
        if target not in cleaned.columns:
            options = ", ".join(t.column for t in suggest_targets(cleaned, clean_profile)) or "none"
            raise ValueError(
                f"Target '{target}' not found after cleaning. Suggested targets: {options}"
            )
        ml_plan = build_ml_plan(cleaned, clean_profile, target)
        ml_advice = advise_ml_plan(ml_plan, len(cleaned), llm, share_samples=share_samples)
        notes += ml_advice.notes
        ml_plan, fixes = validate_plan(ml_advice.plan, cleaned)
        notes += fixes
        prepared = split_data(cleaned, ml_plan)
        echo(f"Training {len(ml_plan.models)} model(s) to predict '{target}' ({ml_plan.task})")
        training, model = train_models(prepared, ml_plan)
        files.update(model_files(ml_plan, training, model, prepared))
        best = training.best()
        summary.best_model = best.name
        summary.metric = training.metric_label
        summary.score = (
            best.cv_mean if best.cv_mean is not None else best.test.get(training.primary_metric)
        )
        echo(f"Best model: {best.name} ({training.metric_label} {summary.score:.3f})")

    files["report.html"] = render_report(
        name=source.name,
        raw_profile=raw_profile,
        cleaning=result,
        clean_profile=clean_profile,
        plan=ml_plan,
        training=training,
        notes=notes,
    ).encode("utf-8")
    write_zip(output, source.name, files)
    echo(f"Wrote {output}")
    return summary

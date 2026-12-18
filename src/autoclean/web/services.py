"""The work behind each API call, run as background jobs."""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Callable

import joblib
import pandas as pd

from autoclean.bundle import PREDICT_SCRIPT, cleaning_files, readme, transformed_split
from autoclean.cleaning import CleaningPlan, CleaningResult, PlanStep, Suggestion, apply_plan
from autoclean.cleaning.rules import detect_issues
from autoclean.config import Settings
from autoclean.io import (
    DataLoadError,
    UnsupportedFormatError,
    is_semi_structured,
    load_frame,
    read_table,
    save_frame,
)
from autoclean.llm.cleaning_advisor import advise_cleaning
from autoclean.llm.client import LLMClient, RateLimiter
from autoclean.llm.ml_advisor import advise_ml_plan
from autoclean.ml.models import MLDataError, MLPlan, TrainingResult
from autoclean.ml.pipeline import split_data
from autoclean.ml.planner import build_ml_plan, validate_plan
from autoclean.ml.training import train_models
from autoclean.profiling import DatasetProfile, profile_frame
from autoclean.reporting import render_report
from autoclean.semistructured import RecordPath, find_record_paths
from autoclean.web.jobs import Progress, UserError
from autoclean.web.store import Project, ProjectStore

logger = logging.getLogger(__name__)

LLMFactory = Callable[[], LLMClient | None]


class Services:
    def __init__(self, store: ProjectStore, settings: Settings, llm_factory: LLMFactory):
        self.store = store
        self.settings = settings
        self.llm_factory = llm_factory
        self.limiter = RateLimiter(settings.ai_calls_per_hour)  # per browser session
        self.total_limiter = RateLimiter(settings.ai_calls_per_hour_total)  # whole server

    # --------------------------------------------------------------- loading

    def raw_frame(self, project_id: str) -> pd.DataFrame:
        return load_frame(self.store.path(project_id, "raw.parquet"))

    def clean_frame(self, project_id: str) -> pd.DataFrame:
        return load_frame(self.store.path(project_id, "clean.parquet"))

    def profile(self, project_id: str, stage: str = "raw") -> DatasetProfile | None:
        return self.store.read_json(project_id, f"profile_{stage}.json", DatasetProfile)

    def record_paths(self, project_id: str) -> list[RecordPath]:
        return [
            RecordPath(**item)
            for item in self.store.read_json(project_id, "record_paths.json") or []
        ]

    def _llm(self, project: Project) -> tuple[LLMClient | None, list[str]]:
        if not project.ai_enabled:
            return None, []
        llm = self.llm_factory()
        if llm is None:
            return None, []
        if not self.limiter.allow(project.owner) or not self.total_limiter.allow("*"):
            return None, [
                "The hourly AI limit was reached, so these suggestions are rule-based only."
            ]
        return llm, []

    # ------------------------------------------------------------------ jobs

    def ingest(self, project: Project, *, progress: Progress) -> None:
        progress(0.05, "Reading the file")
        source = self.store.source_path(project)
        if not is_semi_structured(source):
            self._load(project, None, progress)
            return
        try:
            candidates = find_record_paths(source)
        except ValueError as exc:
            raise UserError(str(exc)) from exc
        self.store.write_json(project.id, "record_paths.json", [c.to_dict() for c in candidates])
        if not candidates:
            raise UserError("No repeating records were found. The file needs a list of objects.")
        if len(candidates) == 1:
            self.store.update_project(project.id, record_path=candidates[0].path)
            self._load(project, candidates[0].path, progress)
        else:
            progress(1.0, "Choose which records to turn into rows")

    def load_records(self, project: Project, record_path: str, *, progress: Progress) -> None:
        if record_path not in {c.path for c in self.record_paths(project.id)}:
            raise UserError("That record path is not one of the options found in the file.")
        self.store.update_project(project.id, record_path=record_path)
        self.store.invalidate(project.id, "raw")
        self._load(project, record_path, progress)

    def _load(self, project: Project, record_path: str | None, progress: Progress) -> None:
        try:
            df = read_table(self.store.source_path(project), record_path=record_path)
        except (DataLoadError, UnsupportedFormatError, ValueError) as exc:
            raise UserError(f"The file could not be read: {exc}") from exc
        if df.empty or df.shape[1] == 0:
            raise UserError("The file has no rows of data.")
        save_frame(df, self.store.path(project.id, "raw.parquet"))
        progress(0.4, f"Profiling {df.shape[1]} columns")
        self.store.write_json(project.id, "profile_raw.json", profile_frame(df))
        self.store.touch(project.id)

    def suggest(self, project: Project, *, progress: Progress) -> None:
        progress(0.1, "Checking every column")
        df = self.raw_frame(project.id)
        profile = self.profile(project.id, "raw") or profile_frame(df)
        rules = detect_issues(profile)
        llm, notes = self._llm(project)
        if llm is not None:
            progress(0.35, "Asking Gemini to review the suggestions")
        advice = advise_cleaning(
            df,
            profile,
            rules,
            llm,
            share_samples=project.share_samples,
            sample_values=self.settings.sample_values_per_column,
        )
        # Suggestions are advice only: cleaned data and models do not depend on them.
        self.store.path(project.id, "suggestions.json").unlink(missing_ok=True)
        self.store.write_json(
            project.id,
            "suggestions.json",
            {
                "suggestions": [s.model_dump() for s in advice.suggestions],
                "used_ai": advice.used_ai,
                "summary": advice.summary,
                "notes": notes + advice.notes,
                "discarded": advice.discarded,
            },
        )
        self.store.touch(project.id)

    def clean(self, project: Project, steps: list[PlanStep], *, progress: Progress) -> None:
        progress(0.1, f"Applying {len(steps)} step(s)")
        plan = CleaningPlan(steps=steps)
        cleaned, result = apply_plan(self.raw_frame(project.id), plan)
        if cleaned.empty:
            raise UserError(
                "These steps would remove every row. Untick the step that drops rows and try again."
            )
        self.store.invalidate(project.id, "clean")
        save_frame(cleaned, self.store.path(project.id, "clean.parquet"))
        self.store.write_json(project.id, "cleaning_plan.json", plan)
        self.store.write_json(project.id, "cleaning_result.json", result)
        progress(0.6, "Profiling the cleaned data")
        self.store.write_json(project.id, "profile_clean.json", profile_frame(cleaned))
        self.store.touch(project.id)

    def plan_ml(self, project: Project, target: str, *, progress: Progress) -> None:
        progress(0.1, "Measuring how each column relates to the target")
        df = self.clean_frame(project.id)
        profile = self.profile(project.id, "clean") or profile_frame(df)
        try:
            plan = build_ml_plan(df, profile, target)
        except MLDataError as exc:
            raise UserError(str(exc)) from exc
        llm, notes = self._llm(project)
        if llm is not None:
            progress(0.5, "Asking Gemini to review the plan")
        advice = advise_ml_plan(plan, len(df), llm, share_samples=project.share_samples)
        plan = advice.plan.model_copy(update={"notes": [*advice.plan.notes, *notes, *advice.notes]})
        self.store.invalidate(project.id, "ml_plan")
        self.store.write_json(project.id, "ml_plan.json", plan)
        self.store.touch(project.id)

    def train(self, project: Project, plan: MLPlan, *, progress: Progress) -> None:
        progress(0.02, "Checking the plan")
        df = self.clean_frame(project.id)
        try:
            plan, fixes = validate_plan(plan, df)
            prepared = split_data(df, plan)
        except MLDataError as exc:
            raise UserError(str(exc)) from exc
        plan = plan.model_copy(update={"notes": [*plan.notes, *fixes]})
        try:
            result, model = train_models(
                prepared, plan, progress=lambda p, m: progress(0.05 + 0.85 * p, m)
            )
        except RuntimeError as exc:
            raise UserError(str(exc)) from exc
        progress(0.95, "Saving the model")
        self.store.invalidate(project.id, "ml_plan")
        self.store.write_json(project.id, "ml_plan.json", plan)
        self.store.write_json(project.id, "training.json", result)
        joblib.dump(model, self.store.path(project.id, "model.joblib"))
        for name, data in transformed_split(model, prepared, plan.target).items():
            self.store.path(project.id, name.split("/")[-1]).write_bytes(data)
        self.store.touch(project.id)

    # --------------------------------------------------------------- outputs

    def cleaning_plan(self, project_id: str) -> CleaningPlan | None:
        return self.store.read_json(project_id, "cleaning_plan.json", CleaningPlan)

    def cleaning_result(self, project_id: str) -> CleaningResult | None:
        return self.store.read_json(project_id, "cleaning_result.json", CleaningResult)

    def ml_plan(self, project_id: str) -> MLPlan | None:
        return self.store.read_json(project_id, "ml_plan.json", MLPlan)

    def training(self, project_id: str) -> TrainingResult | None:
        return self.store.read_json(project_id, "training.json", TrainingResult)

    def suggestions(self, project_id: str) -> dict | None:
        data = self.store.read_json(project_id, "suggestions.json")
        if data:
            data["suggestions"] = [Suggestion.model_validate(s) for s in data["suggestions"]]
        return data

    def report_html(self, project: Project) -> str:
        raw = self.profile(project.id, "raw")
        if raw is None:
            raise UserError("The data has not been profiled yet.")
        training = self.training(project.id)
        return render_report(
            name=project.name,
            raw_profile=raw,
            cleaning=self.cleaning_result(project.id),
            clean_profile=self.profile(project.id, "clean"),
            plan=self.ml_plan(project.id) if training else None,
            training=training,
        )

    def bundle_bytes(self, project: Project) -> bytes:
        plan, result = self.cleaning_plan(project.id), self.cleaning_result(project.id)
        if plan is None or result is None:
            raise UserError("Apply cleaning steps before downloading the bundle.")
        files = cleaning_files(
            plan, result, self.raw_frame(project.id), self.clean_frame(project.id)
        )
        files["report.html"] = self.report_html(project).encode("utf-8")
        training = self.training(project.id)
        model_path = self.store.path(project.id, "model.joblib")
        if training and model_path.exists():
            model = joblib.load(model_path)
            prep = io.BytesIO()
            joblib.dump(model.named_steps["prep"], prep)
            files.update(
                {
                    "model/ml_plan.json": self.store.path(project.id, "ml_plan.json").read_bytes(),
                    "model/metrics.json": self.store.path(project.id, "training.json").read_bytes(),
                    "model/model.joblib": model_path.read_bytes(),
                    "model/preprocessor.joblib": prep.getvalue(),
                    "model/predict.py": PREDICT_SCRIPT.encode(),
                    "model/train.csv": self.store.path(project.id, "train.csv").read_bytes(),
                    "model/test.csv": self.store.path(project.id, "test.csv").read_bytes(),
                }
            )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("README.txt", readme(project.name, files))
            for member, data in sorted(files.items()):
                archive.writestr(member, data)
        return buffer.getvalue()

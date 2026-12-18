"""JSON API used by the browser UI."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request
from pydantic import TypeAdapter, ValidationError

from autoclean.cleaning import OPERATIONS, PlanStep
from autoclean.cleaning.operations import CATEGORY_LABELS, CATEGORY_ORDER
from autoclean.io import SUPPORTED_EXTENSIONS, extension_of
from autoclean.ml.analysis import suggest_targets
from autoclean.ml.models import MLPlan
from autoclean.ml.training import MODEL_REGISTRY
from autoclean.web.jobs import UserError
from autoclean.web.security import owned_project, owner_id
from autoclean.web.store import Project

bp = Blueprint("api", __name__, url_prefix="/api")

SAMPLE_FILE = Path(__file__).parent / "static" / "samples" / "customer_churn.csv"
MAX_STEPS = 300
_STEPS = TypeAdapter(list[PlanStep])
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _ctx():
    return current_app.extensions["autoclean"]


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _display_name(filename: str) -> str:
    name = re.split(r"[\\/]", filename)[-1]
    name = _CONTROL.sub("", name).strip() or "upload"
    return name[:120]


def _cell(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (list, dict)):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return (
            value.strftime("%Y-%m-%d") if value == value.normalize() else value.isoformat(sep=" ")
        )
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    return str(value)


def project_state(project: Project) -> dict[str, Any]:
    ctx = _ctx()
    stages = ctx.store.stages(project.id)
    job = ctx.store.active_job(project.id) or ctx.store.last_job(project.id)
    state: dict[str, Any] = {
        **project.public(),
        "stages": stages,
        "job": job.public() if job else None,
        "ai_available": ctx.settings.ai_available,
    }
    if stages["records"] and not stages["raw"]:
        state["record_paths"] = [c.to_dict() for c in ctx.services.record_paths(project.id)]
    for stage in ("raw", "clean"):
        profile = ctx.services.profile(project.id, stage) if stages[stage] else None
        if profile:
            state[f"{stage}_summary"] = {
                "rows": profile.rows,
                "columns": profile.columns,
                "missing_cells": profile.missing_cells,
                "duplicate_rows": profile.duplicate_rows,
                "column_names": [c.name for c in profile.column_profiles],
            }
    return state


def _start(project: Project, kind: str, func, *args):
    job = _ctx().jobs.submit(project.id, kind, func, project, *args)
    return jsonify(job=job.public(), project=project_state(project)), 202


def _json_body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise UserError("Expected a JSON object in the request body.")
    return data


# ------------------------------------------------------------------- general


@bp.get("/config")
def config():
    settings = _ctx().settings
    return jsonify(
        ai_available=settings.ai_available,
        model=settings.gemini_model if settings.ai_available else None,
        max_upload_mb=settings.max_upload_mb,
        extensions=sorted(SUPPORTED_EXTENSIONS),
    )


@bp.get("/operations")
def operations():
    return jsonify(
        operations={name: op.to_dict() for name, op in OPERATIONS.items()},
        categories=[{"key": k, "label": CATEGORY_LABELS[k]} for k in CATEGORY_ORDER],
        models={k: {"name": m.name, "tasks": list(m.tasks)} for k, m in MODEL_REGISTRY.items()},
    )


@bp.get("/jobs/<uuid:job_id>")
def job_status(job_id):
    job = _ctx().store.get_job(str(job_id))
    if job is None:
        return jsonify(error="Task not found."), 404
    owned_project(job.project_id)
    return jsonify(job=job.public())


# ------------------------------------------------------------------ projects


@bp.get("/projects")
def list_projects():
    projects = _ctx().store.list_projects(owner_id())
    return jsonify(projects=[project_state(p) for p in projects])


@bp.post("/projects")
def create_project():
    ctx = _ctx()
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise UserError("Choose a file to upload.")
    name = _display_name(upload.filename)
    ext = extension_of(name)
    if ext not in SUPPORTED_EXTENSIONS:
        raise UserError(
            f"'.{ext}' files are not supported. Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    project = ctx.store.create_project(
        owner_id(),
        name,
        ext,
        ai_enabled=_flag(request.form.get("ai_enabled"), True),
        share_samples=_flag(request.form.get("share_samples"), False),
    )
    target = ctx.store.source_path(project)
    upload.save(target)
    if target.stat().st_size == 0:
        ctx.store.delete_project(project.id)
        raise UserError("The file is empty.")
    return _start(project, "ingest", ctx.services.ingest)


@bp.post("/projects/sample")
def create_sample_project():
    ctx = _ctx()
    data = request.get_json(silent=True) or {}
    project = ctx.store.create_project(
        owner_id(),
        SAMPLE_FILE.name,
        "csv",
        ai_enabled=_flag(data.get("ai_enabled"), True),
        share_samples=_flag(data.get("share_samples"), False),
    )
    shutil.copyfile(SAMPLE_FILE, ctx.store.source_path(project))
    return _start(project, "ingest", ctx.services.ingest)


@bp.get("/projects/<uuid:project_id>")
def get_project(project_id):
    return jsonify(project=project_state(owned_project(project_id)))


@bp.patch("/projects/<uuid:project_id>")
def update_project(project_id):
    project = owned_project(project_id)
    data = _json_body()
    fields = {}
    if "ai_enabled" in data:
        fields["ai_enabled"] = int(_flag(data["ai_enabled"], project.ai_enabled))
    if "share_samples" in data:
        fields["share_samples"] = int(_flag(data["share_samples"], project.share_samples))
    if "name" in data and str(data["name"]).strip():
        fields["name"] = _display_name(str(data["name"]))
    _ctx().store.update_project(project.id, **fields)
    return jsonify(project=project_state(owned_project(project_id)))


@bp.delete("/projects/<uuid:project_id>")
def delete_project(project_id):
    project = owned_project(project_id)
    if _ctx().store.active_job(project.id):
        return jsonify(error="Wait for the running task to finish before deleting."), 409
    _ctx().store.delete_project(project.id)
    return jsonify(deleted=True)


@bp.post("/projects/<uuid:project_id>/records")
def choose_records(project_id):
    project = owned_project(project_id)
    record_path = _json_body().get("record_path")
    if not isinstance(record_path, str):
        raise UserError("Choose which records to use.")
    return _start(project, "records", _ctx().services.load_records, record_path)


@bp.get("/projects/<uuid:project_id>/preview")
def preview(project_id):
    project = owned_project(project_id)
    stage = request.args.get("stage", "raw")
    if stage not in ("raw", "clean") or not _ctx().store.stages(project.id)[stage]:
        return jsonify(error="That data is not available yet."), 404
    offset = max(0, request.args.get("offset", 0, type=int))
    limit = max(1, min(200, request.args.get("limit", 50, type=int)))
    services = _ctx().services
    df = services.raw_frame(project.id) if stage == "raw" else services.clean_frame(project.id)
    page = df.iloc[offset : offset + limit]
    return jsonify(
        columns=[str(c) for c in df.columns],
        dtypes=[str(t) for t in df.dtypes],
        rows=[[_cell(v) for v in row] for row in page.itertuples(index=False, name=None)],
        offset=offset,
        total=len(df),
    )


# ------------------------------------------------------------------ cleaning


@bp.get("/projects/<uuid:project_id>/suggestions")
def get_suggestions(project_id):
    project = owned_project(project_id)
    data = _ctx().services.suggestions(project.id)
    if data is None:
        return jsonify(error="No suggestions yet."), 404
    data["suggestions"] = [s.model_dump() for s in data["suggestions"]]
    plan = _ctx().services.cleaning_plan(project.id)
    data["applied_plan"] = plan.model_dump() if plan else None
    return jsonify(data)


@bp.post("/projects/<uuid:project_id>/suggestions")
def make_suggestions(project_id):
    project = owned_project(project_id)
    if not _ctx().store.stages(project.id)["raw"]:
        raise UserError("The data has not been loaded yet.")
    return _start(project, "suggestions", _ctx().services.suggest)


@bp.post("/projects/<uuid:project_id>/clean")
def clean(project_id):
    project = owned_project(project_id)
    if not _ctx().store.stages(project.id)["raw"]:
        raise UserError("The data has not been loaded yet.")
    steps = _STEPS.validate_python(_json_body().get("steps"))
    if len(steps) > MAX_STEPS:
        raise UserError(f"A plan can have at most {MAX_STEPS} steps.")
    unknown = sorted({s.operation for s in steps if s.operation not in OPERATIONS})
    if unknown:
        raise UserError(f"Unknown operation(s): {', '.join(unknown)}")
    return _start(project, "clean", _ctx().services.clean, steps)


# ------------------------------------------------------------------------ ML


def _require_clean(project: Project) -> None:
    if not _ctx().store.stages(project.id)["clean"]:
        raise UserError("Apply the cleaning steps first.")


@bp.get("/projects/<uuid:project_id>/targets")
def targets(project_id):
    project = owned_project(project_id)
    _require_clean(project)
    services = _ctx().services
    suggestions = suggest_targets(
        services.clean_frame(project.id), services.profile(project.id, "clean")
    )
    return jsonify(targets=[t.model_dump() for t in suggestions])


@bp.get("/projects/<uuid:project_id>/ml/plan")
def get_ml_plan(project_id):
    project = owned_project(project_id)
    plan = _ctx().services.ml_plan(project.id)
    if plan is None:
        return jsonify(error="No plan yet."), 404
    return jsonify(plan=plan.model_dump())


@bp.post("/projects/<uuid:project_id>/ml/plan")
def make_ml_plan(project_id):
    project = owned_project(project_id)
    _require_clean(project)
    target = _json_body().get("target")
    columns = _ctx().services.profile(project.id, "clean")
    if not isinstance(target, str) or columns is None or columns.column(target) is None:
        raise UserError("Choose a column from the cleaned data as the target.")
    return _start(project, "ml_plan", _ctx().services.plan_ml, target)


@bp.post("/projects/<uuid:project_id>/ml/train")
def train(project_id):
    project = owned_project(project_id)
    _require_clean(project)
    stored = _ctx().services.ml_plan(project.id)
    if stored is None:
        raise UserError("Plan the preparation first.")
    edited = MLPlan.model_validate(_json_body().get("plan"))
    return _start(project, "training", _ctx().services.train, merge_plan_edits(stored, edited))


EDITABLE_FEATURE_FIELDS = ("include", "imputer", "encoder", "scaler", "date_parts")


def merge_plan_edits(stored: MLPlan, edited: MLPlan) -> MLPlan:
    """Take only the user-editable choices from the browser; target, task and column kinds
    always come from the plan the server built."""
    if edited.target != stored.target:
        raise UserError("The target changed since the plan was made. Plan the preparation again.")
    edits = {f.name: f for f in edited.features}
    features = [
        spec.model_copy(update={k: getattr(edits[spec.name], k) for k in EDITABLE_FEATURE_FIELDS})
        if spec.name in edits
        else spec
        for spec in stored.features
    ]
    return stored.model_copy(
        update={"features": features, "models": edited.models, "test_size": edited.test_size}
    )


def register_api_errors(app) -> None:
    @app.errorhandler(ValidationError)
    def invalid(exc: ValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()))
        return jsonify(error=f"Invalid request: {where} {first.get('msg', '')}".strip()), 400

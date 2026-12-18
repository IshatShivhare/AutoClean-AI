"""HTML pages, server-rendered fragments and downloads."""

from __future__ import annotations

import io
from pathlib import Path

from flask import Blueprint, Response, abort, current_app, jsonify, render_template, send_file

from autoclean.cleaning.codegen import plan_to_script
from autoclean.reporting import render_cleaning, render_eda, render_training, report_css, report_js
from autoclean.web.security import REPORT_CSP, owned_project

bp = Blueprint("pages", __name__)

FRAGMENTS = ("eda-raw", "eda-clean", "cleaning", "training")
ASSETS = {"report.css": ("text/css", report_css), "report.js": ("text/javascript", report_js)}


def _ctx():
    return current_app.extensions["autoclean"]


def _stem(name: str) -> str:
    return Path(name).stem or "data"


@bp.get("/")
def index():
    return render_template("index.html")


@bp.get("/about")
def about():
    return render_template("about.html")


@bp.get("/healthz")
def healthz():
    return jsonify(status="ok")


@bp.get("/assets/<name>")
def asset(name: str):
    if name not in ASSETS:
        abort(404)
    mimetype, loader = ASSETS[name]
    response = Response(loader(), mimetype=mimetype)
    response.cache_control.public = True
    response.cache_control.max_age = 3600
    return response


@bp.get("/p/<uuid:project_id>")
def workspace(project_id):
    project = owned_project(project_id)
    return render_template("workspace.html", project=project)


@bp.get("/p/<uuid:project_id>/fragments/<name>")
def fragment(project_id, name: str):
    project = owned_project(project_id)
    if name not in FRAGMENTS:
        abort(404)
    services = _ctx().services
    if name in ("eda-raw", "eda-clean"):
        profile = services.profile(project.id, "raw" if name == "eda-raw" else "clean")
        html = render_eda(profile) if profile else None
    elif name == "cleaning":
        result = services.cleaning_result(project.id)
        html = (
            render_cleaning(
                result, services.profile(project.id, "raw"), services.profile(project.id, "clean")
            )
            if result
            else None
        )
    else:
        result = services.training(project.id)
        html = render_training(result, services.ml_plan(project.id)) if result else None
    if html is None:
        abort(404)
    return Response(str(html), mimetype="text/html")


@bp.get("/p/<uuid:project_id>/report")
def report(project_id):
    project = owned_project(project_id)
    response = Response(_ctx().services.report_html(project), mimetype="text/html")
    response.headers["Content-Security-Policy"] = REPORT_CSP
    return response


@bp.get("/p/<uuid:project_id>/download/<name>")
def download(project_id, name: str):
    project = owned_project(project_id)
    services = _ctx().services
    store = _ctx().store
    stem = _stem(project.name)

    def file(data: bytes, filename: str, mimetype: str):
        return send_file(
            io.BytesIO(data), mimetype=mimetype, as_attachment=True, download_name=filename
        )

    if name == "cleaned.csv" and store.stages(project.id)["clean"]:
        return file(
            services.clean_frame(project.id).to_csv(index=False).encode(),
            f"{stem}_cleaned.csv",
            "text/csv",
        )
    if name == "cleaning_plan.json" and (plan := services.cleaning_plan(project.id)):
        return file(
            plan.model_dump_json(indent=2).encode(),
            f"{stem}_cleaning_plan.json",
            "application/json",
        )
    if name == "clean_data.py" and (plan := services.cleaning_plan(project.id)):
        if project.source_ext in ("json", "xml"):
            script = plan_to_script(
                plan,
                input_name="raw_data.csv",
                output_name=f"{stem}_cleaned.csv",
                note="The source was nested JSON/XML, flattened into a table first. "
                "Run this script on raw_data.csv from the zip bundle.",
            )
        else:
            script = plan_to_script(
                plan, input_name=project.name, output_name=f"{stem}_cleaned.csv"
            )
        return file(script.encode(), "clean_data.py", "text/x-python")
    if name == "report.html" and store.stages(project.id)["raw"]:
        return file(services.report_html(project).encode(), f"{stem}_report.html", "text/html")
    if name == "bundle.zip":
        return file(services.bundle_bytes(project), f"{stem}_autoclean.zip", "application/zip")
    if name == "model.joblib" and store.has(project.id, "model.joblib"):
        return file(
            store.path(project.id, "model.joblib").read_bytes(),
            f"{stem}_model.joblib",
            "application/octet-stream",
        )
    if name in ("train.csv", "test.csv") and store.has(project.id, name):
        return file(store.path(project.id, name).read_bytes(), f"{stem}_{name}", "text/csv")
    abort(404)

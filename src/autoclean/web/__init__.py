"""Flask application factory."""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import threading
from dataclasses import dataclass
from datetime import timedelta
from functools import cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from autoclean import __version__
from autoclean.config import Settings
from autoclean.llm import get_llm
from autoclean.web.api import bp as api_bp
from autoclean.web.api import register_api_errors
from autoclean.web.jobs import JobConflict, JobRunner, UserError
from autoclean.web.pages import bp as pages_bp
from autoclean.web.security import init_security
from autoclean.web.services import LLMFactory, Services
from autoclean.web.store import ProjectStore

logger = logging.getLogger(__name__)
PURGE_INTERVAL_S = 600


@dataclass
class AppContext:
    settings: Settings
    store: ProjectStore
    jobs: JobRunner
    services: Services


def configure_logging(level: str) -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("autoclean").setLevel(level)


def _stored_secret(data_dir: Path) -> str:
    """Without AUTOCLEAN_SECRET_KEY, generate one once and keep it next to the data,
    so restarts (for example of a container with a data volume) keep sessions valid."""
    path = data_dir / ".secret_key"
    try:
        if path.exists():
            secret = path.read_text(encoding="utf-8").strip()
            if len(secret) >= 32:
                return secret
        data_dir.mkdir(parents=True, exist_ok=True)
        secret = secrets.token_hex(32)
        path.write_text(secret, encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        logger.info(
            "Generated a session secret in %s (set AUTOCLEAN_SECRET_KEY to override).", path
        )
        return secret
    except OSError:
        logger.warning("Could not store a session secret; sessions reset when the server restarts.")
        return secrets.token_hex(32)


def _start_purger(store: ProjectStore, retention_hours: int) -> None:
    if retention_hours <= 0:
        return
    stop = threading.Event()

    def loop():
        while not stop.wait(PURGE_INTERVAL_S):
            try:
                removed = store.purge_older_than(retention_hours * 3600)
                if removed:
                    logger.info("Deleted %d expired project(s)", removed)
            except Exception:
                logger.exception("Retention cleanup failed")

    store.purge_older_than(retention_hours * 3600)
    threading.Thread(target=loop, name="retention", daemon=True).start()


def create_app(
    settings: Settings | None = None,
    *,
    llm_factory: LLMFactory | None = None,
    synchronous_jobs: bool = False,
    start_background: bool = True,
) -> Flask:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.json.sort_keys = False  # keep registry order (models, operations) as defined
    if settings.trust_proxy:
        from werkzeug.middleware.proxy_fix import ProxyFix

        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    app.config.update(
        SECRET_KEY=settings.secret_key or _stored_secret(Path(settings.data_dir)),
        MAX_CONTENT_LENGTH=settings.max_upload_mb * 1024 * 1024,
        SESSION_COOKIE_NAME="autoclean_session",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=settings.cookie_secure,
        PERMANENT_SESSION_LIFETIME=timedelta(days=30),
    )

    store = ProjectStore(settings.data_dir)
    if llm_factory is None:
        llm_factory = cache(lambda: get_llm(settings))
    jobs = JobRunner(store, settings.job_workers, synchronous=synchronous_jobs)
    app.extensions["autoclean"] = AppContext(
        settings=settings, store=store, jobs=jobs, services=Services(store, settings, llm_factory)
    )
    if start_background:
        _start_purger(store, settings.retention_hours)

    init_security(app)
    app.register_blueprint(api_bp)
    app.register_blueprint(pages_bp)
    register_api_errors(app)

    @app.context_processor
    def globals_():
        return {
            "version": __version__,
            "ai_available": settings.ai_available,
            "max_upload_mb": settings.max_upload_mb,
            "retention_hours": settings.retention_hours,
        }

    def wants_json() -> bool:
        return request.path.startswith("/api/")

    @app.errorhandler(UserError)
    def user_error(exc: UserError):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(JobConflict)
    def conflict(exc: JobConflict):
        return jsonify(error=str(exc)), 409

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        messages = {
            404: "This page or project does not exist, or it belongs to another browser session.",
            413: f"The file is larger than the {settings.max_upload_mb} MB limit.",
        }
        message = messages.get(exc.code or 500, exc.description or "Request failed.")
        if wants_json() or exc.code == 413:
            return jsonify(error=message), exc.code
        return render_template("error.html", code=exc.code, message=message), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc: Exception):
        logger.exception("Unhandled error on %s", request.path)
        message = "Something went wrong on the server. Please try again."
        if wants_json():
            return jsonify(error=message), 500
        return render_template("error.html", code=500, message=message), 500

    return app

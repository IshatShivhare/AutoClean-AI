"""Session ownership, CSRF protection and security headers."""

from __future__ import annotations

import secrets

from flask import Flask, abort, current_app, jsonify, request, session

from autoclean.web.store import Project

CSRF_HEADER = "X-Requested-With"
CSRF_VALUE = "AutoClean"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
# Standalone reports carry their own inline CSS/JS and load nothing else.
REPORT_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def owner_id() -> str:
    """Anonymous, per-browser identity. Projects are only visible to their owner."""
    owner = session.get("owner")
    if not owner:
        owner = secrets.token_hex(16)
        session["owner"] = owner
        session.permanent = True
    return owner


def owned_project(project_id) -> Project:
    project = current_app.extensions["autoclean"].store.get_project(str(project_id))
    if project is None or project.owner != owner_id():
        abort(404)
    return project


def init_security(app: Flask) -> None:
    @app.before_request
    def require_csrf_header():
        unsafe = request.path.startswith("/api/") and request.method not in SAFE_METHODS
        if unsafe and request.headers.get(CSRF_HEADER) != CSRF_VALUE:
            return jsonify(error="Missing request header. Reload the page and try again."), 403
        return None

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

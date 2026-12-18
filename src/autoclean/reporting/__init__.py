"""HTML rendering: SVG charts, EDA/cleaning/training fragments and standalone reports."""

from autoclean.reporting.report import (
    render_cleaning,
    render_eda,
    render_report,
    render_training,
    report_css,
    report_js,
)

__all__ = [
    "render_cleaning",
    "render_eda",
    "render_report",
    "render_training",
    "report_css",
    "report_js",
]

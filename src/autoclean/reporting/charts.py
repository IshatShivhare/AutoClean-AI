"""Server-rendered SVG charts.

Design rules (shared by the app and the downloadable report):
* one series colour (``.mark``), hairline grid and axis, text in text inks;
* bars at most 24px thick with a 4px rounded data end, square at the baseline;
* 2px surface gap between adjacent bars;
* every mark has a hover/focus hit area larger than the mark with the exact value,
  and every chart is paired with a table view by the templates.

All text is escaped; colours come from CSS classes so light/dark themes and a
strict Content-Security-Policy both work.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from markupsafe import Markup, escape

from autoclean.reporting.format import fmt_num, truncate

BAR_MAX = 24
RADIUS = 4
FONT = 11


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 2.5, 5, 10):
        if step * exponent >= value:
            return step * exponent
    return 10 * exponent


def _column_path(x: float, y: float, width: float, base: float) -> str:
    """Vertical bar: rounded top (data end), square bottom (baseline)."""
    height = base - y
    r = min(RADIUS, width / 2, height)
    if height <= 0:
        return ""
    return (
        f"M{x:.1f},{base:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
        f"H{x + width - r:.1f}Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f}"
        f"V{base:.1f}Z"
    )


def _row_path(x0: float, y: float, length: float, thickness: float) -> str:
    """Horizontal bar: square at the baseline (left), rounded data end (right)."""
    r = min(RADIUS, thickness / 2, length)
    if length <= 0:
        return ""
    x1 = x0 + length
    return (
        f"M{x0:.1f},{y:.1f}H{x1 - r:.1f}Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f}"
        f"V{y + thickness - r:.1f}Q{x1:.1f},{y + thickness:.1f} {x1 - r:.1f},{y + thickness:.1f}"
        f"H{x0:.1f}Z"
    )


def _hit(x, y, w, h, tip: str) -> str:
    tip = escape(tip)
    return (
        f'<rect class="hit" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'tabindex="-1" data-tip="{tip}"><title>{tip}</title></rect>'
    )


def column_chart(
    labels: Sequence[str],
    counts: Sequence[int],
    *,
    label: str,
    width: int = 320,
    height: int = 150,
    unit: str = "rows",
) -> Markup:
    """Histogram-style columns (bins touch with a 2px surface gap)."""
    if not counts:
        return Markup("")
    left, right, top, axis = 34, 6, 10, 22
    plot_w, plot_h = width - left - right, height - top - axis
    base = top + plot_h
    peak = _nice_max(max(counts))
    band = plot_w / len(counts)
    bar_w = max(1.0, min(BAR_MAX, band - 2))
    parts = [
        f'<svg class="viz" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(label)}">',
        f'<line class="grid" x1="{left}" x2="{width - right}" y1="{top}" y2="{top}"/>',
        f'<text class="tick" x="{left - 6}" y="{top + 4}" text-anchor="end">{escape(fmt_num(peak))}</text>',
        f'<text class="tick" x="{left - 6}" y="{base + 4}" text-anchor="end">0</text>',
    ]
    for i, count in enumerate(counts):
        x = left + i * band + (band - bar_w) / 2
        y = base - (count / peak) * plot_h
        path = _column_path(x, y, bar_w, base)
        if path:
            parts.append(f'<path class="mark" d="{path}"/>')
        parts.append(_hit(left + i * band, top, band, plot_h, f"{labels[i]}: {count:,} {unit}"))
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{base}" y2="{base}"/>')
    first = escape(truncate(str(labels[0]).split("–")[0], 14))
    last = escape(truncate(str(labels[-1]).split("–")[-1], 14))
    parts.append(f'<text class="tick" x="{left}" y="{height - 6}">{first}</text>')
    parts.append(
        f'<text class="tick" x="{width - right}" y="{height - 6}" text-anchor="end">{last}</text>'
    )
    parts.append("</svg>")
    return Markup("".join(parts))


def bar_list(
    items: Sequence[tuple[str, float, str]],
    *,
    label: str,
    width: int = 360,
    max_value: float | None = None,
    label_width: int = 120,
) -> Markup:
    """Ranked horizontal bars. ``items`` are (name, value, displayed value)."""
    if not items:
        return Markup("")
    row, thickness, value_w = 24, 14, 56
    height = row * len(items) + 4
    plot_w = width - label_width - value_w
    peak = max_value if max_value else max((v for _, v, _ in items), default=0) or 1
    parts = [
        f'<svg class="viz" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(label)}">',
        f'<line class="axis" x1="{label_width}" x2="{label_width}" y1="0" y2="{height}"/>',
    ]
    for i, (name, value, shown) in enumerate(items):
        y = i * row + (row - thickness) / 2 + 2
        length = max(0.0, value) / peak * plot_w
        parts.append(
            f'<text class="label" x="{label_width - 8}" y="{y + thickness - 3}" '
            f'text-anchor="end">{escape(truncate(name, 18))}</text>'
        )
        path = _row_path(label_width, y, length, thickness)
        if path:
            parts.append(f'<path class="mark" d="{path}"/>')
        parts.append(
            f'<text class="value" x="{label_width + length + 6}" y="{y + thickness - 3}">'
            f"{escape(shown)}</text>"
        )
        parts.append(_hit(0, i * row, width, row, f"{name}: {shown}"))
    parts.append("</svg>")
    return Markup("".join(parts))


def _diverging_class(value: float | None) -> str:
    if value is None:
        return "d-na"
    step = min(4, int(abs(value) * 4 + 0.5))
    if step == 0:
        return "d-0"
    return f"d-{'p' if value > 0 else 'n'}{step}"


def _sequential_class(share: float) -> str:
    return f"s-{max(1, min(7, math.ceil(share * 7)))}" if share > 0 else "s-0"


def heatmap(
    rows: Sequence[str],
    columns: Sequence[str],
    values: Sequence[Sequence[float | None]],
    *,
    label: str,
    kind: str = "diverging",
    show_values: bool | None = None,
    tip_format=None,
) -> Markup:
    """Correlation (diverging, -1..1) or count (sequential) matrix."""
    n_rows, n_cols = len(rows), len(columns)
    if not n_rows or not n_cols:
        return Markup("")
    cell = max(16, min(44, int(320 / max(n_rows, n_cols))))
    label_w = 110
    head = 86 if kind == "diverging" else 24
    width, height = label_w + cell * n_cols + 2, head + cell * n_rows + 2
    show = show_values if show_values is not None else max(n_rows, n_cols) <= 8
    peak = max((v for row in values for v in row if v is not None), default=0) or 1
    parts = [
        f'<svg class="viz" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(label)}">'
    ]
    for j, name in enumerate(columns):
        x = label_w + j * cell + cell / 2
        if kind == "diverging":
            parts.append(
                f'<text class="tick" transform="translate({x + 3:.1f},{head - 6}) rotate(-45)">'
                f"{escape(truncate(name, 14))}</text>"
            )
        else:
            parts.append(
                f'<text class="tick" x="{x:.1f}" y="{head - 8}" text-anchor="middle">'
                f"{escape(truncate(name, 6))}</text>"
            )
    for i, name in enumerate(rows):
        y = head + i * cell
        parts.append(
            f'<text class="tick" x="{label_w - 6}" y="{y + cell / 2 + 4:.1f}" text-anchor="end">'
            f"{escape(truncate(name, 16))}</text>"
        )
        for j, value in enumerate(values[i]):
            x = label_w + j * cell
            if kind == "diverging":
                css = _diverging_class(value)
                strong = css in ("d-p3", "d-p4", "d-n3", "d-n4")
            else:
                share = (value or 0) / peak
                css = _sequential_class(share)
                strong = share > 0.55
            parts.append(
                f'<rect class="cell {css}" x="{x + 1}" y="{y + 1}" width="{cell - 2}" '
                f'height="{cell - 2}" rx="2"/>'
            )
            shown = (
                "—"
                if value is None
                else (f"{value:.2f}" if kind == "diverging" else f"{value:,.0f}")
            )
            if show and cell >= 26:
                parts.append(
                    f'<text class="cell-text {"on-strong" if strong else ""}" x="{x + cell / 2:.1f}" '
                    f'y="{y + cell / 2 + 4:.1f}" text-anchor="middle">{escape(shown)}</text>'
                )
            tip = (
                tip_format(rows[i], columns[j], value)
                if tip_format
                else f"{rows[i]} × {columns[j]}: {shown}"
            )
            parts.append(_hit(x, y, cell, cell, tip))
    parts.append("</svg>")
    return Markup("".join(parts))


def diverging_legend() -> Markup:
    steps = ["d-n4", "d-n3", "d-n2", "d-n1", "d-0", "d-p1", "d-p2", "d-p3", "d-p4"]
    swatches = "".join(
        f'<rect class="cell {s}" x="{24 + i * 18}" y="2" width="16" height="10" rx="2"/>'
        for i, s in enumerate(steps)
    )
    return Markup(
        '<svg class="viz legend-scale" width="230" height="28" role="img" '
        'aria-label="Colour scale from -1 (red) through 0 (grey) to +1 (blue)">'
        f'{swatches}<text class="tick" x="20" y="11" text-anchor="end">−1</text>'
        '<text class="tick" x="108" y="26" text-anchor="middle">0</text>'
        '<text class="tick" x="190" y="11">+1</text></svg>'
    )


def meter(share: float, *, label: str) -> Markup:
    """Thin progress meter (fill on a lighter track of the same hue)."""
    share = max(0.0, min(1.0, share))
    return Markup(
        f'<svg class="viz meter" width="120" height="8" role="img" aria-label="{escape(label)}">'
        '<rect class="track" x="0" y="0" width="120" height="8" rx="4"/>'
        f'<rect class="mark" x="0" y="0" width="{max(share * 120, 0):.1f}" height="8" rx="4"/></svg>'
    )

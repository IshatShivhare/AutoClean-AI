"""Export a cleaning plan as a standalone Python script (pandas + numpy only)."""

from __future__ import annotations

import inspect
import pprint
import re
from datetime import UTC, datetime

from pydantic import ValidationError

from autoclean import __version__
from autoclean.cleaning import ops
from autoclean.cleaning.models import CleaningPlan
from autoclean.cleaning.operations import get_operation

_RUNNER = '''

def run_step(df, func, column=None, **params):
    """Apply one step; skip it if the column is gone, report (not raise) failures."""
    if column is not None and column not in df.columns:
        print(f"skipped {func.__name__}: column {column!r} not found", file=sys.stderr)
        return df
    try:
        return func(df, column, **params) if column is not None else func(df, **params)
    except Exception as exc:  # keep going, like the app does
        print(f"failed {func.__name__} on {column!r}: {exc}", file=sys.stderr)
        return df


def sniff_delimiter(text):
    """The delimiter that appears most often in the header line (quotes ignored)."""
    header = next((line for line in text.splitlines() if line.strip()), "")
    counts = dict.fromkeys(",;\\t|", 0)
    quoted = False
    for char in header:
        if char == '"':
            quoted = not quoted
        elif not quoted and char in counts:
            counts[char] += 1
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def tidy_columns(df):
    """Non-empty, unique column names, named the same way AutoClean names them."""
    names, seen = [], {}
    for position, column in enumerate(df.columns):
        name = str(column).strip() or f"column_{position + 1}"
        if name.startswith("Unnamed: ") and df[column].isna().all():
            name = f"column_{position + 1}"
        base = name
        while name in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        seen.setdefault(name, 0)
        names.append(name)
    df = df.copy()
    df.columns = names
    return df


def read_any(path):
    """Read CSV/TSV (encoding and delimiter detected), Excel, Parquet or JSON Lines."""
    lower = path.lower()
    if lower.endswith((".xlsx", ".xls")):
        return tidy_columns(pd.read_excel(path))
    if lower.endswith(".parquet"):
        return tidy_columns(pd.read_parquet(path))
    if lower.endswith((".json", ".xml")):
        raise SystemExit("Nested JSON/XML must be flattened first: run this script on raw_data.csv from the bundle.")
    if lower.endswith((".jsonl", ".ndjson")):
        with open(path, encoding="utf-8-sig") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        df = pd.json_normalize(records, sep=".")
        for column in df.columns:
            df[column] = df[column].map(
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            )
        return tidy_columns(df)
    with open(path, "rb") as handle:
        raw = handle.read()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        sep = "\\t" if lower.endswith((".tsv", ".tab")) else sniff_delimiter(text[:65536])
        return tidy_columns(pd.read_csv(io.StringIO(text), sep=sep, low_memory=False))
    raise SystemExit(f"Could not decode {path}")
'''


def _ops_source() -> str:
    source = inspect.getsource(ops)
    # Drop the module docstring; the script has its own.
    tree_start = source.find('"""', 3)
    return source[tree_start + 3 :].lstrip("\n")


def _doc_text(value: str) -> str:
    """Make untrusted text safe inside the script's docstring (no quotes, escapes or newlines)."""
    return re.sub(r"[^\w .,()\[\]\-]", "_", str(value))[:120]


def _comment_text(value: str) -> str:
    """Untrusted text for a single-line comment: repr() escapes line breaks."""
    return repr(str(value))


def _call(name: str, column: str | None, kwargs: dict) -> str:
    args = [name] + ([repr(column)] if column is not None else [])
    for key, value in kwargs.items():
        rendered = pprint.pformat(value, width=88, sort_dicts=False)
        rendered = rendered.replace("\n", "\n" + " " * 8)
        args.append(f"{key}={rendered}")
    return f"    df = run_step(df, {', '.join(args)})"


def plan_to_script(
    plan: CleaningPlan,
    *,
    input_name: str = "raw_data.csv",
    output_name: str = "cleaned_data.csv",
    note: str | None = None,
) -> str:
    """Return the source of a script that reproduces ``plan``.

    Every user-controlled string (column names, file names, parameter values)
    reaches the script either through ``repr()`` in code or through a strict
    filter in comments and the docstring, so it can never become code.
    """
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        '"""Reproduce the cleaning steps approved in AutoClean AI.',
        "",
        f"Generated by AutoClean AI {__version__} on {generated}.",
        "Requires pandas and numpy.",
        "",
        "Usage:",
        f"    python clean_data.py [input file, default {_doc_text(input_name)}]"
        f" [output, default {_doc_text(output_name)}]",
        *([""] + [_doc_text(line) for line in note.splitlines()] if note else []),
        '"""',
        "",
        "import io",
        "import json",
        "import sys",
        "",
        _ops_source().rstrip(),
        _RUNNER.rstrip(),
        "",
        "",
        "def clean(df):",
        '    """Apply every approved step in order."""',
        "    df = df.reset_index(drop=True)",
    ]
    if not plan.steps:
        lines.append("    # No cleaning steps were approved.")
    for number, step in enumerate(plan.steps, start=1):
        op = get_operation(step.operation)
        if op is None:
            lines.append(f"    # {number}. skipped: unknown operation {step.operation!r}")
            continue
        try:
            params = op.parse_params(step.params)
        except ValidationError:
            lines.append(f"    # {number}. skipped: invalid settings for {op.name}")
            continue
        target = f" — {_comment_text(step.column)}" if step.column else ""
        lines.append(f"    # {number}. {op.label}{target}")
        column = step.column if op.scope == "column" else None
        lines.append(_call(op.func.__name__, column, op.kwargs(params)))
    lines += [
        "    return df.reset_index(drop=True)",
        "",
        "",
        "def main(argv):",
        f"    source = argv[1] if len(argv) > 1 else {input_name!r}",
        f"    target = argv[2] if len(argv) > 2 else {output_name!r}",
        "    cleaned = clean(read_any(source))",
        "    cleaned.to_csv(target, index=False)",
        '    print(f"Wrote {len(cleaned):,} rows to {target}")',
        "",
        "",
        'if __name__ == "__main__":',
        "    main(sys.argv)",
        "",
    ]
    return "\n".join(lines)

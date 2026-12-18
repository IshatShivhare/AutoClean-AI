"""Command-line interface: ``autoclean <command>``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from autoclean import __version__
from autoclean.config import Settings


def _write_table(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".xlsx":
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)


def cmd_clean(args: argparse.Namespace) -> int:
    from autoclean.cleaning import CleaningPlan, apply_plan
    from autoclean.io import read_table

    df = read_table(args.input, record_path=args.record_path)
    plan = CleaningPlan.model_validate_json(Path(args.plan).read_text(encoding="utf-8"))
    cleaned, result = apply_plan(df, plan)
    for step in result.steps:
        print(f"[{step.status:>9}] {step.message}")
    _write_table(cleaned, Path(args.output))
    print(f"Wrote {len(cleaned):,} rows x {cleaned.shape[1]} columns to {args.output}")
    return 0 if all(s.status in ("applied", "unchanged") for s in result.steps) else 2


def cmd_profile(args: argparse.Namespace) -> int:
    from autoclean.io import is_semi_structured, read_table
    from autoclean.profiling import profile_frame
    from autoclean.reporting import render_report
    from autoclean.semistructured import find_record_paths

    record_path = args.record_path
    if record_path is None and is_semi_structured(args.input):
        candidates = find_record_paths(args.input)
        if not candidates:
            print("error: no repeating records found in the file", file=sys.stderr)
            return 1
        record_path = candidates[0].path
    df = read_table(args.input, record_path=record_path)
    profile = profile_frame(df)
    output = Path(args.output or Path(args.input).with_suffix(".report.html").name)
    output.write_text(
        render_report(name=Path(args.input).name, raw_profile=profile), encoding="utf-8"
    )
    print(
        f"{profile.rows:,} rows x {profile.columns} columns; {len(profile.warnings)} dataset warning(s)"
    )
    for warning in profile.warnings:
        print(f"  - {warning}")
    print(f"Report written to {output}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from autoclean.llm import get_llm
    from autoclean.runner import run_pipeline

    settings = Settings.from_env()
    llm = None if args.no_ai else get_llm(settings)
    if not args.no_ai and llm is None:
        print("AI review is off (no GOOGLE_API_KEY); using rule-based suggestions.")
    summary = run_pipeline(
        args.input,
        args.output,
        target=args.target,
        llm=llm,
        share_samples=args.share_samples,
        record_path=args.record_path,
    )
    for note in summary.notes:
        print(f"note: {note}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from waitress import serve

    from autoclean.web import create_app

    app = create_app()
    print(f"AutoClean AI is running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    serve(app, host=args.host, port=args.port, threads=args.threads)
    return 0


def cmd_check_ai(args: argparse.Namespace) -> int:
    from pydantic import BaseModel

    from autoclean.llm import LLMError, get_llm

    class Ping(BaseModel):
        ok: bool

    settings = Settings.from_env()
    if not settings.ai_enabled:
        print("AI assistance is switched off (AUTOCLEAN_AI_ENABLED=false).")
        return 1
    llm = get_llm(settings)
    if llm is None:
        print("No Gemini API key found. Set GOOGLE_API_KEY in your environment or .env file.")
        return 1
    try:
        llm.generate('Reply with {"ok": true}.', Ping)
    except LLMError as exc:
        print(f"Gemini is not reachable: {exc}")
        return 1
    print(f"Gemini is working (model: {settings.gemini_model}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoclean", description=__doc__)
    parser.add_argument("--version", action="version", version=f"autoclean {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    clean = sub.add_parser("clean", help="apply a saved cleaning plan (JSON) to a file")
    clean.add_argument("input", help="CSV, TSV, Excel, JSON Lines, Parquet, JSON or XML file")
    clean.add_argument("--plan", required=True, help="cleaning plan JSON exported from the app")
    clean.add_argument("-o", "--output", required=True, help="output file (.csv, .parquet, .xlsx)")
    clean.add_argument("--record-path", help="record path for JSON/XML input")
    clean.set_defaults(func=cmd_clean)

    serve = sub.add_parser("serve", help="start the web app")
    serve.add_argument("--host", default="127.0.0.1", help="address to bind (0.0.0.0 for all)")
    serve.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="default: $PORT or 8000",
    )
    serve.add_argument("--threads", type=int, default=8)
    serve.set_defaults(func=cmd_serve)

    profile = sub.add_parser("profile", help="write an EDA report (HTML) for a file")
    profile.add_argument("input")
    profile.add_argument("-o", "--output", help="report file (default: <input>.report.html)")
    profile.add_argument("--record-path", help="record path for JSON/XML input")
    profile.set_defaults(func=cmd_profile)

    run = sub.add_parser(
        "run", help="profile, clean, (optionally) train, and write a bundle (.zip)"
    )
    run.add_argument("input")
    run.add_argument("-o", "--output", required=True, help="bundle file to write (.zip)")
    run.add_argument("--target", help="column to predict; skip to only clean")
    run.add_argument("--no-ai", action="store_true", help="use rule-based suggestions only")
    run.add_argument(
        "--share-samples",
        action="store_true",
        help="let Gemini see sample values of text columns (needed for label merging)",
    )
    run.add_argument("--record-path", help="record path for JSON/XML input")
    run.set_defaults(func=cmd_run)

    check = sub.add_parser("check-ai", help="verify that the Gemini API key and model work")
    check.set_defaults(func=cmd_check_ai)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

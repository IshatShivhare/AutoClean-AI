"""Command-line interface: ``autoclean <command>``."""

from __future__ import annotations

import argparse
import logging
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
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

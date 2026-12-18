import json
import subprocess
import sys

import pandas as pd

from autoclean.cleaning import CleaningPlan, PlanStep, apply_plan
from autoclean.cleaning.codegen import plan_to_script
from autoclean.cleaning.rules import detect_issues
from autoclean.profiling import profile_frame


def test_generated_script_reproduces_the_executor(tmp_path, messy_df):
    steps = [s.to_step() for s in detect_issues(profile_frame(messy_df))]
    steps.append(PlanStep(operation="strip_whitespace", column="DoesNotExist"))
    plan = CleaningPlan(steps=steps)
    expected, _ = apply_plan(messy_df, plan)

    raw = tmp_path / "raw_data.csv"
    messy_df.to_csv(raw, index=False)
    script = tmp_path / "clean_data.py"
    script.write_text(plan_to_script(plan), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-P", str(script), str(raw), str(tmp_path / "out.csv")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "skipped strip_whitespace" in run.stderr

    expected_path = tmp_path / "expected.csv"
    expected.to_csv(expected_path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "out.csv"), pd.read_csv(expected_path))


def test_hostile_column_and_file_names_cannot_inject_code(tmp_path):
    """Regression: names went into comments/docstrings raw and could become code."""
    hostile_column = "a\n    print('INJECTED')\n#"
    hostile_file = 'data"""\nprint("INJECTED")\n""".csv'
    plan = CleaningPlan(
        steps=[
            PlanStep(operation="strip_whitespace", column=hostile_column),
            PlanStep(
                operation="fill_constant", column=hostile_column, params={"value": "x\nprint(1)"}
            ),
        ]
    )
    script = plan_to_script(plan, input_name=hostile_file, output_name="out.csv")
    compile(script, "clean_data.py", "exec")
    raw = tmp_path / "raw.csv"
    pd.DataFrame({hostile_column: [" v ", None]}).to_csv(raw, index=False)
    path = tmp_path / "clean_data.py"
    path.write_text(script, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-P", str(path), str(raw), str(tmp_path / "out.csv")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "INJECTED" not in run.stdout and "INJECTED" not in run.stderr
    out = pd.read_csv(tmp_path / "out.csv")
    assert out.iloc[0, 0] == "v"


def _run_script(tmp_path, script, source):
    path = tmp_path / "clean_data.py"
    path.write_text(script, encoding="utf-8")
    out = tmp_path / "out.csv"
    run = subprocess.run(
        [sys.executable, "-P", str(path), str(source), str(out)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    return pd.read_csv(out)


def _expected(tmp_path, source):
    from autoclean.io import read_table

    df = read_table(source)
    plan = CleaningPlan(steps=[s.to_step() for s in detect_issues(profile_frame(df))])
    cleaned, _ = apply_plan(df, plan)
    cleaned.to_csv(tmp_path / "expected.csv", index=False)
    return plan, pd.read_csv(tmp_path / "expected.csv")


def test_script_reads_the_same_files_the_app_reads(tmp_path):
    """Regression: the script used a bare read_csv and failed on cp1252 / ';' files."""
    source = tmp_path / "eu.csv"
    source.write_bytes(
        "ville;prix;prix\nMünchen ;3,50;1\nSão Paulo;0,5;2\n-;1.234,50;3\n".encode("cp1252")
    )
    plan, expected = _expected(tmp_path, source)
    assert any(s.params.get("decimal") == "," for s in plan.steps)
    pd.testing.assert_frame_equal(_run_script(tmp_path, plan_to_script(plan), source), expected)


def test_script_reads_json_lines_like_the_app(tmp_path):
    source = tmp_path / "rows.jsonl"
    rows = [{"id": i, "user": {"name": f" u{i} "}, "tags": ["a", "b"]} for i in range(6)]
    source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    plan, expected = _expected(tmp_path, source)
    pd.testing.assert_frame_equal(_run_script(tmp_path, plan_to_script(plan), source), expected)


def test_script_marks_unknown_and_invalid_steps():
    plan = CleaningPlan(
        steps=[
            PlanStep(operation="teleport", column="a"),
            PlanStep(operation="fill_constant", column="a", params={}),
            PlanStep(operation="drop_duplicates"),
        ]
    )
    script = plan_to_script(plan)
    assert "skipped: unknown operation 'teleport'" in script
    assert "skipped: invalid settings for fill_constant" in script
    assert "df = run_step(df, drop_duplicates)" in script
    compile(script, "clean_data.py", "exec")


def test_empty_plan_still_runs():
    script = plan_to_script(CleaningPlan())
    namespace: dict = {}
    exec(compile(script, "clean_data.py", "exec"), namespace)
    df = pd.DataFrame({"a": [1, 2]})
    pd.testing.assert_frame_equal(namespace["clean"](df), df)

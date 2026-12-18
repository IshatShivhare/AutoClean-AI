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
        [sys.executable, "-I", str(script), str(raw), str(tmp_path / "out.csv")],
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

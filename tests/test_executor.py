import pandas as pd

from autoclean.cleaning import CleaningPlan, PlanStep, apply_plan


def plan(*steps):
    return CleaningPlan(steps=[PlanStep(**s) for s in steps])


def test_runs_steps_in_given_order(messy_df):
    cleaned, result = apply_plan(
        messy_df,
        plan(
            {"operation": "change_case", "column": "Country", "params": {"case": "title"}},
            {
                "operation": "map_values",
                "column": "Country",
                "params": {"mapping": {"USA": "United States", "CA": "Canada"}},
            },
        ),
    )
    assert set(cleaned["Country"]) == {"United States", "Canada", "Mexico"}
    assert [s.status for s in result.steps] == ["applied", "applied"]


def test_reports_changes_with_examples_and_row_numbers(messy_df):
    _, result = apply_plan(messy_df, plan({"operation": "to_numeric", "column": "Monthly_Spend"}))
    step = result.steps[0]
    assert step.status == "applied"
    assert step.dtype_after == "float64"
    assert "Converted from" in step.message
    assert step.cells_changed == 1  # "150.50" -> 150.5 is a reformat, not a change
    assert step.new_missing == 0
    example = step.examples[0]
    assert (example.before, example.after, example.row) == ("$210,000", "210000", 3)


def test_duplicates_and_row_counts(messy_df):
    cleaned, result = apply_plan(messy_df, plan({"operation": "drop_duplicates"}))
    step = result.steps[0]
    assert step.rows_removed == 1 and len(cleaned) == 15
    assert step.examples[0].kind == "removed" and step.examples[0].row == 5
    assert "Removed 1 duplicate row" in step.message
    assert list(cleaned.index) == list(range(15))


def test_fill_counts_and_missing_totals(messy_df):
    cleaned, result = apply_plan(messy_df, plan({"operation": "fill_median", "column": "Age"}))
    step = result.steps[0]
    assert step.filled == 1 and step.cells_changed == 0
    assert cleaned["Age"].isna().sum() == 0
    assert result.missing_after == result.missing_before - 1


def test_skipped_error_and_unchanged(messy_df):
    _, result = apply_plan(
        messy_df,
        plan(
            {"operation": "strip_whitespace", "column": "Nope"},
            {"operation": "fill_mean", "column": "FirstName"},
            {"operation": "map_values", "column": "Country", "params": {"mapping": []}},
            {"operation": "teleport", "column": "Age"},
            {"operation": "strip_whitespace", "column": "FirstName"},
        ),
    )
    statuses = [s.status for s in result.steps]
    assert statuses == ["skipped", "error", "error", "error", "unchanged"]
    assert "numeric" in result.steps[1].message
    assert "Invalid settings" in result.steps[2].message


def test_drop_column_then_later_step_is_skipped(messy_df):
    cleaned, result = apply_plan(
        messy_df,
        plan(
            {"operation": "drop_column", "column": "Plan"},
            {"operation": "fill_mode", "column": "Plan"},
        ),
    )
    assert "Plan" not in cleaned.columns
    assert [s.status for s in result.steps] == ["applied", "skipped"]


def test_whitespace_around_numbers_counts_as_a_change():
    """Regression: ' 42 ' -> '42' was reported as 'nothing needed changing'."""
    df = pd.DataFrame({"x": [" 42 ", "7", " 3"]})
    _, result = apply_plan(df, plan({"operation": "strip_whitespace", "column": "x"}))
    assert result.steps[0].status == "applied" and result.steps[0].cells_changed == 2


def test_type_change_alone_counts_as_applied():
    """'1.5' -> 1.5 changes no value, but the column type changed, so the step was applied."""
    df = pd.DataFrame({"x": ["1.5", "2", None]})
    _, result = apply_plan(df, plan({"operation": "to_numeric", "column": "x"}))
    step = result.steps[0]
    assert step.status == "applied" and step.cells_changed == 0
    assert "Converted from text to numbers" in step.message


def test_input_frame_is_untouched(messy_df):
    before = messy_df.copy()
    apply_plan(
        messy_df,
        plan(
            {"operation": "drop_duplicates"}, {"operation": "to_numeric", "column": "Monthly_Spend"}
        ),
    )
    pd.testing.assert_frame_equal(messy_df, before)

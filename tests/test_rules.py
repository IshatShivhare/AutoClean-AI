import pandas as pd
import pytest

from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.operations import CATEGORY_ORDER
from autoclean.cleaning.rules import detect_issues
from autoclean.profiling import profile_frame


def by_key(suggestions):
    return {(s.category, s.column): s for s in suggestions}


def test_messy_sample_suggestions(messy_df):
    suggestions = detect_issues(profile_frame(messy_df))
    found = by_key(suggestions)
    assert found[("types", "Monthly_Spend")].operation == "to_numeric"
    assert found[("types", "Join_Date")].operation == "to_datetime"
    assert found[("types", "Last_Login_Time")].params == {"unit": "s"}
    assert found[("duplicates", None)].operation == "drop_duplicates"
    assert found[("missing", "Age")].operation == "fill_median"
    assert found[("missing", "Monthly_Spend")].operation == "fill_median"
    assert found[("missing", "Plan")].operation == "fill_mode"
    assert found[("outliers", "Age")].operation == "cap_outliers_iqr"
    labels = found[("labels", "Country")]
    assert {"from": "U.S.A", "to": "USA"} in labels.params["mapping"]
    assert "change_case" in found[("labels", "Status")].alternatives
    assert not any(s.column in ("CustomerID", "FirstName") for s in suggestions)


def test_suggestions_are_in_execution_order(messy_df):
    suggestions = detect_issues(profile_frame(messy_df))
    orders = [CATEGORY_ORDER[s.category] for s in suggestions]
    assert orders == sorted(orders)
    assert len({s.id for s in suggestions}) == len(suggestions)


def test_applying_all_suggestions_cleans_the_sample(messy_df):
    suggestions = detect_issues(profile_frame(messy_df))
    plan = CleaningPlan(steps=[s.to_step() for s in suggestions])
    cleaned, result = apply_plan(messy_df, plan)
    assert all(step.status == "applied" for step in result.steps), [
        (s.operation, s.column, s.message) for s in result.steps if s.status != "applied"
    ]
    assert len(cleaned) == 15
    for column in ["Age", "Status", "Plan", "Monthly_Spend"]:
        assert cleaned[column].isna().sum() == 0, column
    assert set(cleaned["Status"]) == {"Active", "Inactive", "Pending"}
    assert "U.S.A" not in set(cleaned["Country"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Join_Date"])
    assert cleaned["Age"].max() < 150


def test_placeholder_whitespace_empty_and_high_missing():
    df = pd.DataFrame(
        {
            "city": [" Pune", "Delhi", "-", "?", "Pune", "Delhi", "Pune", "Agra"],
            "empty": [None] * 8,
            "sparse": [1.0, None, None, None, None, None, None, 2.0],
        }
    )
    found = by_key(detect_issues(profile_frame(df)))
    assert found[("placeholders", "city")].params == {"tokens": ["-", "?"]}
    assert found[("whitespace", "city")].operation == "strip_whitespace"
    assert found[("structure", "empty")].operation == "drop_column"
    # Placeholders become missing in an earlier step, so a fill step must follow.
    city_missing = found[("missing", "city")]
    assert city_missing.affected == 2 and "placeholders" in city_missing.issue
    assert found[("missing", "sparse")].operation == "drop_column"
    assert ("missing", "empty") not in found


def test_yes_no_column_with_many_gaps_is_not_filled_with_false():
    """Regression: 'fill with Unknown' on a yes/no column silently became False."""
    from autoclean.cleaning import ops

    df = pd.DataFrame({"flag": ["yes", "no", "yes"] * 20 + [None] * 40})
    suggestion = by_key(detect_issues(profile_frame(df)))[("missing", "flag")]
    assert suggestion.operation == "fill_mode"
    booleans = ops.to_boolean(df, "flag")
    assert ops.fill_constant(booleans, "flag", "no")["flag"].sum() == 40
    with pytest.raises(ValueError, match="true or false"):
        ops.fill_constant(booleans, "flag", "Unknown")


def test_clean_data_gets_no_suggestions():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "x", "z"]})
    assert detect_issues(profile_frame(df)) == []

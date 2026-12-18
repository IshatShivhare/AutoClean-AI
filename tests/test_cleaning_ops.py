import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from autoclean.cleaning import ops
from autoclean.cleaning.operations import (
    OPERATIONS,
    MapParams,
    column_kind,
    get_operation,
    operations_for,
)


def test_strip_whitespace_keeps_missing():
    """Regression: text steps used astype(str), turning missing values into 'None'/'nan'."""
    df = pd.DataFrame({"city": ["  Pune ", None, "New   York", np.nan]})
    out = ops.strip_whitespace(df, "city")
    assert out["city"].tolist()[0] == "Pune"
    assert out["city"].tolist()[2] == "New York"
    assert out["city"].isna().sum() == 2
    out = ops.change_case(out, "city", case="upper")
    assert out["city"].isna().sum() == 2
    filled = ops.fill_mode(out, "city")
    assert filled["city"].isna().sum() == 0
    assert "None" not in filled["city"].tolist() and "nan" not in filled["city"].tolist()


def test_map_values_normalized_matches_variants_after_case_change(messy_df):
    """Regression: case changes ran before mapping, so mapping keys no longer matched."""
    lowered = ops.change_case(messy_df, "Country", case="lower")
    mapping = {"USA": "United States", "CA": "Canada"}
    out = ops.map_values(lowered, "Country", mapping)
    counts = out["Country"].value_counts().to_dict()
    assert counts["United States"] == 7  # usa (4) + u.s.a (2) + u.s.a. (1)
    assert counts["Canada"] == 2
    assert "united states" in counts  # untouched value keeps its (lowered) form


def test_map_values_exact_and_list_form():
    df = pd.DataFrame({"x": ["a", "A", None]})
    out = ops.map_values(df, "x", [{"from": "a", "to": "b"}], match="exact")
    assert out["x"].tolist()[:2] == ["b", "A"]
    assert pd.isna(out["x"].tolist()[2])


def test_replace_placeholders():
    df = pd.DataFrame({"plan": ["Gold", "-", " n/a ", "?", "Unknown", None, "Silver"]})
    out = ops.replace_placeholders(df, "plan")
    assert out["plan"].notna().tolist() == [True, False, False, False, False, False, True]
    custom = ops.replace_placeholders(df, "plan", tokens=["gold"])
    assert pd.isna(custom.loc[0, "plan"]) and custom.loc[1, "plan"] == "-"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$210,000", 210000.0),
        ("(30)", -30.0),
        ("45%", 45.0),
        (" 7 ", 7.0),
        ("USD 1,200", 1200.0),
        ("1.5e3", 1500.0),
        ("-0.5", -0.5),
        ("abc", None),
        ("City12", None),
        ("12kg", None),
        ("2022-01-15", None),
        (None, None),
    ],
)
def test_parse_number(raw, expected):
    result = ops.parse_number(raw)
    if expected is None:
        assert np.isnan(result)
    else:
        assert result == expected


def test_to_numeric_parses_currency(messy_df):
    out = ops.to_numeric(messy_df, "Monthly_Spend")
    assert pd.api.types.is_float_dtype(out["Monthly_Spend"])
    assert out.loc[2, "Monthly_Spend"] == 210000.0
    assert messy_df.loc[2, "Monthly_Spend"] == "$210,000"  # input untouched


def test_to_integer_and_boolean():
    df = pd.DataFrame({"n": ["1", "2.6", None, "x"], "b": ["Yes", "no", "1", "maybe"]})
    assert ops.to_integer(df, "n")["n"].tolist()[:2] == [1, 3]
    assert str(ops.to_integer(df, "n")["n"].dtype) == "Int64"
    b = ops.to_boolean(df, "b")["b"]
    assert b.tolist()[:3] == [True, False, True] and pd.isna(b.tolist()[3])


def test_to_datetime_mixed_formats_and_epoch(messy_df):
    out = ops.to_datetime(messy_df, "Join_Date")
    assert pd.api.types.is_datetime64_any_dtype(out["Join_Date"])
    assert out["Join_Date"].notna().all()
    assert out.loc[11, "Join_Date"] == pd.Timestamp("2023-03-03")
    epoch = ops.to_datetime(messy_df, "Last_Login_Time", unit="s")
    assert epoch.loc[0, "Last_Login_Time"] == pd.Timestamp("2022-01-15")


def test_fill_operations_on_integer_columns():
    df = pd.DataFrame({"n": pd.array([1, 2, None, 4], dtype="Int64")})
    assert ops.fill_mean(df, "n")["n"].tolist()[2] == pytest.approx(7 / 3)
    assert ops.fill_median(df, "n")["n"].tolist()[2] == 2
    assert ops.fill_constant(df, "n", "0")["n"].tolist()[2] == 0
    with pytest.raises(ValueError):
        ops.fill_constant(df, "n", "zero")


def test_fill_mean_rejects_text():
    with pytest.raises(TypeError, match="numeric"):
        ops.fill_mean(pd.DataFrame({"t": ["a", None]}), "t")


def test_fill_forward_backward_and_drop_missing():
    df = pd.DataFrame({"x": [1.0, None, 3.0, None]})
    assert ops.fill_forward(df, "x")["x"].tolist() == [1, 1, 3, 3]
    assert ops.fill_backward(df, "x")["x"].tolist()[:3] == [1, 3, 3]
    assert len(ops.drop_missing_rows(df, "x")) == 2


def test_outlier_operations():
    df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 500, None]})
    capped = ops.cap_outliers_iqr(df, "x")
    assert capped["x"].max() < 500 and capped["x"].isna().sum() == 1
    assert len(ops.remove_outliers_iqr(df, "x")) == 6
    assert len(ops.remove_outliers_zscore(df, "x", threshold=2)) == 6
    constant = pd.DataFrame({"x": [1, 1, 1]})
    assert len(ops.remove_outliers_zscore(constant, "x")) == 3


def test_ops_never_mutate_input(messy_df):
    before = messy_df.copy()
    for name in ["strip_whitespace", "to_numeric", "replace_placeholders"]:
        getattr(ops, name)(messy_df, "Monthly_Spend")
    ops.drop_duplicates(messy_df)
    pd.testing.assert_frame_equal(messy_df, before)


def test_ops_module_is_self_contained():
    tree = ast.parse(inspect.getsource(ops))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported == {"re", "numpy", "pandas"}


def test_registry_is_consistent():
    for name, op in OPERATIONS.items():
        assert op.name == name
        assert op.description, name
        assert callable(getattr(ops, op.func.__name__))
    assert get_operation("nope") is None
    assert "fill_mean" in operations_for("numeric")
    assert "fill_mean" not in operations_for("text")


def test_map_params_accepts_dict_and_drops_identity():
    params = MapParams.model_validate({"mapping": {"USA": "United States", "x": "x"}})
    assert [(p.source, p.target) for p in params.mapping] == [("USA", "United States")]
    with pytest.raises(ValueError):
        MapParams.model_validate({"mapping": {"x": "x"}})


def test_column_kind():
    df = pd.DataFrame({"n": [1.0], "t": ["a"], "d": pd.to_datetime(["2020-01-01"]), "b": [True]})
    assert [column_kind(df[c]) for c in df] == ["numeric", "text", "datetime", "boolean"]

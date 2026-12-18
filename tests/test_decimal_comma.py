"""Regression tests: numbers written with a decimal comma must not be corrupted."""

import numpy as np
import pandas as pd
import pytest

from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.ops import detect_decimal, parse_number, to_numeric
from autoclean.cleaning.rules import detect_issues
from autoclean.io import read_table
from autoclean.ml.transformers import NumberParser
from autoclean.profiling import profile_frame


@pytest.mark.parametrize(
    ("raw", "decimal", "expected"),
    [
        ("3,50", ",", 3.5),
        ("0,5", ",", 0.5),
        ("1.234,50", ",", 1234.5),
        ("€ 1.234,50", ",", 1234.5),
        ("1 234,5", ",", 1234.5),
        ("1,234.50", ".", 1234.5),
        ("12", ",", 12.0),
    ],
)
def test_parse_number_with_decimal_mark(raw, decimal, expected):
    assert parse_number(raw, decimal) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["3,50", "0,5", "1.234,50", "12"], ","),
        (["1,234.5", "2.5", "7"], "."),
        (["1,234", "2,000"], "."),  # ambiguous thousands only: keep the default
        (["3,5", "4.25"], None),  # both styles: refuse to guess
        ([None, np.nan, "x"], "."),
    ],
)
def test_detect_decimal(values, expected):
    assert detect_decimal(values) == expected


@pytest.fixture
def european_csv(tmp_path):
    path = tmp_path / "eu.csv"
    path.write_text(
        "product;price;mixed\nA;3,50;3,5\nB;0,5;4.25\nC;1.234,50;1\nD;12;2\n", encoding="utf-8"
    )
    return path


def test_profile_and_rules_use_decimal_comma(european_csv):
    df = read_table(european_csv)
    profile = profile_frame(df)
    price = profile.column("price")
    assert price.inferred == "numeric" and price.decimal == ","
    assert price.numeric.max == 1234.5
    mixed = profile.column("mixed")
    assert mixed.inferred is None and mixed.mixed_decimals
    assert any("decimal" in w.lower() for w in mixed.warnings)

    suggestion = next(
        s for s in detect_issues(profile) if s.column == "price" and s.category == "types"
    )
    assert suggestion.params == {"decimal": ","}
    assert "decimal comma" in suggestion.issue
    cleaned, result = apply_plan(df, CleaningPlan(steps=[suggestion.to_step()]))
    assert cleaned["price"].tolist() == [3.5, 0.5, 1234.5, 12.0]
    assert result.steps[0].new_missing == 0


def test_to_numeric_default_still_reads_thousands_commas():
    df = pd.DataFrame({"x": ["$1,200.50", "1,234"]})
    assert to_numeric(df, "x")["x"].tolist() == [1200.5, 1234.0]


def test_number_parser_detects_decimal_comma_when_fitting():
    X = pd.DataFrame({"price": ["3,50", "0,5", "1.234,50"]})
    out = NumberParser().fit(X).transform(X)
    assert out["price"].tolist() == [3.5, 0.5, 1234.5]

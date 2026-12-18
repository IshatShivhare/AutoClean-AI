import re

import pandas as pd
import pytest

from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.rules import detect_issues
from autoclean.ml.pipeline import split_data
from autoclean.ml.planner import build_ml_plan
from autoclean.ml.training import train_models
from autoclean.profiling import profile_frame
from autoclean.reporting import render_cleaning, render_eda, render_report, render_training
from autoclean.reporting.charts import bar_list, column_chart, heatmap
from autoclean.reporting.format import fmt_num, fmt_pct

EVIL = '<script>alert("x")</script>'


@pytest.fixture
def cleaned(messy_df):
    raw_profile = profile_frame(messy_df)
    plan = CleaningPlan(steps=[s.to_step() for s in detect_issues(raw_profile)])
    df, result = apply_plan(messy_df, plan)
    return raw_profile, df, result


def test_eda_fragment_escapes_untrusted_names():
    df = pd.DataFrame({EVIL: ["a", "b", EVIL, None], "n": [1.0, 2.0, 3.0, 400.0]})
    html = str(render_eda(profile_frame(df)))
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<svg" in html


def test_eda_fragment_has_charts_and_table_views(messy_df):
    html = str(render_eda(profile_frame(messy_df)))
    assert html.count("<svg") >= 5
    assert "Show data as a table" in html
    assert "Missing values by column" in html
    assert 'style="' not in html  # CSP: no inline style attributes


def test_cleaning_fragment_shows_proof_marks(cleaned, messy_df):
    raw_profile, df, result = cleaned
    html = str(render_cleaning(result, raw_profile, profile_frame(df)))
    assert "<del>$210,000</del>" in html
    assert "<ins>210000</ins>" in html
    assert "Before and after" in html
    assert "row removed" in html


def test_training_fragment(churn_df):
    plan = build_ml_plan(churn_df, profile_frame(churn_df), "churn")
    result, _ = train_models(split_data(churn_df, plan), plan)
    html = str(render_training(result, plan))
    assert "Model comparison" in html and "Confusion matrix" in html
    assert "Baseline (no learning)" in html
    assert 'style="' not in html


def test_standalone_report_is_self_contained(cleaned):
    raw_profile, df, result = cleaned
    html = render_report(
        name="customers.csv",
        raw_profile=raw_profile,
        cleaning=result,
        clean_profile=profile_frame(df),
    )
    assert html.startswith("<!doctype html>")
    assert "<style>" in html and "--series-1" in html
    assert "AutoCleanViz" in html
    assert not re.search(r"(src|href)=\"https?://", html)
    assert "The data after cleaning" in html


def test_chart_helpers_handle_edge_cases():
    assert str(column_chart([], [], label="x")) == ""
    assert "<path" in str(column_chart(["0–1"], [5], label="x"))
    assert str(bar_list([], label="x")) == ""
    svg = str(heatmap(["a", "b"], ["a", "b"], [[1.0, None], [None, -0.5]], label="c"))
    assert "d-na" in svg and "d-p4" in svg and "d-n2" in svg


def test_formatting():
    assert fmt_num(1284) == "1,284"
    assert fmt_num(12900) == "12.9K"
    assert fmt_num(4_200_000) == "4.2M"
    assert fmt_num(None) == "—"
    assert fmt_num(123_456_789) == "123.5M"  # regression: was '1.2e+02M'
    assert fmt_num(999_999) == "1M"  # regression: was '1e+03K'
    assert fmt_num(0.0123) == "0.0123"
    assert fmt_pct(0.004) == "<1%"
    assert fmt_pct(0.256, 1) == "25.6%"

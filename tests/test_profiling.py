import numpy as np
import pandas as pd

from autoclean.profiling import looks_like_identifier, profile_frame


def test_dataset_level_numbers(messy_df):
    profile = profile_frame(messy_df)
    assert profile.rows == 16 and profile.columns == 9
    assert profile.duplicate_rows == 1
    assert profile.missing_cells == int(messy_df.isna().sum().sum())
    assert "1 duplicate row(s)" in profile.warnings


def test_column_kinds_and_inference(messy_df):
    profile = profile_frame(messy_df)
    col = profile.column
    assert col("CustomerID").kind == "identifier"
    assert col("Age").kind == "numeric"
    assert col("Age").numeric.outliers == 1
    assert col("Monthly_Spend").inferred == "numeric"
    assert col("Monthly_Spend").numeric.max == 210000
    assert col("Join_Date").inferred == "datetime"
    assert col("Join_Date").dayfirst is False
    assert col("Last_Login_Time").inferred == "epoch_s"
    assert col("Plan").missing == 1


def test_variant_groups(messy_df):
    profile = profile_frame(messy_df)
    country = profile.column("Country").variant_groups
    assert len(country) == 1
    assert country[0].canonical == "USA"
    assert set(country[0].variants) == {"USA", "U.S.A", "U.S.A."}
    status = {g.canonical: g.variants for g in profile.column("Status").variant_groups}
    assert status == {"Active": ["Active", "active"], "Pending": ["Pending", "pending"]}


def test_placeholders_whitespace_and_booleans():
    df = pd.DataFrame(
        {
            "city": [" Pune", "Delhi ", "-", "?", "Pune", None],
            "flag": ["yes", "no", "Yes", "no", "yes", "no"],
            "zip": ["02134", "02135", "01001", "02134", "03301", "04101"],
        }
    )
    profile = profile_frame(df)
    city = profile.column("city")
    assert city.placeholder_count == 2 and city.placeholder_values == ["-", "?"]
    assert city.whitespace_issues == 2
    assert profile.column("flag").inferred == "boolean"
    assert profile.column("zip").inferred is None  # codes with leading zeros stay text


def test_empty_constant_and_text_kinds():
    n = 60
    df = pd.DataFrame(
        {
            "empty": [None] * n,
            "constant": ["x"] * n,
            "notes": [
                f"Customer called about invoice number {i} and asked for a refund" for i in range(n)
            ],
            "when": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    profile = profile_frame(df)
    assert profile.column("empty").kind == "empty"
    assert profile.column("constant").kind == "constant"
    assert profile.column("notes").kind == "text"
    when = profile.column("when")
    assert when.kind == "datetime" and when.datetime.min.startswith("2024-01-01")
    assert sum(when.datetime.histogram.counts) == n


def test_correlations_and_sampling():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    df = pd.DataFrame(
        {"x": x, "y": 2 * x + rng.normal(scale=0.1, size=500), "z": rng.normal(size=500)}
    )
    profile = profile_frame(df, max_rows=200)
    assert profile.sampled_rows == 200 and profile.rows == 500
    corr = profile.correlations
    assert corr.columns == ["x", "y", "z"]
    assert corr.matrix[0][1] > 0.95


def test_sampled_profile_keeps_counts_consistent():
    """Regression: on sampled tables the missing share was inflated (30% looked like 68%)."""
    from autoclean.cleaning.rules import detect_issues

    rng = np.random.default_rng(1)
    n = 5000
    x = rng.normal(50, 10, n)
    x[rng.choice(n, 1500, replace=False)] = np.nan
    city = np.array(["Pune", "Delhi"] * (n // 2), dtype=object)
    city[rng.choice(n, 500, replace=False)] = "-"
    profile = profile_frame(pd.DataFrame({"x": x, "city": city}), max_rows=1000)
    col = profile.column("x")
    assert (col.missing, col.count, col.missing_pct) == (1500, 3500, 0.3)
    assert 350 <= profile.column("city").placeholder_count <= 650
    found = {(s.category, s.column): s for s in detect_issues(profile)}
    assert found[("missing", "x")].operation in ("fill_mean", "fill_median")
    assert "(30%)" in found[("missing", "x")].issue


def test_identifier_names():
    assert looks_like_identifier("CustomerID")
    assert looks_like_identifier("order_id")
    assert looks_like_identifier("uuid")
    assert not looks_like_identifier("valid")
    assert not looks_like_identifier("paid")


def test_profile_is_json_serialisable(messy_df):
    profile = profile_frame(messy_df)
    restored = type(profile).model_validate_json(profile.model_dump_json())
    assert restored.column("Country").variant_groups[0].canonical == "USA"

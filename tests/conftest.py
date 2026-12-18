from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoclean.llm.client import LLMError

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


@pytest.fixture
def messy_csv() -> Path:
    return SAMPLES / "customers_messy.csv"


@pytest.fixture
def messy_df(messy_csv) -> pd.DataFrame:
    from autoclean.io import read_table

    return read_table(messy_csv)


@pytest.fixture
def churn_df() -> pd.DataFrame:
    """A synthetic, moderately messy classification dataset (400 rows)."""
    rng = np.random.default_rng(7)
    n = 400
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.normal(70, 25, n).clip(10, 200), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    region = rng.choice(["North", "South", "East", "West"], n)
    city = rng.choice([f"City{i}" for i in range(60)], n)
    signup = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1500, n), unit="D")
    logit = -1.2 + 1.6 * (contract == "Month-to-month") - 0.03 * tenure + 0.01 * (monthly - 70)
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "tenure": tenure.astype(float),
            "monthly_charges": monthly,
            "contract": contract,
            "region": region,
            "city": city,
            "signup_date": signup.strftime("%Y-%m-%d"),
            "churn": churn,
        }
    )
    df.loc[rng.choice(n, 25, replace=False), "tenure"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "region"] = np.nan
    return df


class FakeLLM:
    """Stands in for Gemini: returns canned responses keyed by schema class."""

    model = "fake-model"

    def __init__(self, responses: dict | None = None):
        self.responses = responses or {}
        self.prompts: list[str] = []

    def generate(self, prompt, schema, *, system=None):
        self.prompts.append(prompt)
        response = self.responses.get(schema)
        if isinstance(response, Exception):
            raise response
        if response is None:
            raise LLMError("No canned response for this schema")
        return response


@pytest.fixture
def fake_llm_factory():
    return FakeLLM

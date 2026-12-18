"""Regenerate the demo datasets in this folder (deterministic).

python samples/make_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def customer_churn(n: int = 800, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.normal(68, 24, n).clip(18, 160), 2)
    support_calls = rng.poisson(1.6, n)
    region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
    payment = rng.choice(["Card", "Bank transfer", "Electronic check", "Mailed check"], n)
    signup = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), unit="D")
    logit = (
        -1.0
        + 1.7 * (contract == "Month-to-month")
        - 0.035 * tenure
        + 0.012 * (monthly - 68)
        + 0.35 * support_calls
        + 0.5 * (payment == "Electronic check")
    )
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": [f"CU-{10000 + i}" for i in range(n)],
            "signup_date": signup.strftime("%Y-%m-%d").astype(object),
            "region": region.astype(object),
            "contract": contract.astype(object),
            "payment_method": payment.astype(object),
            "tenure_months": tenure.astype(float),
            "monthly_charges": [f"${v:,.2f}" for v in monthly],
            "support_calls": support_calls.astype(float),
            "churn": churn,
        }
    )
    # Realistic mess.
    idx = lambda k: rng.choice(n, k, replace=False)  # noqa: E731
    df.loc[idx(40), "region"] = df["region"].str.upper()
    df.loc[idx(25), "region"] = " " + df["region"] + " "
    df.loc[idx(30), "contract"] = df["contract"].str.replace("Month-to-month", "month to month")
    df.loc[idx(20), "payment_method"] = "-"
    df.loc[idx(60), "tenure_months"] = np.nan
    df.loc[idx(18), "support_calls"] = np.nan
    df.loc[idx(6), "monthly_charges"] = "$9,999.00"  # data-entry outliers
    df.loc[idx(12), "monthly_charges"] = None
    dates = idx(80)
    df.loc[dates, "signup_date"] = signup[dates].strftime("%d %b %Y")
    df.loc[idx(15), "churn"] = df["churn"].str.lower()
    df.loc[idx(8), "churn"] = None
    duplicates = df.iloc[idx(12)]
    return pd.concat([df, duplicates], ignore_index=True).sample(frac=1, random_state=seed)


def nested_orders(n: int = 60, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    statuses = ["shipped", "Shipped", "delivered", "cancelled", "SHIPPED"]
    return {
        "exported_at": "2026-11-30T09:00:00Z",
        "store": {"name": "Demo Store", "currency": "USD"},
        "orders": [
            {
                "order_id": 5000 + i,
                "placed": str(
                    pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng.integers(0, 330)))
                ),
                "status": str(rng.choice(statuses)),
                "customer": {
                    "name": f"Customer {i % 25}",
                    "country": str(rng.choice(["US", "USA", "Canada", "CA"])),
                },
                "total": f"{rng.normal(80, 30):.2f}" if i % 9 else "n/a",
                "items": [
                    {"sku": f"SKU-{int(rng.integers(1, 40))}", "qty": int(rng.integers(1, 4))}
                ],
            }
            for i in range(n)
        ],
    }


if __name__ == "__main__":
    customer_churn().to_csv(HERE / "customer_churn.csv", index=False)
    (HERE / "orders_nested.json").write_text(
        json.dumps(nested_orders(), indent=2), encoding="utf-8"
    )
    print("Wrote customer_churn.csv and orders_nested.json")

"""Small scikit-learn transformers used inside exported pipelines.

They live in the installed package so that saved pipelines (joblib files) can be
loaded anywhere ``autoclean-ai`` is installed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

from autoclean.cleaning.ops import detect_decimal, is_missing, parse_number

_PARTS = ("year", "month", "day", "dayofweek", "quarter", "is_weekend", "hour")


def _frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class NumberParser(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Turn numeric-looking values (including text like '$1,200' or '3,50') into floats.

    The decimal mark of text columns is detected when fitting and reused afterwards.
    """

    def fit(self, X, y=None):
        X = _frame(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        self.decimals_ = {}
        for column in X.columns:
            series = X[column]
            if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                sample = series.dropna().drop_duplicates().head(5000).tolist()
                self.decimals_[str(column)] = detect_decimal(sample) or "."
        return self

    def transform(self, X):
        X = _frame(X)
        decimals = getattr(self, "decimals_", {})
        out = pd.DataFrame(index=X.index)
        for column in X.columns:
            series = X[column]
            if pd.api.types.is_bool_dtype(series):
                out[column] = series.astype("float64")
            elif pd.api.types.is_numeric_dtype(series):
                out[column] = pd.to_numeric(series, errors="coerce").astype("float64")
            else:
                decimal = decimals.get(str(column), ".")
                out[column] = series.map(lambda v, d=decimal: parse_number(v, d)).astype("float64")
        return out


class TextValues(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Represent categories as text so mixed types (1, '1', True) encode consistently."""

    def fit(self, X, y=None):
        X = _frame(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        return self

    def transform(self, X):
        X = _frame(X)
        out = pd.DataFrame(index=X.index)
        for column in X.columns:
            out[column] = (
                X[column].map(lambda v: np.nan if is_missing(v) else str(v)).astype(object)
            )
        return out


class DateTimeFeatures(TransformerMixin, BaseEstimator):
    """Expand date columns into numeric parts such as year, month and weekday."""

    def __init__(self, parts=("year", "month", "day", "dayofweek")):
        self.parts = parts

    def fit(self, X, y=None):
        X = _frame(X)
        unknown = set(self.parts) - set(_PARTS)
        if unknown:
            raise ValueError(f"Unknown date parts: {sorted(unknown)}")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        return self

    @staticmethod
    def _to_datetime(series: pd.Series) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(series):
            values = series
        elif pd.api.types.is_numeric_dtype(series):
            values = pd.to_datetime(series, errors="coerce", unit="s")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                values = pd.to_datetime(series, errors="coerce", format="mixed")
        if getattr(values.dt, "tz", None) is not None:
            values = values.dt.tz_convert(None)
        return values

    def transform(self, X):
        X = _frame(X)
        out = pd.DataFrame(index=X.index)
        for column in X.columns:
            values = self._to_datetime(X[column])
            for part in self.parts:
                if part == "is_weekend":
                    data = (values.dt.dayofweek >= 5).astype("float64").where(values.notna())
                else:
                    accessor = "day_of_week" if part == "dayofweek" else part
                    data = getattr(values.dt, accessor).astype("float64")
                out[f"{column}_{part}"] = data
        return out

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_{p}" for c in names for p in self.parts], dtype=object)

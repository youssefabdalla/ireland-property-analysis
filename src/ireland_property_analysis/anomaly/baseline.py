"""Transparent context baseline for the expected log price per square metre.

The baseline is a plain ridge regression on county indicators, a centred sale
year, cyclic month terms, and the full-market-price flag. It is deliberately
separate from the anomaly detectors: it answers "what is typical for this
county and year?" so the detectors only have to judge the price residual.
"""

from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASELINE_ALPHA = 1.0


class ContextBaseline(TypedDict):
    estimator: Ridge
    county_columns: list[str]
    year_center: float


def baseline_design_matrix(records: pd.DataFrame, baseline: ContextBaseline) -> pd.DataFrame:
    """Build the baseline design matrix in the column order it was fitted with."""
    county_dummies = (
        pd.get_dummies(records["county"], prefix="county")
        .reindex(columns=baseline["county_columns"], fill_value=0)
        .astype(float)
    )
    numeric = pd.DataFrame(
        {
            "sale_year_centered": records["sale_year"].astype(float) - baseline["year_center"],
            "month_sin": records["month_sin"].astype(float),
            "month_cos": records["month_cos"].astype(float),
            "is_full_market_price": records["is_full_market_price"].astype(float),
        },
        index=records.index,
    )
    return pd.concat([county_dummies, numeric], axis=1)


def fit_context_baseline(records: pd.DataFrame) -> ContextBaseline:
    """Fit the ridge baseline on every usable training row."""
    baseline: ContextBaseline = {
        "estimator": Ridge(alpha=BASELINE_ALPHA),
        "county_columns": sorted(pd.get_dummies(records["county"], prefix="county").columns.tolist()),
        "year_center": float(records["sale_year"].mean()),
    }
    design = baseline_design_matrix(records, baseline)
    baseline["estimator"].fit(design, records["log_price_per_sq_m"].to_numpy(dtype=float))
    return baseline


def predict_expected_log_price(records: pd.DataFrame, baseline: ContextBaseline) -> np.ndarray:
    """Predict the expected log price per square metre for each record."""
    design = baseline_design_matrix(records, baseline)
    return np.asarray(baseline["estimator"].predict(design), dtype=float)

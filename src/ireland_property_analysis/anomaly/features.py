from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ireland_property_analysis.utils import find_project_root

SOURCE_FEATURE_NAMES = ("date_of_sale", "county", "price_per_sq_m", "is_full_market_price")
default_cleaned_records_file = find_project_root() / "data" / "cleaned" / "cleaned_properties.parquet"


def get_features(cleaned_records_file: str | Path = default_cleaned_records_file) -> pd.DataFrame:
    """Prepare cleaned property records as input for anomaly detection.

    Applies the saved scalers and county columns from ``models/models.joblib``.
    Rows missing required values are skipped; unseen counties raise ``ValueError``.
    """
    project_root = find_project_root()
    records = pd.read_parquet(cleaned_records_file)
    valid_records = records.dropna(subset=SOURCE_FEATURE_NAMES).copy()
    dates = pd.to_datetime(valid_records["date_of_sale"], dayfirst=True)
    engineered_records = valid_records.copy()
    engineered_records["sale_year"] = dates.dt.year
    month = dates.dt.month
    engineered_records["month_sin"] = np.sin(2 * np.pi * month / 12)
    engineered_records["month_cos"] = np.cos(2 * np.pi * month / 12)
    engineered_records["log_price_per_sq_m"] = np.log(pd.to_numeric(valid_records["price_per_sq_m"]))
    models_artifacts = joblib.load(project_root / "models" / "models.joblib")

    model_features = pd.DataFrame(index=valid_records.index)
    model_features["sale_year"] = (
        models_artifacts["sale_year_scaler"].transform(engineered_records[["sale_year"]]).ravel()
    )
    model_features["is_full_market_price"] = valid_records["is_full_market_price"].astype(int)
    model_features["month_sin"] = engineered_records["month_sin"]
    model_features["month_cos"] = engineered_records["month_cos"]
    model_features["log_price_per_sq_m"] = (
        models_artifacts["log_price_per_sq_m_scaler"].transform(engineered_records[["log_price_per_sq_m"]]).ravel()
    )

    county_dummies = pd.get_dummies(valid_records["county"], prefix="county").astype(int)
    county_feature_names = models_artifacts["county_feature_names"]
    unknown_counties = county_dummies.columns.difference(county_feature_names)
    if not unknown_counties.empty:
        raise ValueError(f"County values not present during model training: {unknown_counties.tolist()}")

    county_dummies = county_dummies.reindex(columns=county_feature_names, fill_value=0)
    return pd.concat([model_features, county_dummies], axis=1)

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly.models import ModelArtifacts, load_model_artifacts
from ireland_property_analysis.utils import find_project_root

SOURCE_FEATURE_NAMES = ("date_of_sale", "county", "price_per_sq_m", "is_full_market_price")
ENGINEERED_FEATURE_NAMES = ("sale_year", "month_sin", "month_cos", "log_price_per_sq_m")
PROJECT_ROOT = find_project_root()
default_cleaned_records_file = PROJECT_ROOT / "data" / "cleaned" / "cleaned_properties.parquet"


def engineer_source_features(records: pd.DataFrame) -> pd.DataFrame:
    """Build model source features and exclude rows unusable for training or inference."""
    valid_records = records.dropna(subset=SOURCE_FEATURE_NAMES).copy()
    dates = pd.to_datetime(valid_records["date_of_sale"], dayfirst=True)
    valid_records["sale_year"] = dates.dt.year
    month = dates.dt.month
    valid_records["month_sin"] = np.sin(2 * np.pi * month / 12)
    valid_records["month_cos"] = np.cos(2 * np.pi * month / 12)
    prices = pd.to_numeric(valid_records["price_per_sq_m"])
    valid_records["log_price_per_sq_m"] = np.log(prices)
    return valid_records.dropna(subset=ENGINEERED_FEATURE_NAMES)


def scale_numeric_features(
    records: pd.DataFrame,
    sale_year_scaler: StandardScaler,
    log_price_per_sq_m_scaler: StandardScaler,
) -> pd.DataFrame:
    """Scale continuous features and add the full-market-price indicator."""
    model_features = pd.DataFrame(index=records.index)
    model_features["sale_year"] = sale_year_scaler.transform(records[["sale_year"]]).ravel()
    model_features["is_full_market_price"] = records["is_full_market_price"].astype(int)
    model_features["month_sin"] = records["month_sin"]
    model_features["month_cos"] = records["month_cos"]
    model_features["log_price_per_sq_m"] = log_price_per_sq_m_scaler.transform(records[["log_price_per_sq_m"]]).ravel()
    return model_features


def get_features(
    cleaned_records_file: str | Path = default_cleaned_records_file,
    models_artifacts: ModelArtifacts | None = None,
) -> pd.DataFrame:
    """Prepare cleaned property records as input for anomaly detection.

    Applies the saved scalers and county columns from ``models/models.joblib``.
    Rows missing required values are skipped; unseen counties raise ``ValueError``.
    """
    valid_records = engineer_source_features(pd.read_parquet(cleaned_records_file))
    if models_artifacts is None:
        model_file = find_project_root() / "models" / "models.joblib"
        models_artifacts = load_model_artifacts(model_file)

    model_features = scale_numeric_features(
        valid_records,
        models_artifacts["sale_year_scaler"],
        models_artifacts["log_price_per_sq_m_scaler"],
    )

    county_dummies = pd.get_dummies(valid_records["county"], prefix="county").astype(int)
    county_feature_names = models_artifacts["county_feature_names"]
    unknown_counties = county_dummies.columns.difference(county_feature_names)
    if not unknown_counties.empty:
        raise ValueError(f"County values not present during model training: {unknown_counties.tolist()}")

    county_dummies = county_dummies.reindex(columns=county_feature_names, fill_value=0)
    return pd.concat([model_features, county_dummies], axis=1)

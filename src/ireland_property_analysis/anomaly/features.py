import re
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from dateutil import parser as date_parser
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly.models import ModelArtifacts, load_model_artifacts
from ireland_property_analysis.utils import adjust_price_for_vat, find_project_root, parse_area_sqm, parse_currency

SOURCE_FEATURE_NAMES = ("date_of_sale", "county", "price_per_sq_m", "is_full_market_price")
ENGINEERED_FEATURE_NAMES = ("sale_year", "month_sin", "month_cos", "log_price_per_sq_m")
PROJECT_ROOT = find_project_root()
default_cleaned_records_file = PROJECT_ROOT / "data" / "cleaned" / "cleaned_properties.parquet"


class ScorableFeatures(TypedDict):
    status: Literal["ok"]
    features: pd.DataFrame


class UnscorableFeatures(TypedDict):
    status: Literal["unscorable"]
    reason_code: str
    reason: str


RecordFeatureResult = ScorableFeatures | UnscorableFeatures


def _unscorable(reason_code: str, reason: str) -> UnscorableFeatures:
    return {"status": "unscorable", "reason_code": reason_code, "reason": reason}


def _get_artifacts(artifacts: ModelArtifacts | None) -> ModelArtifacts:
    if artifacts is not None:
        return artifacts
    return load_model_artifacts(find_project_root() / "models" / "models.joblib")


def engineer_source_features(records: pd.DataFrame) -> pd.DataFrame:
    """Build model source features and exclude unusable rows."""
    if any(name not in records for name in SOURCE_FEATURE_NAMES):
        return records.iloc[0:0].copy()

    valid_records = records.dropna(subset=SOURCE_FEATURE_NAMES).copy()
    valid_records = valid_records.loc[valid_records["county"].astype(str).str.strip().ne("")].copy()
    dates = pd.to_datetime(valid_records["date_of_sale"], format="mixed", dayfirst=True, errors="coerce")
    valid_records["sale_year"] = dates.dt.year
    month = dates.dt.month
    valid_records["month_sin"] = np.sin(2 * np.pi * month / 12)
    valid_records["month_cos"] = np.cos(2 * np.pi * month / 12)
    prices = pd.to_numeric(valid_records["price_per_sq_m"], errors="coerce")
    valid_records["log_price_per_sq_m"] = np.where(
        np.isfinite(prices) & (prices > 0),
        np.log(prices),
        np.nan,
    )
    valid_records["is_full_market_price"] = pd.to_numeric(
        valid_records["is_full_market_price"].replace(
            {"Yes": True, "No": False, "yes": True, "no": False, "True": True, "False": False}
        ),
        errors="coerce",
    )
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


def _normalize_record(record: Mapping[str, object]) -> dict[str, object]:
    """Map cleaned or raw field names to the model source names."""
    normalized = dict(record)
    normalized.setdefault("date_of_sale", normalized.get("Date of Sale (dd/mm/yyyy)"))
    normalized.setdefault("county", normalized.get("County"))
    normalized.setdefault("price_per_sq_m", normalized.get("Price Per Sq M"))

    if normalized["price_per_sq_m"] is None:
        raw_price = normalized.get("Price (€)", normalized.get("Price"))
        size_description = normalized.get("Property Size Description")
        if raw_price is not None and size_description:
            try:
                price = parse_currency(str(raw_price))
                vat_exclusive = str(normalized.get("VAT Exclusive", "No")).lower() == "yes"
                price = adjust_price_for_vat(price, vat_exclusive)
                normalized["price_per_sq_m"] = float(price / parse_area_sqm(str(size_description)))
            except (ArithmeticError, ValueError, TypeError):
                normalized["price_per_sq_m"] = None

    if "is_full_market_price" not in normalized:
        not_full_market = normalized.get("Not Full Market Price")
        if isinstance(not_full_market, str):
            normalized["is_full_market_price"] = not_full_market.strip().lower() in ("no", "0", "false")
        else:
            normalized["is_full_market_price"] = True
    return normalized


def build_features(
    records: pd.DataFrame | Mapping[str, object],
    artifacts: ModelArtifacts,
) -> pd.DataFrame:
    """Build model features for one or many property records."""
    if isinstance(records, Mapping):
        record_frame = pd.DataFrame([dict(records)])
    else:
        record_frame = records.copy()
    normalized_records = record_frame.apply(
        lambda row: pd.Series(_normalize_record(row.to_dict())),
        axis=1,
    )
    valid_records = engineer_source_features(normalized_records)
    if valid_records.empty:
        return pd.DataFrame(
            columns=[
                "sale_year",
                "is_full_market_price",
                "month_sin",
                "month_cos",
                "log_price_per_sq_m",
                *artifacts["county_feature_names"],
            ]
        )

    county_dummies = pd.get_dummies(valid_records["county"], prefix="county").astype(int)
    unknown_counties = county_dummies.columns.difference(artifacts["county_feature_names"])
    if not unknown_counties.empty:
        raise ValueError(f"County values not present during model training: {unknown_counties.tolist()}")

    model_features = scale_numeric_features(
        valid_records,
        artifacts["sale_year_scaler"],
        artifacts["log_price_per_sq_m_scaler"],
    )
    county_dummies = county_dummies.reindex(columns=artifacts["county_feature_names"], fill_value=0)
    return pd.concat([model_features, county_dummies], axis=1)


def _parse_date(value: object) -> pd.Timestamp:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("missing date")
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        raise ValueError("missing date")
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value)
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", stripped):
            return pd.Timestamp(stripped)
        return pd.Timestamp(date_parser.parse(stripped, dayfirst=True).date())
    raise ValueError("invalid date")


def get_record_features(
    record: Mapping[str, object],
    artifacts: ModelArtifacts | None = None,
) -> RecordFeatureResult:
    """Build features for one record, returning an unscorable result for bad input."""
    normalized = _normalize_record(record)
    for field in ("date_of_sale", "county", "price_per_sq_m"):
        value = normalized.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            return _unscorable("missing_field", f"missing_field: {field}")

    try:
        normalized["date_of_sale"] = _parse_date(normalized["date_of_sale"])
    except (ValueError, TypeError, OverflowError):
        return _unscorable("invalid_date", "invalid_field: date_of_sale")

    try:
        price = float(str(normalized["price_per_sq_m"]))
        if not np.isfinite(price) or price <= 0:
            raise ValueError
        normalized["price_per_sq_m"] = price
    except (ValueError, TypeError, OverflowError):
        return _unscorable("invalid_price", "invalid_field: price_per_sq_m")

    artifacts = _get_artifacts(artifacts)
    county = str(normalized["county"]).strip()
    known_counties = {column.removeprefix("county_").casefold(): column for column in artifacts["county_feature_names"]}
    county_column = known_counties.get(county.casefold())
    if county_column is None:
        return _unscorable("unknown_county", f"unknown_county: {county}")
    normalized["county"] = county_column.removeprefix("county_")

    try:
        feature_rows = build_features(normalized, artifacts)
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        return _unscorable("invalid_record", f"invalid_record: {error}")
    if feature_rows.empty:
        return _unscorable("invalid_record", "invalid_record: could not build features")
    return {"status": "ok", "features": feature_rows}


def get_features(
    cleaned_records_file: str | Path = default_cleaned_records_file,
    artifacts: ModelArtifacts | None = None,
) -> pd.DataFrame:
    """Prepare a cleaned Parquet file for anomaly detection."""
    artifacts = _get_artifacts(artifacts)
    valid_records = engineer_source_features(pd.read_parquet(cleaned_records_file))
    return build_features(valid_records, artifacts)
